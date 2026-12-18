"""学习信号与三因子权重更新（e-prop 核心）。

读出模式必须显式选择，且**特征与资格迹必须是同一种滤波**（用户复核意见 6）：
- 'count'：r = C·(Σ_{m∈窗} z_m)/M，e = C·box/M，C=1000/(25·dt)=80，M=micro_steps，
  窗内脉冲取 post[:,5]（本微步产生的脉冲），与 40 微步计数窗端点一致；
- 'ema'：r = state[9]（a_rate 滤波），e = er（同一 a_rate 滤波的资格迹）。
三种因子在 batch 内先乘后求和；FR 用同一读出模式的 r 与资格迹。
"""
import torch

from toolkit.training import masked_loss
from .traces import make_traces, trace_step
from .hemostasis import PopulationRate


class EpropOptions:
    """一次前向-梯度所需的全部 e-prop 选项（不散落在 net 属性里）。"""

    def __init__(self, eprop_gamma=1.0, task_loss_weight=1.0, i_feedback=False,
                 i_grad_scale=1.0, fr=None, fr_penalty_weight=0.0,
                 use_compiled_trace=True, readout_mode='count', feature_baseline=None,
                 paired_baseline=False, generator_seed=None,
                 paired_baseline_full=False, stdp=None, metrics=None, audit=None):
        self.audit = audit
        self.stdp = stdp
        self.metrics = metrics
        self.eprop_gamma = float(eprop_gamma)
        self.task_loss_weight = float(task_loss_weight)
        self.i_feedback = bool(i_feedback)
        self.i_grad_scale = float(i_grad_scale)
        self.fr = fr
        self.fr_penalty_weight = float(fr_penalty_weight)
        self.use_compiled_trace = bool(use_compiled_trace)
        if readout_mode not in ('count', 'ema'):
            raise ValueError('readout_mode 必须是 count 或 ema')
        self.readout_mode = readout_mode
        self.feature_baseline = feature_baseline
        self.paired_baseline = bool(paired_baseline)  # 配对：x=0、同噪声种子的自发率基线
        self.generator_seed = generator_seed
        self.paired_baseline_full = bool(paired_baseline_full)  # 资格迹也做基线差分


def rate_scale(cfg):
    """计数率单位换算 C = 1000/(25·dt)（25 Hz 归一化）。"""
    return 1000.0 / (25.0 * cfg.dt)


def inject_family_grads(net, sums):
    """把 3 族梯度累加器写入 raw_g*/encoder 的 .grad（物理量 -> raw 链式）。"""
    c = net.cfg
    for prm in (getattr(net, 'raw_g_' + t) for t in ('ee', 'ie', 'ei', 'ii')):
        if prm.grad is None:
            prm.grad = torch.zeros_like(prm)
    if net.encoder.weight.grad is None:
        net.encoder.weight.grad = torch.zeros_like(net.encoder.weight)
    if net.encoder.bias.grad is None:
        net.encoder.bias.grad = torch.zeros_like(net.encoder.bias)
    for tag, grad in zip(('ee', 'ie', 'ei', 'ii'),
                         (sums[0][:c.n_e], sums[0][c.n_e:],
                          sums[1][:c.n_e], sums[1][c.n_e:])):
        raw = getattr(net, 'raw_g_' + tag)
        factor = getattr(c, 'g_ref_' + tag) if c.g_normalized else 1.0
        raw.grad.copy_(grad * raw.sigmoid() * factor)
        if getattr(net, '_no_autapse', False) and tag in ('ee', 'ii'):
            raw.grad.fill_diagonal_(0)
    net.encoder.weight.grad.copy_(sums[2][:, :-1])
    net.encoder.bias.grad.copy_(sums[2][:, -1])


@torch.no_grad()
def eprop_gradients(net, x, y, mask, generator=None, options=None, steady_pool=None,
                    collect=None):
    """写出所有参数 .grad，返回 (prediction [T,B,33], loss)。

    资格迹为逐突触状态导数；三因子在 batch 内先乘后求和。无时间图、无 BPTT。
    """
    from ei_independent_triton import unroll_history
    c = net.cfg
    options = options or EpropOptions()
    if (c.input_layer or c.readout != 'rate_state' or c.readout_nonneg
            or net._max_delay or getattr(net, 'tau_di_raw', None) is not None):
        raise ValueError('e-prop 仅支持固定时间常数、零延迟、rate_state 读出的配置')
    net.zero_grad(set_to_none=True)
    for p in net.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    b = x.shape[1]
    n = c.n_e + c.n_i
    k_sizes = (c.n_e, c.n_i, c.n_input + 1)
    micro = net.micro_steps
    C = rate_scale(c)
    def initial(gen):
        if steady_pool is None:
            return net.initial_state(b, gen)
        idx = torch.randint(0, steady_pool[0].shape[0], (b,), device=x.device, generator=gen)
        return tuple(z.detach().index_select(0, idx.to(z.device)).to(x.device) for z in steady_pool)

    state = initial(generator)
    gs = net.couplings()
    n_warm = int(round(c.initial_warmup_ms / c.task_dt))
    if n_warm > 0:
        x0 = x.new_zeros(n_warm, b, c.n_input)
        _, state = net(x0, generator=generator, strategy='triton',
                       return_state=True, run_readout=False)
        state = tuple(z.detach() for z in state)
    stdp = options.stdp
    timing = stdp.initial(x, b, c.n_e) if stdp else None
    if timing is not None and stdp.post_adam:
        if options.metrics is None:
            raise ValueError('post-Adam STDP requires trainer metrics')
        association = torch.zeros_like(net.raw_g_ee)
    audit = options.audit
    if audit is not None:
        if timing is None or stdp.pair_lr or stdp.post_adam or options.paired_baseline_full:
            raise ValueError('STDP audit requires active timing without paired baseline')
        plain_window = []
        plain_sum = torch.zeros_like(net.raw_g_ee)
        samples = []
    traces = make_traces(net, b)
    sums = [x.new_zeros(n, k) for k in k_sizes]
    baseline = None
    base_elig = None
    if options.paired_baseline or options.paired_baseline_full:
        # 用同一 generator 种子跑一遍 x=0（只有背景噪声）
        assert options.generator_seed is not None, 'paired_baseline 需要 generator_seed'
        bgen = torch.Generator(device=x.device).manual_seed(options.generator_seed)
        bstate = net.initial_state(b, bgen)
        btraces = make_traces(net, b)
        bfeat, belig = [], []
        for t in range(len(x)):
            bdrive = net.tonic
            bparts = []
            for start in range(0, micro, c.checkpoint_steps):
                bcnt = min(c.checkpoint_steps, micro - start)
                bbg = net.background(bcnt, b, bgen)
                bstate, _, bhist, _ = unroll_history(bstate, bdrive.unsqueeze(0) + bbg, gs, c)
                bparts.append(bhist)
            bH = torch.cat(bparts, 0)
            bfinal = torch.stack([bstate[i] for i in range(7)]
                                 + [torch.zeros_like(bstate[0])] * 3)
            bpost = torch.cat((bH[1:], bfinal.unsqueeze(0)), 0)
            bfeat.append(bpost[:, 5].sum(0)[:, :c.n_e] * (C / micro))
            if options.paired_baseline_full:
                bsrc = torch.zeros_like(net.tonic)          # x=0：输入族源为 0（bias 列另加）
                bsrc_input = torch.cat((torch.zeros_like(x[t]), x.new_ones(b, 1)), dim=-1)
                bsrc_dd = torch.zeros(b, c.n_e + c.n_i, c.n_input + 1, device=x.device)
                bddrive = torch.zeros_like(net.external_g)
                btraces, _bes, bbox = trace_step(
                    net, bH, bpost, bsrc_dd, bddrive, btraces, None, bsrc_input,
                    use_compiled=options.use_compiled_trace,
                    compile_trace=options.use_compiled_trace)
                if options.readout_mode == 'count':
                    belig.append([C / micro * bbox[k] for k in range(3)])
                else:
                    belig.append([btraces[k][3] for k in range(3)])
        baseline = torch.stack(bfeat, 0).detach()
        if options.paired_baseline_full:
            base_elig = [[torch.stack([belig[t][k] for t in range(len(x))], 0)
                          for k in range(3)] for _ in range(1)]
            base_elig = base_elig[0]                       # 3 x [T, b, N, k]
    history, features, predictions = [], [], []
    mask = mask.reshape_as(y)
    for t in range(len(x)):
        z = net.encoder_preactivation(x[t])
        relu = getattr(c, 'input_rect', 'softplus') == 'relu'
        scale = c.input_hz * c.dt / 1000 * net.external_g
        active = x[t].abs().sum(-1, keepdim=True) > 0
        drive = (z.relu() if relu else torch.nn.functional.softplus(z)) * scale * active + net.tonic
        ddrive = ((z > 0).to(z.dtype) if relu else z.sigmoid()) * scale * active
        source_input = torch.cat((x[t], x.new_ones(b, 1)), dim=-1)
        parts = []
        for start in range(0, micro, c.checkpoint_steps):
            count = min(c.checkpoint_steps, micro - start)
            bg = net.background(count, b, generator)
            state, _, hist, _ = unroll_history(state, drive.unsqueeze(0) + bg, gs, c)
            parts.append(hist)
        H = torch.cat(parts, 0)                                  # [micro, 10, b, N]
        final_row = torch.stack([state[i] for i in range(7)]
                                + [torch.zeros_like(state[0])] * 3)
        post = torch.cat((H[1:], final_row.unsqueeze(0)), 0)      # 本微步产生的脉冲在 post[:,5]
        src_dd = ddrive[:, :, None] * source_input[:, None, :]
        traces, _esums, box = trace_step(
            net, H, post, src_dd, ddrive, traces, None, source_input,
            use_compiled=options.use_compiled_trace,
            compile_trace=options.use_compiled_trace, stdp=stdp, timing=timing)
        if options.readout_mode == 'count':
            n_spk = post[:, 5].sum(0)                             # [b, N]
            step_rate = n_spk * (C / micro)                       # r 单位（25Hz 归一化）
            elig_step = [C / micro * box[k] for k in range(3)]
        else:
            n_spk = post[:, 5].sum(0)
            r_i = n_spk[:, c.n_e:] * (C / micro)
            step_rate = torch.cat((state[9][:, :c.n_e], r_i), dim=-1)
            elig_step = [traces[k][3] for k in range(3)]
        if isinstance(options.fr, PopulationRate):
            # EMA 模式下 I 没有 rate state，使用计数率对应的原始箱型迹。
            fr_elig = elig_step if options.readout_mode == 'count' else [
                torch.cat((e[:, :c.n_e], box[k][:, c.n_e:] * (C / micro)), 1)
                for k, e in enumerate(elig_step)]
            options.fr.update(step_rate, fr_elig, options.readout_mode, k_sizes)
        if base_elig is not None:
            elig_step = [e - base_elig[k][t] for k, e in enumerate(elig_step)]
        if options.fr is not None and not isinstance(options.fr, PopulationRate):
            options.fr.update(step_rate, elig_step, options.readout_mode, k_sizes)
        if audit is not None:
            m = stdp.factors(*timing[2:4])
            # 每个样本、每个目标行轮换抽取 8 个非自突触。
            ids = torch.arange(c.n_e, device=x.device)
            offsets = torch.arange(8, device=x.device) * (c.n_e - 1) // 8
            src = (ids[:, None] + 1 + (offsets + 17*t + 31*ids[:, None]) % (c.n_e-1)) % c.n_e
            samples.append(m[:, ids[:, None], src])
            plain_window.append(elig_step[0][:, :c.n_e].clone())
            if len(plain_window) > c.readout_window:
                plain_window.pop(0)
        if timing is not None and stdp.post_adam:
            # 每个样本独立计算相对关联，再平均所有读出时刻，避免只保留 trial 末尾。
            association.add_(stdp.correlation(*timing[2:4]).mean(0))
        elif timing is not None and not stdp.pair_lr:
            ee = box[3] * (C / micro) if options.readout_mode == 'count' else timing[4]
            elig_step[0] = torch.cat((ee, elig_step[0][:, c.n_e:]), 1)
        features.append(step_rate[:, :c.n_e].clone())
        history.append([e.clone() for e in elig_step])
        if len(history) > c.readout_window:
            history.pop(0)
            features.pop(0)
        feature_raw = torch.stack(features).mean(0)
        feature = feature_raw
        if baseline is not None:
            feature = feature - baseline[t]
        if options.feature_baseline is not None:
            feature = feature - options.feature_baseline.to(feature.device)
        pred = net.readout(feature).sigmoid()
        predictions.append(pred)
        error = 2 * (pred - y[t]) * mask[t].square() / y.numel()
        delta = error * pred * (1 - pred) * options.task_loss_weight
        net.readout.weight.grad.add_(delta.t() @ feature)
        net.readout.bias.grad.add_(delta.sum(0))
        learning_e = delta @ net.readout.weight
        if audit is not None:
            plain_sum.mul_(options.eprop_gamma).add_(
                torch.einsum('bj,bji->ji', learning_e, torch.stack(plain_window).mean(0)))
        # I 群学习信号：L_I = -L_E @ W_IE（i_feedback），缩放施加在 L_I 上
        if options.i_feedback:
            learning_i_task = -(learning_e @ gs[2]) * options.i_grad_scale
        else:
            learning_i_task = x.new_zeros(b, c.n_i)
        learning = torch.cat((learning_e, learning_i_task), dim=-1)
        elig_window = []
        for k in range(3):
            eligibility = torch.stack([h[k] for h in history]).mean(0)
            if collect is not None:
                elig_window.append(eligibility.clone())
            prod = torch.einsum('bj,bji->ji', learning, eligibility)
            sums[k].mul_(options.eprop_gamma).add_(prod)
        if collect is not None:
            collect.setdefault('feature', []).append(feature.clone())
            collect.setdefault('feature_raw', []).append(feature_raw.clone())
            collect.setdefault('elig', []).append(elig_window)
            collect.setdefault('pred', []).append(pred.clone())
            collect.setdefault('baseline', []).append(
                None if baseline is None else baseline[t].clone())
    if audit is not None:
        jac = net.raw_g_ee.sigmoid()
        if c.g_normalized:
            jac *= c.g_ref_ee
        if getattr(net, '_no_autapse', False):
            jac.fill_diagonal_(0)
        audit.update(m=torch.stack(samples).flatten(), plain=plain_sum * jac,
                     task=sums[0][:c.n_e] * jac)
    if timing is not None and stdp.post_adam:
        options.metrics['_association'] = association.div_(len(x))
    if timing is not None and stdp.pair_lr:
        pair = (timing[2] - 1.05 * timing[3]).mean(0)
        pair.fill_diagonal_(0.)
        if options.metrics is None:
            raise ValueError('Pair STDP needs trainer metrics for post-Adam update')
        options.metrics['_pair'] = pair
    population_loss = 0.
    if isinstance(options.fr, PopulationRate):
        population_loss = options.fr.finish(sums, net, options.metrics)
    elif options.fr is not None and options.fr.sums is not None:
        T_eff = max(len(x), 1)
        for k in range(3):
            sums[k].add_(options.fr.grad_weight / T_eff * options.fr.sums[k])
    inject_family_grads(net, sums)
    prediction = torch.stack(predictions)
    fr_loss = 0.0
    if options.fr is not None and options.fr_penalty_weight > 0:
        fr_loss = 0.5 * options.fr_penalty_weight * options.fr.penalty / max(len(x), 1)
    loss = masked_loss(prediction, y, mask) + fr_loss + population_loss
    return prediction, loss
