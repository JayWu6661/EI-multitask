"""Independent-matrix EI trainer: full-weights BPTT on cognitive tasks.

Keeps every numerical choice of the previous version; only structure changed.
See RASTER_CONVENTION.md / goal_delay_maintenance for diagnostics conventions.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from independent_ei_network import IndependentEIConfig as EIConfig, IndependentEINetwork as EINetwork

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'pytorch'))
from config import get_default_hp                                    # noqa: E402,F401

from toolkit.training import (                                       # noqa: E402
    task_hp, masked_loss, performance, tensors, clip_gradients,
    generate_trials, rules_dict,                                     # 经 TASK_SET 选择 long / short
)
from toolkit.training import optimizer_for as _optimizer_for         # noqa: E402
from toolkit.training import evaluate                                 # noqa: E402

G_TAGS = ('ee', 'ie', 'ei', 'ii')
LOOP_REGS = ('l1_h', 'l2_h', 'l1_weight', 'l2_weight')               # 优化器外、随 loss 的权重项


# ---------------------------------------------------------------- 优化器 / 单 trial 反传
def optimizer_for(model, lr=1e-3, g_lr=1e-4):
    """g 组额外收 tau_di_raw。"""
    return _optimizer_for(model, lr, g_lr, extra=('tau_di_raw',))


def backward_trial(model, x, y, mask, noise, strategy, window, rate_reg=0.0, rate_target_hz=25.0,
                   angle_weight=0.0, l1_h=0.0, l2_h=0.0, l1_weight=0.0, l2_weight=0.0,
                   fix_hinge_weight=0.0, fix_hinge_thresh=0.0, fix_hinge_margin=0.1,
                   peak_width_weight=0.0):
    """逐窗反传（释放窗口图、只传 detached 状态），每个 trial 更新一次参数。"""
    state, predictions, total = None, [], 0.0
    mask = mask.reshape_as(y)
    size = window or len(x)
    rate_acc, rate_steps = 0.0, 0
    for start in range(0, len(x), size):
        stop = min(start + size, len(x))
        trace = [] if (rate_reg > 0 or l1_h > 0 or l2_h > 0) else None
        pred, state = model(x[start:stop], state=state, generator=noise,
                            strategy=strategy, return_state=True, rate_trace=trace)
        frac = (stop - start) / len(x)
        loss = masked_loss(pred, y[start:stop], mask[start:stop]) * frac

        if fix_hinge_weight > 0:                                    # 固定点门控的 Tempotron hinge
            p0 = pred[..., 0]
            thr = torch.sigmoid(torch.tensor(float(fix_hinge_thresh), dtype=pred.dtype, device=pred.device))
            t0 = (y[start:stop][..., 0] > 0.5).to(pred.dtype)
            hinge = t0 * torch.clamp(thr + fix_hinge_margin - p0, min=0.0) \
                + (1.0 - t0) * torch.clamp(p0 - (thr - fix_hinge_margin), min=0.0)
            loss = loss + fix_hinge_weight * hinge.mean() * frac

        if peak_width_weight > 0:                                   # 只惩罚比目标更宽的峰
            n_ring = y.shape[-1] - 1
            pref = torch.arange(n_ring, device=y.device, dtype=y.dtype) * (2 * torch.pi / n_ring)
            cs, sn = torch.cos(pref), torch.sin(pref)

            def _conc(v):
                re = (v * cs).sum(-1)
                im = (v * sn).sum(-1)
                return torch.sqrt(re * re + im * im + 1e-12) / v.sum(-1).clamp_min(1e-6)

            excess = (_conc(y[start:stop][..., 1:]) - _conc(pred[..., 1:])).clamp_min(0.0)
            loss = loss + peak_width_weight * excess.mean() * frac

        if (l1_h > 0 or l2_h > 0) and trace:
            h = torch.stack(trace)
            if l1_h > 0:
                loss = loss + l1_h * h.abs().mean() * frac
            if l2_h > 0:
                loss = loss + l2_h * h.pow(2).sum() * 0.5 * frac

        if start == 0 and (l1_weight > 0 or l2_weight > 0):
            wp = [p for n, p in model.named_parameters()
                  if ('encoder' in n or 'raw_g' in n or 'readout' in n)]
            if l1_weight > 0:
                loss = loss + l1_weight * sum(p.abs().mean() for p in wp)
            if l2_weight > 0:
                loss = loss + l2_weight * sum(p.pow(2).sum() * 0.5 for p in wp)

        if angle_weight > 0:                                        # ring 维度的圆周均值角误差
            n_ring = y.shape[-1] - 1
            pref = torch.arange(n_ring, device=y.device, dtype=y.dtype) * (2 * torch.pi / n_ring)
            tg, pr = y[start:stop][..., 1:], pred[..., 1:]
            a_t = torch.atan2((tg * torch.sin(pref)).sum(-1), (tg * torch.cos(pref)).sum(-1))
            a_p = torch.atan2((pr * torch.sin(pref)).sum(-1), (pr * torch.cos(pref)).sum(-1))
            wgt = (tg.abs().sum(-1) > 1e-6).to(y.dtype)
            tot = wgt.sum()
            if float(tot) > 0:
                loss = loss + angle_weight * ((1 - torch.cos(a_p - a_t)) * wgt).sum() / tot * frac

        if trace:                                                   # r = 1 <=> 25 Hz
            mean_r = torch.stack(trace).mean()
            loss = loss + rate_reg * (mean_r - rate_target_hz / 25.0) ** 2
            rate_acc += float(mean_r.detach()) * (stop - start)
            rate_steps += (stop - start)

        loss.backward()
        total += float(loss.detach())
        predictions.append(pred.detach())
        state = tuple(s.detach() for s in state)
    model.last_mean_rate_hz = (25.0 * rate_acc / rate_steps) if rate_steps else None
    return torch.cat(predictions), total


# ---------------------------------------------------------------- 建模型 / 载 ckpt
def build_task_config(args, hp):
    return EIConfig(seed=args.seed, dt=args.dt, n_e=args.n_e, n_i=args.n_i,
                    checkpoint_steps=args.block, surrogate_gain=args.surrogate_gain,
                    tau_rate=args.tau_rate, readout_window=args.readout_window,
                    tau_de=args.tau_de, tau_di=args.tau_di, tau_r=args.tau_r,
                    g_ee=args.g_ee, g_ie=args.g_ie, g_ei=args.g_ei, g_ii=args.g_ii,
                    n_input=hp['n_input'], n_output=hp['n_output'])


def load_optimizer_state(opt, saved):
    """兼容三种 ckpt：带完整优化器 / 分组长度不同 / 纯权重（新模型初始化）。"""
    if 'optimizer' not in saved:
        print('[optimizer] ckpt 无优化器状态：动量从零开始', flush=True)
        return
    same_shape = all(len(a['params']) == len(b['params'])
                     for a, b in zip(opt.param_groups, saved['optimizer']['param_groups']))
    if same_shape:
        opt.load_state_dict(saved['optimizer'])
        return
    fresh = opt.state_dict()
    for new_grp, old_grp in zip(fresh['param_groups'], saved['optimizer']['param_groups']):
        for new_id, old_id in zip(new_grp['params'], old_grp['params']):
            state = saved['optimizer']['state'].get(old_id)
            if state is not None:
                fresh['state'][new_id] = state
    opt.load_state_dict(fresh)
    print('[optimizer] 分组长度不同：按位置搬运旧动量，新参数从零动量起', flush=True)


def setup(args):
    """建模型 + 优化器，载入 ckpt 并恢复 RNG。返回 (hp, model, opt, rngs, first_step)。"""
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    hp = task_hp(args.seed)
    cfg = build_task_config(args, hp)
    saved = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
    if saved:
        saved_cfg = dict(saved['config'])
        saved_cfg['readout_window'] = args.readout_window
        cfg = EIConfig(**saved_cfg)
    model = EINetwork(cfg).to(args.device)
    if args.learn_tau_di:
        model.enable_learnable_tau_di()
        print('[learn_tau_di] tau_di 可学习, 初值 %.1f' % model.cfg.tau_di, flush=True)
    opt = optimizer_for(model, args.lr, args.g_lr)
    noise = torch.Generator(device=args.device).manual_seed(args.seed + 100)
    scale_rng = np.random.RandomState(args.seed + 7777)
    first_step = 0
    if saved:
        missing, unexpected = model.load_state_dict(saved['model'], strict=False)
        assert not unexpected and set(missing) <= {'tau_di_raw'}, \
            'ckpt 与模型不匹配: missing=%r unexpected=%r' % (missing, unexpected)
        load_optimizer_state(opt, saved)
        opt.param_groups[0]['lr'] = args.lr
        opt.param_groups[1]['lr'] = args.g_lr
        if saved.get('task_rng') is not None:
            hp['rng'].set_state(saved['task_rng'])
        if saved.get('scale_rng') is not None:
            scale_rng.set_state(saved['scale_rng'])
        if saved.get('noise_rng') is not None:
            noise.set_state(saved['noise_rng'])
        if saved.get('torch_rng') is not None:
            torch.set_rng_state(saved['torch_rng'])
        first_step = saved['step']
    return hp, model, opt, (noise, scale_rng), first_step


def perturb_g(model, args):
    """gauss / uniform 同方差扰动（θ 或物理 raw 空间，取决于模型参数化）。"""
    if args.init_mode == 'none':
        return
    gen = torch.Generator(device=args.device).manual_seed(args.seed + 2026)
    half_width = args.init_sigma * 3 ** 0.5
    with torch.no_grad():
        for tag in G_TAGS:
            prm = getattr(model, 'raw_g_' + tag)
            if args.init_mode == 'gauss':
                delta = torch.randn(prm.shape, generator=gen, device=prm.device) * args.init_sigma
            else:
                delta = (torch.rand(prm.shape, generator=gen, device=prm.device) * 2 - 1) * half_width
            prm.add_(delta)
    print('[init_mode] %s: raw_g 扰动 sigma=%.3f' % (args.init_mode, args.init_sigma), flush=True)


# ---------------------------------------------------------------- 训练循环的零件
def make_batch(rule, hp, args, hard_set, scale_rng):
    """按 rule 生成一个 trial 批，并做逐 trial 输入缩放。"""
    tr = generate_trials(rule, hp, 'random', batch_size=args.batch)
    x, y, mask = tensors(tr, args.device)
    if args.ring_weight != 1.0:
        w = torch.ones(y.shape[-1], device=y.device, dtype=y.dtype)
        w[1:] = args.ring_weight
        mask = mask * w
    lo, hi = (args.hard_scale_lo, args.hard_scale_hi) if rule in hard_set \
        else (args.input_scale_lo, args.input_scale_hi)
    if hi > lo or lo != 1.0:
        s = torch.as_tensor(scale_rng.uniform(lo, hi, size=(args.batch,)),
                            dtype=x.dtype, device=x.device)
        x = x * s[None, :, None]
    return tr, x, y, mask


def apply_steady(model, steady_pool, batch, device):
    idx = torch.randint(0, steady_pool[0].shape[0], (batch,))
    model.steady_state_override = tuple(t[idx].to(device) for t in steady_pool)


def recurrent_direction(model, previous):
    grads = [p.grad.detach().flatten() for n, p in model.named_parameters()
             if n.startswith('raw_g') and p.grad is not None]
    current = torch.cat(grads) if grads else None
    if previous is None or current is None:
        return None, current
    cos = float(torch.nn.functional.cosine_similarity(current, previous, dim=0))
    return cos, current


def train_step(model, opt, args, strategy, window, x, y, mask, noise, steady_pool, previous_grad):
    """一步：前向 + 反传 + 权重正则 + 梯度裁剪 + 更新。"""
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    apply_steady(model, steady_pool, x.shape[1], args.device)
    pred, data_loss = backward_trial(
        model, x, y, mask, noise, strategy, window,
        rate_reg=args.rate_reg, rate_target_hz=args.rate_target_hz,
        angle_weight=args.angle_loss_weight, l1_h=args.l1_h, l2_h=args.l2_h,
        l1_weight=args.l1_weight, l2_weight=args.l2_weight,
        fix_hinge_weight=args.fix_hinge_weight, fix_hinge_thresh=args.fix_hinge_thresh,
        fix_hinge_margin=args.fix_hinge_margin, peak_width_weight=args.peak_width_weight,
    )
    reg = sum(p.square().mean() for p in (model.encoder.weight, model.readout.weight)) * 1e-6
    reg.backward()
    cos, previous_grad = recurrent_direction(model, previous_grad)
    raw_norm, norm = clip_gradients(model, args.max_grad_norm)
    opt.step()
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return data_loss + float(reg.detach()), pred, cos, raw_norm, norm, elapsed, previous_grad


def log_step(out, args, step, rule, loss, pred, tr, cos, raw_norm, norm, elapsed, model):
    entry = dict(step=step, rule=str(rule), loss=loss, perf=performance(pred, tr.y_loc),
                 seconds=elapsed, grad_norm=float(raw_norm), clipped_grad_norm=float(norm),
                 recurrent_grad_cosine=cos, task_steps=len(tr.x) if hasattr(tr, 'x') else None,
                 mean_rate_hz=getattr(model, 'last_mean_rate_hz', None),
                 rate_reg=args.rate_reg,
                 peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20
                 if args.device.startswith('cuda') else None)
    print(json.dumps(entry), flush=True)
    with (out / 'train.jsonl').open('a') as f:
        f.write(json.dumps(entry) + '\n')


def save_latest(out, model, opt, step, hp, noise, scale_rng):
    """原子写 latest.pt（Windows 上直接覆盖会被 reader 占用打断）。"""
    payload = dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step + 1,
                   config=model.config_dict(), task_rng=hp['rng'].get_state(),
                   scale_rng=scale_rng.get_state(), noise_rng=noise.get_state(),
                   torch_rng=torch.get_rng_state())
    tmp = out / 'latest.pt.tmp'
    try:
        torch.save(payload, tmp)
        for _ in range(40):
            try:
                tmp.replace(out / 'latest.pt')
                break
            except PermissionError:
                time.sleep(0.25)
    except Exception as exc:
        print(json.dumps(dict(save_warning=repr(exc)[:200], step=step + 1)), flush=True)


def run_eval(out, model, rules, args, strategy, step):
    report = dict(step=step + 1, validation=evaluate(model, rules, args.device, strategy,
                                                    args.eval_batches, args.batch, args.seed + 10000))
    print(json.dumps(report), flush=True)
    with (out / 'eval.jsonl').open('a') as f:
        f.write(json.dumps(report) + '\n')


# ---------------------------------------------------------------- 主流程
def train(args):
    hp, model, opt, (noise, scale_rng), first_step = setup(args)
    perturb_g(model, args)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(model.config_dict(), indent=2))
    (out / 'arguments.json').write_text(json.dumps(vars(args), indent=2))

    rules = rules_dict['all'] if args.rule == 'all' else [r.strip() for r in args.rule.split(',') if r.strip()]
    strategy = 'eager' if args.strategy == 'tbptt' else args.strategy
    window = args.window
    if window < 0:
        raise ValueError('window must be nonnegative; 0 means full BPTT')
    hard_set = set(t.strip() for t in args.hard_tasks.split(',') if t.strip())
    bias_probs = None
    urn = None
    if getattr(args, 'urn', False):
        from toolkit.urn import UrnSampler
        boost = {}
        for kv in args.urn_boost.split(','):
            if '=' in kv:
                k, v = kv.split('=', 1); boost[k.strip()] = float(v)
        urn = UrnSampler(seed=args.seed, rules=rules, rho=args.urn_rho, novelty=True, boost=boost)
        print('[urn] colors=%d balls=%d rho=%.1f boost=%s' % (urn.n_color, urn.n_balls, args.urn_rho, boost), flush=True)
    if args.task_bias:
        bias = {}
        for kv in args.task_bias.split(','):
            if '=' in kv:
                k, v = kv.split('=', 1)
                bias[k.strip()] = float(v)
        probs = np.array([bias.get(r, 1.0) for r in rules], dtype=float)
        bias_probs = probs / probs.sum()
        print('[task_bias] %s' % {r: round(float(p), 4) for r, p in zip(rules, bias_probs) if p > 0.05}, flush=True)
    print(json.dumps(dict(input_scale=[args.input_scale_lo, args.input_scale_hi],
                          hard_tasks=sorted(hard_set),
                          hard_scale=[args.hard_scale_lo, args.hard_scale_hi])), flush=True)

    warm = None if args.steady_warmup_ms < 0 else args.steady_warmup_ms
    steady_gen = torch.Generator(device=args.device).manual_seed(args.seed + 17)
    steady_pool, steady_info = model.steady_pool(args.steady_pool, steady_gen,
                                                 warmup_ms=warm, chunk=args.steady_chunk)
    print(json.dumps(dict(steady_init=True, method=steady_info['method'],
                          warmup_ms=steady_info['warmup_ms'],
                          pool=int(steady_pool[0].shape[0]), refresh=args.steady_refresh)), flush=True)

    previous_grad = None
    for step in range(first_step, first_step + args.steps):
        if urn is not None:
            rule = urn.draw_rule()
        elif bias_probs is not None:
            rule = rules[int(hp['rng'].choice(len(rules), p=bias_probs))]
        else:
            rule = hp['rng'].choice(rules)
        tr, x, y, mask = make_batch(rule, hp, args, hard_set, scale_rng)
        if step > first_step and args.steady_refresh > 0 and step % args.steady_refresh == 0:
            steady_pool, _ = model.steady_pool(args.steady_pool, steady_gen,
                                               warmup_ms=warm, chunk=args.steady_chunk)
        loss, pred, cos, raw_norm, norm, elapsed, previous_grad = train_step(
            model, opt, args, strategy, window, x, y, mask, noise, steady_pool, previous_grad)
        log_step(out, args, step, rule, loss, pred, tr, cos, raw_norm, norm, elapsed, model)
        save_latest(out, model, opt, step, hp, noise, scale_rng)
        if (step + 1) % args.eval_every == 0 or step == first_step + args.steps - 1:
            run_eval(out, model, rules, args, strategy, step)


# ---------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser()
    g = p.add_argument_group('任务与优化')
    g.add_argument('--rule', default='fdgo', help="单任务 / 逗号列表 / 'all'")
    g.add_argument('--steps', type=int, default=100)
    g.add_argument('--batch', type=int, default=8)
    g.add_argument('--seed', type=int, default=1)
    g.add_argument('--lr', type=float, default=1e-3)
    g.add_argument('--g_lr', type=float, default=1e-4)
    g.add_argument('--max_grad_norm', type=float, default=10.0)
    g.add_argument('--eval_every', type=int, default=50)
    g.add_argument('--eval_batches', type=int, default=8)

    g = p.add_argument_group('物理与数值')
    g.add_argument('--dt', type=float, default=0.20)
    g.add_argument('--n_e', type=int, default=205)
    g.add_argument('--n_i', type=int, default=51)
    g.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    g.add_argument('--strategy', choices=['eager', 'checkpoint', 'tbptt', 'fused', 'compiled', 'triton'],
                   default='triton' if torch.cuda.is_available() else 'checkpoint')
    g.add_argument('--window', type=int, default=0, help='反传窗长（0=整条 BPTT）')
    g.add_argument('--surrogate_gain', type=float, default=0.01)
    g.add_argument('--block', type=int, default=400)
    g.add_argument('--tau_rate', type=float, default=100.0)
    g.add_argument('--readout_window', type=int, default=5)
    g.add_argument('--tau_de', type=float, default=2.0)
    g.add_argument('--tau_di', type=float, default=9.0)
    g.add_argument('--tau_r', type=float, default=0.5)
    g.add_argument('--g_ee', type=float, default=0.006)
    g.add_argument('--g_ie', type=float, default=0.012)
    g.add_argument('--g_ei', type=float, default=0.090)
    g.add_argument('--g_ii', type=float, default=0.155)

    g = p.add_argument_group('稳态初始化')
    g.add_argument('--steady_pool', type=int, default=512)
    g.add_argument('--steady_warmup_ms', type=float, default=-1.0, help='<0 = 用模型默认')
    g.add_argument('--steady_refresh', type=int, default=5000, help='0 = 只生成一次')
    g.add_argument('--steady_chunk', type=int, default=32)

    g = p.add_argument_group('正则与惩罚')
    g.add_argument('--rate_reg', type=float, default=0.0)
    g.add_argument('--rate_target_hz', type=float, default=25.0)
    g.add_argument('--ring_weight', type=float, default=1.0)
    g.add_argument('--angle_loss_weight', type=float, default=0.0)
    g.add_argument('--l1_h', type=float, default=0.0)
    g.add_argument('--l2_h', type=float, default=0.0)
    g.add_argument('--l1_weight', type=float, default=0.0)
    g.add_argument('--l2_weight', type=float, default=0.0)
    g.add_argument('--fix_hinge_weight', type=float, default=0.0)
    g.add_argument('--fix_hinge_thresh', type=float, default=0.0)
    g.add_argument('--fix_hinge_margin', type=float, default=0.1)
    g.add_argument('--peak_width_weight', type=float, default=0.0)

    g = p.add_argument_group('输入缩放与其他')
    g.add_argument('--input_scale_lo', type=float, default=1.0)
    g.add_argument('--input_scale_hi', type=float, default=1.0)
    g.add_argument('--hard_tasks', default='dmsgo,dmsnogo,dmcgo,dmcnogo')
    g.add_argument('--hard_scale_lo', type=float, default=1.0)
    g.add_argument('--hard_scale_hi', type=float, default=1.0)
    g.add_argument('--learn_tau_di', action='store_true', help='tau_di 作为可学习参数')
    g.add_argument('--init_mode', choices=['none', 'gauss', 'uniform'], default='none',
                   help='载入后对 raw_g 施加扰动；uniform 与 gauss 同方差')
    g.add_argument('--init_sigma', type=float, default=0.2)
    g.add_argument('--task_bias', default='', help='按任务加权采样，如 dmsnogo=3.0,dm2=2.0')
    g.add_argument('--urn', action='store_true', help='用 Urn Model with Triggering 采样任务')
    g.add_argument('--urn_rho', type=float, default=10.0)
    g.add_argument('--urn_boost', default='contextdelaydm2=8,multidelaydm=4,dmsnogo=4')
    g.add_argument('--resume', help='本地训练 ckpt')
    g.add_argument('--out', default=str(Path(__file__).parent / 'runs' / 'fdgo_independent'))
    return p


if __name__ == '__main__':
    train(build_parser().parse_args())
