"""训练循环（清晰版）：每个函数只负责一件事。

职责划分
--------
_build_config        : 读 run_dir/config.json + 覆盖项
_build_arms          : 构建各 method 的网络与优化器
_restore             : 从 latest.pt 续训（校验算法版本/步数一致）
_init_steady         : 构建/刷新 settle 状态池
_open_logs           : 打开 train.jsonl / eval.jsonl
_make_fr             : 每步新建 FR 正则对象（状态按 step 重置）
_forward_backward    : 调用 bptt 或 eprop 求 pred/loss/梯度
_apply_grad_ema      : 可选梯度 EMA
_make_log_row        : 组装 train.jsonl 的一行
_evaluate_and_log    : held-out 评估并写 eval.jsonl
_save_checkpoint     : latest.pt + ckpt_XXXXXXX.pt
_write_meta/_summary : meta.json / summary.json
train                : 只做编排
"""
import json
import time
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch

from toolkit.training import task_hp, clip_gradients
from . import ALGORITHM, TAGS
from .bptt import bptt_gradients
from .hemostasis import FiringRateHomeostasis, PopulationRate
from .traces import Stdp
from .learning import EpropOptions, eprop_gradients
from .models import build_models, cosine, load_config, make_optimizer, raw_grads
from .readout import trial_performance
from .tasks import evaluate, make_batch

Batch = namedtuple('Batch', 'x y mask')
CLIP_NORM = 10.0
SUMMARY_TAIL = 500
LOG_EVERY = 100
EVAL_REPS_PER_TASK = 4          # task_default_delays 时每任务的评估批次数


# ---------------------------------------------------------------- 运行前准备
def _build_config(args):
    cfg = load_config(args.run_dir)
    if getattr(args, 'input_shift', None) is not None:
        if not np.isfinite(args.input_shift):
            raise ValueError('input_shift 必须为有限值')
        cfg.input_shift = args.input_shift
    if args.poisson_hz is not None:
        print('override poisson_hz: %g -> %g' % (cfg.poisson_hz, args.poisson_hz), flush=True)
        cfg.poisson_hz = float(args.poisson_hz)
    if args.encoder_scale != 1.0:
        cfg.input_hz = cfg.input_hz * args.encoder_scale
    if cfg.input_layer or cfg.readout != 'rate_state':
        raise ValueError('trainer 只支持 rate_state 读出的独立 EI 网络')
    return cfg


class TaskAdam:
    """共享网络参数。每个任务只推进自己的两个矩与 step。"""
    def __init__(self, net, args):
        self.net, self.args = net, args
        self.by_task = {}

    def for_task(self, task):
        if task not in self.by_task:
            self.by_task[task] = make_optimizer(self.net, self.args.lr, self.args.g_lr)
        return self.by_task[task]

    def state_dict(self):
        return {'tasks': {k: v.state_dict() for k, v in self.by_task.items()}}

    def load_state_dict(self, state):
        for k, v in state['tasks'].items():
            self.for_task(k).load_state_dict(v)


def _stdp(args):
    if args.stdp:
        return Stdp(args.stdp_beta_s, args.stdp_beta_d, args.stdp_plus_ms,
                    args.stdp_minus_ms, args.stdp_history_ms, args.stdp_kappa, args.stdp_pair_lr,
                    getattr(args, 'stdp_post_adam', False))


def _build_arms(cfg, args, device):
    arms = tuple(args.arms) if args.arms else ('eprop_i_feedback',)
    if getattr(args, 'stdp_post_adam', False):
        if not args.stdp or args.stdp_pair_lr or not cfg.g_normalized or cfg.n_e < 2:
            raise ValueError('post-Adam 需要 --stdp、归一化 EE、至少两个 E，不能与 pair_lr 同用')
        if not (0 < args.stdp_floor <= 1 and 0 < args.stdp_wmax < float('inf')):
            raise ValueError('要求 0 < stdp_floor <= 1，stdp_wmax 有限且为正')
    population = args.population_e is not None or args.population_i is not None
    if (args.stdp or population) and not any(m != 'bptt' for m in arms):
        raise ValueError('STDP 和群体预算只适用于 e-prop')
    if args.stdp_pair_lr and (not args.stdp or not 0 < args.stdp_pair_lr < 1):
        raise ValueError('pair STDP requires --stdp and a positive fractional lr')
    if args.stdp:
        _stdp(args)
        if args.paired_baseline_full or args.paired_baseline:
            raise ValueError('STDP 暂不支持配对读出差分')
    if population:
        if args.fr_grad_weight or args.firing_homeo_reg:
            raise ValueError('群体预算与旧逐细胞 FR 请分开使用')
        if not all(np.isfinite(v) and v >= 0 for v in
                   (args.population_e or 0., args.population_i or 0.,
                    args.population_e_hz, args.population_i_hz)):
            raise ValueError('群体正则参数需非负且有限')
    if args.task_adam and args.grad_ema_beta:
        raise ValueError('按任务 Adam 不使用跨任务梯度 EMA')
    models = build_models(cfg, args.seed, device, sigma=args.init_sigma)
    if args.external_scale != 1.0:
        for net in models.values():
            with torch.no_grad():
                net.external_g.mul_(args.external_scale)
    models = {m: models[m] for m in arms}
    if args.tonic_e != 0.0:
        with torch.no_grad():
            for net in models.values():
                net.tonic[:cfg.n_e] = float(args.tonic_e)
        print('[tonic] E 群 tonic = %.4f' % args.tonic_e, flush=True)
    if args.warmup_ms > 0:
        for net in models.values():
            object.__setattr__(net.cfg, 'initial_warmup_ms', float(args.warmup_ms))
    opts = {m: TaskAdam(models[m], args) if args.task_adam else
            make_optimizer(models[m], args.lr, args.g_lr) for m in arms}
    return arms, models, opts


def _restore(models, opts, out, arms, plan=None):
    """加载 latest.pt；返回起始 step。"""
    done = {}
    for m in arms:
        path = out / m / 'latest.pt'
        if not path.exists():
            continue
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if ck['config'].get('input_shift', 0.) != models[m].cfg.input_shift:
            raise RuntimeError('checkpoint input_shift 不一致')
        if ck.get('plan') != plan:
            raise RuntimeError('checkpoint 的 STDP、动量或群体预算设置不匹配')
        if ck.get('algorithm') != ALGORITHM:
            raise RuntimeError('checkpoint 算法版本不符（%s）；请换新 --out，不要混跑'
                               % ck.get('algorithm'))
        missing, unexpected = models[m].load_state_dict(ck['model'], strict=False)
        if unexpected or set(missing) - {'tonic'}:
            raise RuntimeError('checkpoint 权重不匹配: missing=%r unexpected=%r'
                               % (missing, unexpected))
        opts[m].load_state_dict(ck['optimizer'])
        done[m] = int(ck['step'])
    if not done:
        return 0
    if len(done) != len(arms) or len(set(done.values())) != 1:
        raise RuntimeError('各 arm 的续训 step 不一致: %r' % done)
    start = done[arms[0]]
    print('[resume] step %d' % start, flush=True)
    return start


def _apply_lr(opts, arms, args):
    """续训时用命令行 lr 覆盖 optimizer 里恢复出来的旧 lr（组0=raw_g, 组1=其余）。"""
    for m in arms:
        o = opts[m]
        optimizers = (list(o.by_task.values()) if isinstance(o, TaskAdam) else [o])
        for opt in optimizers:
            for i, g in enumerate(opt.param_groups):
                g['lr'] = args.g_lr if i == 0 else args.lr
    print('[lr] 续训实际学习率: lr=%.3g g_lr=%.3g' % (args.lr, args.g_lr), flush=True)


def _init_steady(models, args, device, arms):
    steady = {m: None for m in arms}
    if args.steady_pool <= 0:
        return steady
    gen = torch.Generator(device=device).manual_seed(args.seed + 31)
    warm = None if args.steady_warmup_ms < 0 else args.steady_warmup_ms
    for m in arms:
        if args.stdp:
            gen.manual_seed(args.seed + 31)
        pool, _info = models[m].steady_pool(args.steady_pool, gen, warmup_ms=warm, chunk=16)
        steady[m] = pool
        print('[steady_pool] arm=%s size=%d' % (m, int(pool[0].shape[0])), flush=True)
    return steady


def _refresh_steady(models, steady, args, device, arms, step):
    if args.steady_pool <= 0 or args.steady_refresh <= 0 or step == 0 \
            or step % args.steady_refresh != 0:
        return
    warm = None if args.steady_warmup_ms < 0 else args.steady_warmup_ms
    for m in arms:
        if steady[m] is None:
            continue
        gen = torch.Generator(device=device).manual_seed(args.seed + 31 + step)
        steady[m], _ = models[m].steady_pool(args.steady_pool, gen, warmup_ms=warm, chunk=16)
    print('[steady_pool] refresh at step %d' % step, flush=True)


def _open_logs(out, arms):
    for m in arms:
        (out / m).mkdir(parents=True, exist_ok=True)
    return {m: open(out / m / 'train.jsonl', 'a', encoding='utf-8') for m in arms}


def _write_meta(out, args, cfg, arms, start, readout_mode):
    meta = dict(args=vars(args), config=cfg.__dict__, methods=list(arms),
                start_step=start, algorithm=ALGORITHM,
                eprop_readout_effective=readout_mode,
                eprop_gamma_effective=float(args.eprop_gamma))
    (out / 'meta.json').write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding='utf-8')


# ---------------------------------------------------------------- 任务采样
def _task_plan(args):
    tasks = list(args.rules) if args.rules else [args.rule]
    weights = np.ones(len(tasks), dtype=float)
    if args.task_bias:
        for item in args.task_bias.split(','):
            name, value = item.split('=')
            if name.strip() in tasks:
                weights[tasks.index(name.strip())] = float(value)
    prob = weights / weights.sum()
    hp = task_hp(args.seed + 100)
    if not args.task_default_delays:
        hp['memory_delay_ms'] = [float(d) for d in args.delays]
    rng = np.random.RandomState(args.seed + 7777)
    return tasks, prob, hp, rng


# ---------------------------------------------------------------- 单步
def _readout_mode(args, cfg):
    """内部率 r 的定义：rate_count 配置必须用 task-step 平均计数率（不用 EMA）。"""
    if getattr(cfg, 'rate_count', False):
        if args.eprop_readout == 'ema':
            raise ValueError('rate_count=True 时内部 r 必须用平均速率（count），不允许 ema')
        return 'count'
    return args.eprop_readout or 'ema'


def _make_fr(args, cfg):
    if args.population_e is not None or args.population_i is not None:
        return PopulationRate(cfg.n_e, args.population_e or 0.,
                              args.population_i or 0., args.population_e_hz, args.population_i_hz)
    if args.firing_homeo_reg <= 0 and args.fr_grad_weight <= 0:
        return None
    return FiringRateHomeostasis(
        cfg.n_e, cfg.n_i,
        target_e_hz=args.firing_homeo_target_e_hz,
        target_i_hz=args.firing_homeo_target_i_hz,
        lambda_f=args.firing_homeo_lambda,
        only_e=bool(args.firing_homeo_only_e),
        grad_weight=args.fr_grad_weight)


def _forward_backward(net, method, batch, gen, args, cfg, mode, fr, steady_pool,
                      gen_seed=None, metrics=None, audit=None):
    if method == 'bptt':
        return bptt_gradients(net, batch.x, batch.y, batch.mask, gen,
                              paired_baseline=bool(getattr(args, 'paired_baseline', False)),
                              generator_seed=gen_seed)
    opts = EpropOptions(eprop_gamma=args.eprop_gamma,
                        task_loss_weight=args.task_loss_weight,
                        i_feedback=(method == 'eprop_i_feedback'),
                        i_grad_scale=args.i_grad_scale,
                        fr=fr,
                        fr_penalty_weight=args.firing_homeo_reg,
                        use_compiled_trace=not args.eager_trace,
                        readout_mode=mode,
                        paired_baseline=bool(getattr(args, 'paired_baseline', False)),
                        paired_baseline_full=bool(getattr(args, 'paired_baseline_full', False)),
                        generator_seed=gen_seed, stdp=_stdp(args), metrics=metrics, audit=audit)
    return eprop_gradients(net, batch.x, batch.y, batch.mask, gen,
                           options=opts, steady_pool=steady_pool)


@torch.no_grad()
def _gate_ee(net, metrics, before, floor, wmax, task_grad):
    """仅缩放 Adam 的 EE 净位移（任务+FR），不重写动量。自连接沿用 Adam。"""
    p = net.raw_g_ee
    corr = metrics.pop('_association')
    # 在归一化电导空间插值；双精度避免 softplus 往返导致微小更新翻转。
    old = torch.nn.functional.softplus(before.double())
    proposed = torch.nn.functional.softplus(p.double())
    delta = proposed - old
    u = (old / wmax).clamp(max=1.)
    gate = torch.where(delta > 0, (1-u)*corr, u*(1-corr))
    gate = (floor + (1-floor)*gate).fill_diagonal_(1.)
    target = old + gate * delta
    raw = target + torch.log(-torch.expm1(-target))
    p.copy_(torch.where(gate == 1, p, raw.clamp(torch.minimum(p, before), torch.maximum(p, before))))
    actual = torch.nn.functional.softplus(p.double()) - old
    off = ~torch.eye(len(p), dtype=torch.bool, device=p.device)
    raw_step = p - before
    neg_grad = -task_grad
    actual_cos = cosine(actual[off], delta[off])
    adam_cos = cosine(raw_step[off], neg_grad[off])
    metrics.update(stdp_corr_mean=float(corr[off].mean()), stdp_gate_mean=float(gate[off].mean()),
                   stdp_ee_norm_ratio=float(actual[off].norm()/delta[off].norm().clamp_min(1e-30)),
                   stdp_gate_step_cos=actual_cos, adam_step_task_grad_cos=adam_cos,
                   stdp_sign_preserved=float(((actual[off] * delta[off]) >= 0).float().mean()))


@torch.no_grad()
def _pair_update(net, metrics, lr, previous):
    # 在物理电导空间进行加性更新，限制在 [1e-6, 4] 个参考电导。
    p = net.raw_g_ee
    ref = net.cfg.g_ref_ee if net.cfg.g_normalized else net.cfg.g_ee
    scale = 1. if net.cfg.g_normalized else ref
    w = torch.nn.functional.softplus(p)
    change = metrics.pop('_pair') * (lr * scale)
    target = (w + change).clamp(1e-6 * scale, 4 * scale)
    old = p.diagonal().clone()
    p.copy_(target + torch.log(-torch.expm1(-target)))
    p.diagonal().copy_(old)
    delta = torch.nn.functional.softplus(p) - w
    metrics.update(pair_delta_norm=float(delta.norm() * ref / scale),
                   pair_mean=float(delta.mean() / scale),
                   adam_ee_norm=float((w * (ref / scale) - previous).norm()),
                   pair_bound=float((target != w + change).float().mean()))


def _apply_grad_ema(net, ema, beta):
    """对每个参数梯度做 EMA 平滑（beta=0 时不做）。"""
    if beta <= 0:
        return
    for name, prm in net.named_parameters():
        if prm.grad is None:
            continue
        prev = ema.get(name)
        if prev is None:
            prev = torch.zeros_like(prm)
            ema[name] = prev
        prev.mul_(beta).add_(prm.grad, alpha=1.0 - beta)
        prm.grad.copy_(prev)


def _make_log_row(step, method, rule, loss, pred, trial, grads, before, physical,
                  net, previous_grads, seconds):
    row = dict(step=step + 1, method=method, rule=rule, loss=float(loss.detach()),
               perf=trial_performance(pred, trial.y_loc), seconds=seconds,
               struct_Q_ee=None, struct_Q_ei=None, struct_Q_ie=None, struct_Q_ii=None,
               rate_budget_loss=0.0, i_rate_budget_loss=0.0)
    new_physical = list(net.couplings())
    for tag, old_phys, new_phys in zip(TAGS, physical, new_physical):
        raw = getattr(net, 'raw_g_' + tag).detach()
        ref = previous_grads.get(tag)
        if ref is None:
            ref = torch.zeros_like(grads[tag])
        row[tag + '_grad_norm'] = float(grads[tag].norm())
        row[tag + '_grad_cos_previous'] = cosine(grads[tag], ref)
        row[tag + '_delta_raw'] = float((raw - before[tag]).norm())
        row[tag + '_delta_physical'] = float((new_phys.detach() - old_phys).norm())
    return row


# ---------------------------------------------------------------- 结构 Q
def _load_q_labels(path, cfg, device):
    if not path:
        return None, None
    cj = json.loads(Path(path).read_text(encoding='utf-8'))
    n_units = int(cj['n_units'])
    if n_units != cfg.n_e:
        print('[struct_mod] cluster json 的 n_units=%d 与 cfg.n_e=%d 不符，跳过 Q'
              % (n_units, cfg.n_e), flush=True)
        return None, None
    labels = -np.arange(1, n_units + 1, dtype=np.int64)
    labels[np.asarray(cj['unit_ids'], int)] = np.asarray(cj['labels'], int)
    lab = torch.as_tensor(labels, device=device, dtype=torch.long)
    print('[struct_mod] Q 记录已启用：%d clusters' % len(set(labels.tolist())), flush=True)
    return lab, int(labels.max()) + 1


def _struct_q(net, cfg, lab_e, nclu):
    with torch.no_grad():
        sp = torch.nn.functional.softplus
        ref = (lambda k: float(getattr(cfg, 'g_ref_' + k))) if cfg.g_normalized else (lambda k: 1.0)
        A_ee = sp(net.raw_g_ee) * ref('ee')
        A_EI = sp(net.raw_g_ie) * ref('ie')     # 目标 I, 源 E
        A_IE = sp(net.raw_g_ei) * ref('ei')     # 目标 E, 源 I
        A_ii = sp(net.raw_g_ii) * ref('ii')
        lab_i = torch.stack([A_EI[:, lab_e == c].sum(1) for c in range(nclu)], 1).argmax(1)

        def modularity(A, ct, cs):
            m = A.sum().clamp_min(1e-12)
            same = (ct[:, None] == cs[None, :]).float()
            return float((((A - torch.outer(A.sum(1), A.sum(0)) / m) * same).sum() / m))

        return dict(ee=modularity(A_ee, lab_e, lab_e),
                    ei=modularity(A_EI, lab_i, lab_e),
                    ie=modularity(A_IE, lab_e, lab_i),
                    ii=modularity(A_ii, lab_i, lab_i))


# ---------------------------------------------------------------- eval / ckpt / 日志
def _evaluate_and_log(models, args, tasks, device, step, eval_path):
    rows = evaluate(models, args.delays, args.seed + 500, args.eval_trials, device,
                    rules=tasks, warmup_ms=args.warmup_ms,
                    task_default_delays=args.task_default_delays,
                    no_input_noise=args.no_input_noise)
    with eval_path.open('a', encoding='utf-8') as f:
        for r in rows:
            r['step'] = step
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('[eval] step %d | perf %s' % (
        step, {r['rule'] + '/' + r['method'] + '@%dms' % r['delay_ms']: round(r['perf'], 3)
               for r in rows}), flush=True)


def _save_checkpoint(out, models, opts, arms, step, cfg, plan=None, latest_only=False):
    for m in arms:
        ck = dict(model=models[m].state_dict(), optimizer=opts[m].state_dict(),
                  step=step, config=cfg.__dict__, method=m, algorithm=ALGORITHM, plan=plan)
        d = out / m
        torch.save(ck, d / 'latest.pt')
        if not latest_only:
            torch.save(ck, d / ('ckpt_%07d.pt' % step))


def _print_progress(step, start, steps, t0):
    elapsed = time.time() - t0
    rate = (step - start) / elapsed if elapsed > 0 else float('nan')
    eta_min = (steps - step) / rate / 60.0 if rate and rate == rate else float('nan')
    print('[%d/%d] %.1f s | %.2f s/step | ETA %.1f min'
          % (step, steps, elapsed, 1.0 / rate if rate else float('nan'), eta_min), flush=True)


def _write_summary(out, arms, tasks, eval_path, logs):
    summary = {}
    for m in arms:
        hist = [json.loads(l) for l in (out / m / 'train.jsonl').open(encoding='utf-8') if l.strip()]
        tail = hist[-SUMMARY_TAIL:]
        ev = [json.loads(l) for l in eval_path.open(encoding='utf-8') if l.strip()]
        ev = [r for r in ev if r['method'] == m]
        last = ev[-EVAL_REPS_PER_TASK * len(tasks):] if len(tasks) else ev
        summary[m] = dict(final_loss=float(np.mean([r['loss'] for r in tail])),
                          final_perf=float(np.mean([r['perf'] for r in tail])),
                          eval_perf={(r['rule'] + '@%d' % r['delay_ms']): r['perf']
                                     for r in last},
                          steps=len(hist))
    (out / 'summary.json').write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    for f in logs.values():
        f.close()
    return summary


# ---------------------------------------------------------------- 编排
def train(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device
    cfg = _build_config(args)
    mode = _readout_mode(args, cfg)
    if args.stdp and mode == 'count':
        # 评估走 net.forward，需与显式 e-prop 计数窗一致。
        object.__setattr__(cfg, 'rate_count', True)
    lab_e, nclu = _load_q_labels(args.cluster_json, cfg, device)

    arms, models, opts = _build_arms(cfg, args, device)
    plan = None
    if args.stdp or args.task_adam or args.population_e is not None or args.population_i is not None:
        plan = {k: v for k, v in vars(args).items()
                if (k.startswith(('stdp', 'population_')) or k == 'task_adam')
                and (k != 'stdp_pair_lr' or v)}
        if not getattr(args, 'stdp_post_adam', False):
            for key in ('stdp_post_adam', 'stdp_floor', 'stdp_wmax'):
                plan.pop(key, None)  # 兼容旧 checkpoint
        if getattr(args, 'stdp_post_adam', False):
            plan['stdp_rule'] = 'post_adam_association_v1'
        elif args.stdp and not args.stdp_pair_lr:
            plan['stdp_rule'] = 'relative_pair_eligibility_v1'
        plan['mode'] = mode
    start = _restore(models, opts, out, arms, plan)
    _apply_lr(opts, arms, args)
    steady = _init_steady(models, args, device, arms)
    _write_meta(out, args, cfg, arms, start, mode)

    tasks, prob, hp, task_rng = _task_plan(args)
    if start and args.stdp:
        # 旧 checkpoint 没有保存任务随机流。重放 CPU 采样，避免续跑时重复前半段。
        from toolkit.training import generate_trials
        for _ in range(start):
            task = tasks[task_rng.choice(len(tasks), p=prob)]
            generate_trials(task, hp, 'random', batch_size=args.batch,
                            noise_on=not args.no_input_noise)
    logs = _open_logs(out, arms)
    eval_path = out / 'eval.jsonl'
    prev_grads = {(m, t): {} for m in arms for t in tasks}
    grad_ema = {m: {} for m in arms}

    t0 = time.time()
    step = start
    try:
        while step < args.steps:
            task = tasks[task_rng.choice(len(tasks), p=prob)]
            trial, x, y, mask = make_batch(task, hp, args.batch, device,
                                           noise_on=not args.no_input_noise)
            batch = Batch(x, y, mask)
            gen = torch.Generator(device=device).manual_seed(args.seed + 1000 + step)
            _refresh_steady(models, steady, args, device, arms, step)

            for m in arms:
                if args.stdp:
                    gen.manual_seed(args.seed + 1000 + step)
                t_arm = time.time()
                net = models[m]
                net.zero_grad(set_to_none=True)
                before = {t: getattr(net, 'raw_g_' + t).detach().clone() for t in TAGS}
                physical = [g.detach().clone() for g in net.couplings()]
                fr = _make_fr(args, cfg)
                metrics = {}
                pred, loss = _forward_backward(net, m, batch, gen, args, cfg, mode, fr,
                                               steady[m], gen_seed=args.seed + 1000 + step, metrics=metrics)
                grads = raw_grads(net)
                _apply_grad_ema(net, grad_ema[m], args.grad_ema_beta)
                metrics["grad_norm"], metrics["clipped_norm"] = clip_gradients(net, CLIP_NORM)
                optimizer = opts[m].for_task(task) if args.task_adam else opts[m]
                if args.task_adam:
                    for tag in TAGS:
                        p = getattr(net, 'raw_g_' + tag)
                        moment = optimizer.state.get(p, {}).get('exp_avg')
                        if moment is not None:
                            metrics[tag + '_cos_momentum'] = cosine(grads[tag], moment)
                optimizer.step()
                if '_association' in metrics:
                    _gate_ee(net, metrics, before['ee'], args.stdp_floor, args.stdp_wmax,
                             grads['ee'])
                if '_pair' in metrics:
                    _pair_update(net, metrics, args.stdp_pair_lr, physical[0])

                row = _make_log_row(step, m, task, loss, pred, trial, grads,
                                    before, physical, net,
                                    prev_grads[(m, task)], time.time() - t_arm)
                row.update(metrics)
                if lab_e is not None:
                    q = _struct_q(net, cfg, lab_e, nclu)
                    row.update(struct_Q_ee=q['ee'], struct_Q_ei=q['ei'],
                               struct_Q_ie=q['ie'], struct_Q_ii=q['ii'])
                prev_grads[(m, task)] = grads
                logs[m].write(json.dumps(row, ensure_ascii=False) + '\n')
                logs[m].flush()

            step += 1
            if step % args.eval_every == 0 or step == args.steps:
                _evaluate_and_log(models, args, tasks, device, step, eval_path)
            if step % args.ckpt_every == 0 or step == args.steps:
                _save_checkpoint(out, models, opts, arms, step, cfg, plan)
            if step % LOG_EVERY == 0 or step == args.steps:
                _print_progress(step, start, args.steps, t0)
    except KeyboardInterrupt:
        print('[interrupt] saving latest ckpt ...', flush=True)
        _save_checkpoint(out, models, opts, arms, step, cfg, plan, latest_only=True)
        raise

    summary = _write_summary(out, arms, tasks, eval_path, logs)
    print('[done] %.1f min | summary: %s'
          % ((time.time() - t0) / 60.0, json.dumps(summary, ensure_ascii=False)), flush=True)
