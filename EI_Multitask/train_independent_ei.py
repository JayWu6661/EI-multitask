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
STRUCT_MOD_LABELS = None      # cluster labels (torch tensor, device)
STRUCT_MOD_CROSS = None       # cross-cluster mask (torch bool tensor)
LOOP_REGS = ('l1_h', 'l2_h', 'l1_weight', 'l2_weight')               # 优化器外、随 loss 的权重项


# ---------------------------------------------------------------- 优化器 / 单 trial 反传
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Muon 的 Newton-Schulz 正交化（近似 U V^T）。"""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.float32)
    X = X / (X.norm() + eps)
    transposed = (X.size(0) > X.size(1))
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon：对二维参数做动量 + Newton-Schulz 正交化。"""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        for grp in self.param_groups:
            lr, mom = grp['lr'], grp['momentum']
            for p_ in grp['params']:
                if p_.grad is None:
                    continue
                buf = self.state[p_].get('buf')
                if buf is None:
                    buf = self.state[p_] = {'buf': torch.zeros_like(p_)}
                    buf = self.state[p_]['buf']
                buf.mul_(mom).add_(p_.grad)
                g = p_.grad.add(buf, alpha=mom) if grp['nesterov'] else buf
                if g.dim() == 2:
                    o = zeropower_via_newtonschulz5(g, steps=grp['ns_steps'])
                    o = o * max(1.0, g.size(0) / g.size(1)) ** 0.5
                else:
                    o = g
                p_.add_(o, alpha=-lr)


class MultiOpt:
    """把多个子优化器包成一个，对外接口与单优化器一致。"""

    def __init__(self, opts):
        self.opts = list(opts)
        self.param_groups = []
        for o in self.opts:
            self.param_groups.extend(o.param_groups)

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        for o in self.opts:
            o.step()

    def state_dict(self):
        return {'opts': [o.state_dict() for o in self.opts]}

    def load_state_dict(self, sd):
        if isinstance(sd, dict) and 'opts' in sd:
            for o, s2 in zip(self.opts, sd['opts']):
                o.load_state_dict(s2)


def build_muon(model, lr=0.02, g_lr=None):
    """二维参数用 Muon，一维/标量参数用 Adam。"""
    mat, vec = [], []
    for name_, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        (mat if prm.dim() == 2 else vec).append(prm)
    groups = [dict(params=mat, lr=lr, momentum=0.95, nesterov=True, ns_steps=5)]
    opts = [Muon(groups)]
    if vec:
        opts.append(torch.optim.Adam([{'params': vec, 'lr': lr * 0.01}]))
    return MultiOpt(opts)


# ---------------------------------------------------------------- Lyapunov 临界性投影
_LYA = {'step': 0, 'sigma': None, 'applied': 0}
_GREFSP = {'ee': 0.006, 'ie': 0.012, 'ei': 0.099, 'ii': 0.1783}


def measure_lyapunov(model, n_trials=16, ms=200, delta=1e-3):
    """单次状态扰动 ⇒ 拟合 σ = dlog‖δ‖/dt (1/ms)。两次 rollout，无梯度。"""
    cfg = model.cfg
    dev = next(model.parameters()).device
    ne = cfg.n_e
    with torch.no_grad():
        gen = torch.Generator(device=dev).manual_seed(7)
        st, _ = model.settle(n_trials, gen, warmup_ms=6000.0)
        ext = torch.zeros(n_trials, ne + cfg.n_i, device=dev)
        rnd = torch.randn(n_trials, ne + cfg.n_i, device=dev)
        rnd = rnd / rnd.norm(dim=1, keepdim=True)
        st1 = list(st)
        st1[1] = st1[1] + delta * rnd
        st1 = tuple(st1)

        def rollout(state):
            cur = state
            trace = []
            for _ in range(ms):
                o = model.step(cur, ext)
                cur = tuple(x.detach() for x in o)
                trace.append(torch.stack([cur[0][:, :ne].mean(1),
                                          cur[1][:, :ne].mean(1),
                                          cur[2][:, :ne].mean(1)]).sum(0))
            return torch.stack(trace)

        a = rollout(st)
        b = rollout(st1)
        d = (b - a).abs().mean(1)
        nz = (d > 1e-10).nonzero().flatten()
        if len(nz) < 20:
            return None
        t0 = int(nz[0])
        seg = slice(t0, min(t0 + 120, len(d)))
        t = torch.arange(seg.start, seg.stop, dtype=d.dtype, device=d.device)
        y = torch.log(d[seg] + 1e-15)
        tm, ym = t - t.mean(), y - y.mean()
        sigma = float((tm * ym).sum() / (tm * tm).sum())
        return sigma


def project_lyapunov(model, args):
    """σ > target 时把 g 整体乘 f = exp(target − σ)（单次上限 lya_max_step）。"""
    sigma = measure_lyapunov(model)
    if sigma is None:
        return None, None
    _LYA['sigma'] = sigma
    if sigma <= args.lya_target:
        return sigma, 1.0
    f = float(torch.exp(torch.tensor(args.lya_target - sigma)))
    f = max(f, 1.0 - float(args.lya_max_step))
    with torch.no_grad():
        for k in _GREFSP:
            prm = getattr(model, 'raw_g_' + k)
            eff = torch.nn.functional.softplus(prm)
            new = torch.clamp(f * eff, min=1e-9)
            prm.copy_(torch.log(torch.expm1(new)))
    _LYA['applied'] += 1
    return sigma, f


# ---------------------------------------------------------------- 训练中 Q 探针（按项目定义 ✓）
_MOD = {'best': -1.0, 'hist': [], 'step': 0, 'hp': None, 'rules': None, 'out': None}
# 长任务鲁棒性：偶发非有限梯度时跳过该步而不是整run退出（连续太多次才中止）
_SKIP = {'n': 0, 'consec': 0, 'max_consec': 200}
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'pytorch' / 'analysis'))
try:
    from clustering import affinity_graph, graph_modularity
except Exception:
    affinity_graph = None
    graph_modularity = None


@torch.no_grad()
def probe_q(model, hp, rules, k_scan_max=40, batch=32, trial_seed=1, noise_seed=7):
    """训练中 Q 探针：口径与 analysis/tv_modularity_yang.py 逐行一致。

    每个 rule 用 test 模式 trial（noise_on=False）整段 rollout，取 fix1 结束后的 E 率态
    （state[9]）；跨 trial 求方差、按时间平均 → 活跃单元(方差和>1e-3) → 行 max 归一化
    → kNN(10) 亲和图 → KMeans k=2..k_scan_max → Newman Q。
    trial_seed / noise_seed 固定 ⇒ 每次探针的 trial 参数与背景噪声完全相同，曲线可比。
    返回 {'Q': max_k Q(k), 'k': argmax_k, 'n_active', 'mean_rate_hz'} 或 None。
    """
    if affinity_graph is None:
        raise RuntimeError('无法导入 clustering')
    from sklearn.cluster import KMeans
    dev = next(model.parameters()).device
    ne = model.cfg.n_e
    hp = dict(hp)
    hp['batch_size'] = int(batch)
    hp['rng'] = np.random.RandomState(int(trial_seed) + 1000)   # 同 tv_modularity_yang
    import task as _task_long      # 同 variance.py 的 `import task as _task`：Q 始终用 task.py 的 test trial
    strategy = 'triton' if dev.type == 'cuda' else 'eager'
    var = np.zeros((ne, len(rules)))
    rate_sum, rate_cnt = 0.0, 0
    for i, rule in enumerate(rules):
        tr = _task_long.generate_trials(rule, hp, 'test', noise_on=False)
        x = torch.as_tensor(tr.x, device=dev)
        trace = []
        # 每个 rule 重建一次噪声生成器：与 EIAdapter.forward 内的做法一致 ✓
        gen = torch.Generator(device=dev).manual_seed(int(noise_seed))
        model(x, state=model.initial_state(x.shape[1]), generator=gen,
              strategy=strategy, rate_trace=trace, run_readout=False)
        h = torch.stack(trace).cpu().numpy()              # (T, batch, n_e) 单位 25 Hz
        i0 = (tr.epochs.get('fix1') or (None, 0))[1] or 0
        h = h[int(i0):]
        var[:, i] = h.var(axis=1).mean(axis=0)            # 跨 trial 方差 → 时间平均 ✓
        rate_sum += float(h.mean()) * len(h) * h.shape[1]
        rate_cnt += len(h) * h.shape[1]
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    act = np.where(var.sum(axis=1) > 1e-3)[0]              # 活跃单元 ✓
    if act.size < 3:
        return None
    X = var[act]
    X = X / np.maximum(X.max(axis=1, keepdims=True), 1e-12)          # 行 max 归一化 ✓
    A = affinity_graph(X, method='knn', n_neighbors=10)              # kNN 图 ✓
    ks = list(range(2, min(int(k_scan_max), X.shape[0] - 1) + 1))
    Q = np.asarray([graph_modularity(
        KMeans(k, algorithm='lloyd', n_init=20, random_state=0).fit_predict(X), A)
        for k in ks])
    j = int(np.argmax(Q))
    return dict(Q=float(Q[j]), k=int(ks[j]), n_active=int(act.size),
                mean_rate_hz=25.0 * rate_sum / max(rate_cnt, 1))


def _louvain_labels(A, seed=0):
    """|W| 图上的 Louvain 社区（对称化后做无向划分）。"""
    import networkx as nx
    G = nx.from_numpy_array((A + A.T) / 2.0)
    comms = nx.algorithms.community.louvain_communities(G, weight='weight', seed=seed)
    lab = np.zeros(A.shape[0], dtype=int)
    for i, c in enumerate(comms):
        for u in c:
            lab[u] = i
    return lab


def _modularity(A, lab):
    """Leicht-Newman 有向模块度 Q = 1/m Σ_ij [A_ij - k_out_i k_in_j / m] δ(ci,cj)。"""
    A = np.asarray(A, dtype=float)
    m = A.sum()
    if m <= 0:
        return float('nan')
    kout, kin = A.sum(1), A.sum(0)
    q = 0.0
    for c in np.unique(lab):
        idx = lab == c
        q += A[np.ix_(idx, idx)].sum() - (kout[idx].sum() * kin[idx].sum()) / m
    return float(q / m)


def _bipartite(A):
    """非方阵块拼成 [[0,A],[Aᵀ,0]] 的二部图（节点数 = 目标数 + 源数）。"""
    nt, ns = A.shape
    M = np.zeros((nt + ns, nt + ns))
    M[:nt, nt:] = A
    M[nt:, :nt] = A.T
    return M


def structural_q(model):
    """权重矩阵口径的结构模块度（与论文一致的 Leicht-Newman + Louvain），逐块报告。"""
    with torch.no_grad():
        ee, ie, ei, ii = [x.detach().abs().double().cpu().numpy() for x in model.couplings()]
    out = {}
    for tag, A in (('ee', ee), ('ii', ii), ('ei', _bipartite(ei)), ('ie', _bipartite(ie))):
        lab = _louvain_labels(A)
        out['Q_' + tag] = _modularity(A, lab)
        out['k_' + tag] = int(len(np.unique(lab)))
    full = np.block([[ee, ei], [ie, ii]])
    lab = _louvain_labels(full)
    out['Q_full'] = _modularity(full, lab)
    out['k_full'] = int(len(np.unique(lab)))
    return out


def record_q(step, model, args):
    """按 --mod_mode 把模块度追加到 <out>/QA.jsonl。

    struct：只算结构 Q（耦合矩阵上的 Louvain + Leicht-Newman，秒级）；
    both  ：活动度 Q（probe_q：20 任务方差 + kNN(k=10) + KMeans + max_k，几十秒）+ 结构 Q。
    """
    mode = getattr(args, 'mod_mode', 'both')
    rec = None
    if mode in ('both', 'activity'):
        try:
            rec = probe_q(model, _MOD.get('hp') or {}, _MOD.get('rules') or [],
                          k_scan_max=int(args.mod_k_max), batch=int(args.mod_batch))
        except Exception as exc:
            import traceback
            print('[mod] 活动度探针失败: %r' % exc, flush=True)
            traceback.print_exc()
            rec = None
        if rec is None:
            if mode == 'activity':
                return None
        else:
            rec['step'] = int(step)
            if rec['Q'] > _MOD['best']:
                _MOD['best'] = rec['Q']
            rec['Q_best_so_far'] = _MOD['best']
    if rec is None:
        rec = {'step': int(step)}
    try:
        rec.update(structural_q(model))
    except Exception as exc:
        print('[mod] 结构 Q 计算失败: %r' % exc, flush=True)
    sq = '结构Q full=%.4f ee=%.4f ii=%.4f ei=%.4f ie=%.4f (k_full=%d)' % (
        rec.get('Q_full', float('nan')), rec.get('Q_ee', float('nan')),
        rec.get('Q_ii', float('nan')), rec.get('Q_ei', float('nan')),
        rec.get('Q_ie', float('nan')), rec.get('k_full', -1))
    if 'Q' in rec:
        print('[mod] step=%d  活动Q=%.4f @ k=%d (best %.4f) | %s  (活跃 %d, E 率 %.2f Hz)'
              % (rec['step'], rec['Q'], rec['k'], _MOD['best'], sq,
                 rec['n_active'], rec['mean_rate_hz']), flush=True)
    else:
        print('[mod] step=%d  %s' % (rec['step'], sq), flush=True)
    out = _MOD.get('out')
    if out is not None:
        with (Path(out) / 'QA.jsonl').open('a') as f:
            f.write(json.dumps(rec) + '\n')
    return rec


def optimizer_for(model, lr=1e-3, g_lr=1e-4):
    """g 组额外收 tau_di_raw；输入层权重 input_w 归入 encoder/readout 的 lr 组。"""
    opt = _optimizer_for(model, lr, g_lr, extra=('tau_di_raw',))
    input_w = getattr(model, 'input_w', None)
    if input_w is not None and input_w.requires_grad:
        opt.param_groups[0]['params'].append(input_w)
    return opt


def add_input_lr_group(opt, model, input_lr):
    """把 input_w 移到独立参数组，用更小的 lr（脉冲梯度含 40 个微步的累加，约大 40×）。"""
    input_w = getattr(model, 'input_w', None)
    if input_w is None or not input_w.requires_grad or not input_lr:
        return opt
    for grp in opt.param_groups:
        grp['params'] = [p for p in grp['params'] if p is not input_w]
    opt.add_param_group({'params': [input_w], 'lr': float(input_lr)})
    return opt


def record_base_lr(opt):
    """记住每个参数组的初始学习率（学习率缓降的基准）。"""
    for grp in opt.param_groups:
        grp['base_lr'] = float(grp['lr'])


def apply_lr_schedule(opt, step, total, args):
    """余弦缓降：lr(t) = base_lr × [final + (1-final)·(1+cos(π·t/T))/2]。"""
    if getattr(args, 'lr_schedule', 'const') != 'cosine':
        return
    final = float(getattr(args, 'lr_final_frac', 0.1))
    frac = min(1.0, max(0.0, step / max(1, total)))
    scale = final + (1.0 - final) * 0.5 * (1.0 + float(np.cos(np.pi * frac)))
    for grp in opt.param_groups:
        grp['lr'] = grp['base_lr'] * scale
    return scale


class IntSynapses:
    """Zenke et al. 2017 突触智能（延续学习），按官方 TF train.py:train_sequential 语义。

    块边界：vd = 新锚点 − 旧锚点；Ω ← relu(Ω + ω/(vd²+ξ))；锚点 ← 当前参数；ω 清零。
    每步：  ω ← ω − (θ_后 − θ_前)·g_data（路径积分）。
    正则：  c·Σ Ω·(θ − 锚点)²  （第一个块不施加）。
    """

    def __init__(self, params, c=0.0, ksi=0.01):
        self.params = list(params)
        self.c = float(c)
        self.ksi = float(ksi)
        self.omega = [torch.zeros_like(p) for p in self.params]
        self.Omega = [torch.zeros_like(p) for p in self.params]
        self.anchor = None
        self.prev = None
        self.n_blocks = 0

    def start_block(self):
        """进入新任务块：结算上一块的 Ω，重置 ω，设置新锚点。"""
        cur = [p.detach().clone() for p in self.params]
        if self.anchor is not None and self.c > 0:
            vd = [c_ - a_ for c_, a_ in zip(cur, self.anchor)]
            self.Omega = [torch.relu(O + o / (d.pow(2) + self.ksi))
                          for O, o, d in zip(self.Omega, self.omega, vd)]
        self.anchor = cur
        self.omega = [torch.zeros_like(p) for p in self.params]
        self.prev = [p.detach().clone() for p in self.params]
        self.n_blocks += 1
        return self.n_blocks

    def before_step(self):
        self.prev = [p.detach().clone() for p in self.params]

    def after_step(self, grads):
        cur = [p.detach().clone() for p in self.params]
        for i, (c_, p_, g_) in enumerate(zip(cur, self.prev or cur, grads)):
            if g_ is not None:
                self.omega[i].add_(-(c_ - p_) * g_)
        self.prev = cur

    def reg_loss(self):
        if self.c <= 0 or self.anchor is None:
            return None
        loss = None
        for O, p, a in zip(self.Omega, self.params, self.anchor):
            term = (O * (p - a).pow(2)).sum()
            loss = term if loss is None else loss + term
        return self.c * loss

    def state_dict(self):
        return dict(omega=[o.detach().cpu() for o in self.omega],
                    Omega=[O.detach().cpu() for O in self.Omega],
                    anchor=None if self.anchor is None else [a.detach().cpu() for a in self.anchor],
                    c=self.c, ksi=self.ksi, n_blocks=self.n_blocks)

    def load_state_dict(self, st):
        self.c = float(st['c'])
        self.ksi = float(st['ksi'])
        self.n_blocks = int(st.get('n_blocks', 0))
        self.omega = [o.to(p.device).clone() for o, p in zip(st['omega'], self.params)]
        self.Omega = [O.to(p.device).clone() for O, p in zip(st['Omega'], self.params)]
        anc = st.get('anchor')
        self.anchor = None if anc is None else [a.to(p.device).clone() for a, p in zip(anc, self.params)]


def _flush_tbptt_boundary(model):
    """TBPTT 窗口边界：把不随 state 返回、但跨窗口保留的模型内部历史也 detach。

    `_readout_history`（readout_window 池化）、`_tc_buf` / `_tc_prev_r`（timecode 槽）、
    `_triton_tail`（延迟尾部）在窗口之间沿用；上一窗口 backward 已释放图，下一窗口若
    还引用这些张量会报 "backward through the graph a second time"。
    """
    for name in ('_readout_history', '_tc_buf'):
        buf = getattr(model, name, None)
        if buf is not None:
            setattr(model, name, [z.detach() for z in buf])
    for name in ('_tc_prev_r', '_triton_tail'):
        val = getattr(model, name, None)
        if isinstance(val, torch.Tensor):
            setattr(model, name, val.detach())


def backward_trial(model, x, y, mask, noise, strategy, window, rate_reg=0.0, rate_target_hz=25.0,
                   fr_homeo_reg=0.0, fr_homeo_target_hz=25.0, fr_homeo_lambda=0.45,
                   fr_homeo_target_i_hz=None,
                   angle_weight=0.0, l1_h=0.0, l2_h=0.0, l1_weight=0.0, l2_weight=0.0,
                   fix_hinge_weight=0.0, fix_hinge_thresh=0.0, fix_hinge_margin=0.1,
                   peak_width_weight=0.0, min_rate_hz=0.0, min_rate_reg=0.0,
                   min_rate_window_ms=200.0, max_rate_hz=0.0, max_rate_reg=0.0,
                   max_mean_rate_hz=0.0, max_mean_rate_reg=0.0,
                   homeo_ratio=0.0, homeo_reg=0.0, tc_spike_reg=0.0,
                   task_rate_budget_reg=0.0, task_rate_caps=(10., 10., 10., 10.),
                   task_phases=None, task_loss_weight=1.0):
    """逐窗反传（释放窗口图、只传 detached 状态），每个 trial 更新一次参数。"""
    if task_rate_budget_reg > 0 and (window or task_phases is None):
        raise ValueError('phase activity budgets require full BPTT (window=0) and trial epochs')
    model.last_phase_rate_hz = {}
    model.last_task_budget_loss = 0.0
    state, predictions, total = None, [], 0.0
    mask = mask.reshape_as(y)
    size = window or len(x)
    rate_acc, rate_steps = 0.0, 0
    _homeo = {'se': 0.0, 'si': 0.0, 'n': 0}
    if homeo_reg > 0:
        _orig_step = model.step

        def _step_hook(state, external, gs=None):
            out = _orig_step(state, external, gs)
            _homeo['se'] += float(out[5].detach()[:, :model.cfg.n_e].sum())
            _homeo['si'] += float(out[5].detach()[:, model.cfg.n_e:].sum())
            _homeo['n'] += 1
            return out
        model.step = _step_hook
    for start in range(0, len(x), size):
        stop = min(start + size, len(x))
        trace = [] if (rate_reg > 0 or l1_h > 0 or l2_h > 0 or min_rate_reg > 0
                       or max_rate_reg > 0 or max_mean_rate_reg > 0
                       or task_rate_budget_reg > 0 or fr_homeo_reg > 0) else None
        i_trace = ([] if (fr_homeo_reg > 0 and fr_homeo_target_i_hz is not None) else None)
        pred, state = model(x[start:stop], state=state, generator=noise,
                            strategy=strategy, return_state=True, rate_trace=trace,
                            i_rate_trace=i_trace)
        frac = (stop - start) / len(x)
        loss = masked_loss(pred, y[start:stop], mask[start:stop]) * frac * float(task_loss_weight)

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

        if max_rate_reg > 0 and trace:                              # 逐单元 E 率上限（防失控）
            h_mx = torch.stack(trace)
            if h_mx.dim() >= 2:
                r_u = h_mx.mean(dim=tuple(range(h_mx.dim() - 1)))
                cap = float(max_rate_hz) / 25.0
                over = torch.clamp(r_u - cap, min=0.0)
                loss = loss + max_rate_reg * over.pow(2).mean() * frac
                if start == 0:
                    model.last_over_rate_frac = float((over > 0).float().mean().detach())
        if min_rate_reg > 0 and trace:                              # 窗口内每单元必须活跃（至少发放一次）
            h_mr = torch.stack(trace)                               # (T, B, n_e)
            if h_mr.dim() >= 2:
                r_unit = h_mr.mean(dim=tuple(range(h_mr.dim() - 1)))  # (n_e,)
                thr = float(min_rate_hz) / 25.0
                # 按窗口切分，每个窗口内单独要求
                nwin = max(1, int(round(float(min_rate_window_ms) / 20.0)))
                T_mr = h_mr.shape[0]
                if nwin < T_mr:
                    pen = 0.0
                    nseg = 0
                    for w0 in range(0, T_mr - nwin + 1, nwin):
                        seg = h_mr[w0:w0 + nwin]
                        r_w = seg.mean(dim=tuple(range(seg.dim() - 1)))
                        pen = pen + torch.clamp(thr - r_w, min=0.0).pow(2).mean()
                        nseg += 1
                    pen = pen / max(nseg, 1)
                else:
                    pen = torch.clamp(thr - r_unit, min=0.0).pow(2).mean()
                loss = loss + min_rate_reg * pen * frac
        if task_rate_budget_reg > 0 and trace:
            rates = torch.stack(trace).mean(-1)
            penalties = []
            for phase, cap in enumerate(task_rate_caps):
                selected = task_phases[start:stop] == phase
                if selected.any():
                    mean = rates[selected].mean()
                    penalties.append(torch.relu(mean - cap / 25.0).square())
                    model.last_phase_rate_hz[PERIOD_KEYS[phase]] = float(mean.detach()) * 25.0
            if penalties:
                budget = task_rate_budget_reg * torch.stack(penalties).mean()
                loss = loss + budget
                model.last_task_budget_loss = float(budget.detach())
        if trace:                                                   # r = 1 <=> 25 Hz
            mean_r = torch.stack(trace).mean()
            loss = loss + rate_reg * (mean_r - rate_target_hz / 25.0) ** 2
            if fr_homeo_reg > 0:                                 # 逐神经元 homeostatic 率正则（EMA + clamp）
                zbar = None
                for _r in trace:
                    _ri = _r.mean(0)
                    zbar = _ri if zbar is None else fr_homeo_lambda * zbar + (1.0 - fr_homeo_lambda) * _ri
                    _dev = torch.clamp(zbar - fr_homeo_target_hz / 25.0, -2.0, 2.0)
                    loss = loss + 0.5 * fr_homeo_reg * _dev.pow(2).mean() * frac / max(len(trace), 1)
            if fr_homeo_reg > 0 and i_trace:                     # I 群逐神经元 homeostatic 率正则
                zbar_i = None
                for _r in i_trace:
                    _rii = _r.mean(0)
                    zbar_i = _rii if zbar_i is None else fr_homeo_lambda * zbar_i + (1.0 - fr_homeo_lambda) * _rii
                    _devi = torch.clamp(zbar_i - fr_homeo_target_i_hz / 25.0, -2.0, 2.0)
                    loss = loss + 0.5 * fr_homeo_reg * _devi.pow(2).mean() * frac / max(len(i_trace), 1)
            if max_mean_rate_reg > 0:                               # 群体平均率上限（单边 hinge）
                _over = torch.clamp(mean_r - max_mean_rate_hz / 25.0, min=0.0)
                loss = loss + max_mean_rate_reg * _over.pow(2)
                if start == 0:
                    model.last_mean_over_hz = float(_over.detach()) * 25.0
            rate_acc += float(mean_r.detach()) * (stop - start)
            rate_steps += (stop - start)

        if homeo_reg > 0 and _homeo['se'] > 0:
            ratio = _homeo['si'] / max(_homeo['se'], 1e-6)
            loss = loss + homeo_reg * max(0.0, ratio - homeo_ratio) ** 2
        if tc_spike_reg > 0:
            _pen = getattr(model, 'last_tc_pen', None)
            if _pen is not None:                       # 雪崩约束：每单元每周期 ≤1 脉冲
                loss = loss + tc_spike_reg * _pen * frac
        loss.backward()
        total += float(loss.detach())
        predictions.append(pred.detach())
        state = tuple(s.detach() for s in state)
        _flush_tbptt_boundary(model)      # 窗口边界：读出/延迟历史一并截断（window=0 时无影响）
    if homeo_reg > 0:
        model.step = _orig_step
        model.last_homeo_ratio = (_homeo['si'] / max(_homeo['se'], 1e-6)) if _homeo['se'] > 0 else None
    model.last_mean_rate_hz = (25.0 * rate_acc / rate_steps) if rate_steps else None
    return torch.cat(predictions), total


# ---------------------------------------------------------------- 建模型 / 载 ckpt
def build_task_config(args, hp):
    return EIConfig(seed=args.seed, dt=args.dt, n_e=args.n_e, n_i=args.n_i,
                    checkpoint_steps=args.block, surrogate_gain=args.surrogate_gain,
                    tau_rate=args.tau_rate, readout_window=args.readout_window,
                    tau_de=args.tau_de, tau_di=args.tau_di, tau_r=args.tau_r,
                    g_ee=args.g_ee, g_ie=args.g_ie, g_ei=args.g_ei, g_ii=args.g_ii,
                    readout=getattr(args, 'readout', 'rate_state'),
                    tc_window_ms=getattr(args, 'tc_window_ms', 300.0),
                    tc_slots=getattr(args, 'tc_slots', 15),
                    tc_aux_steps=getattr(args, 'tc_aux_steps', 6000),
                    tc_aux_lambda0=getattr(args, 'tc_aux_lambda0', 0.5),
                    tc_tau_slots=getattr(args, 'tc_tau_slots', 0.0),
                    g_normalized=getattr(args, 'g_normalized', False),
                    g_ref_ee=getattr(args, 'g_ref_ee', 0.006),
                    g_ref_ie=getattr(args, 'g_ref_ie', 0.012),
                    g_ref_ei=getattr(args, 'g_ref_ei', 0.099),
                    g_ref_ii=getattr(args, 'g_ref_ii', 0.1783),
                    input_layer=getattr(args, 'input_layer', False),
                    input_all=getattr(args, 'input_all', False),
                    input_w_mult=float(getattr(args, 'input_w_mult', 2.0)),
                    input_w_nonneg=bool(getattr(args, 'input_w_nonneg', False)),
                    input_bias=bool(getattr(args, 'input_bias', False)),
                    readout_nonneg=bool(getattr(args, 'readout_nonneg', False)),
                    readout_inh_pool=bool(getattr(args, 'readout_inh_pool', False)),
                    input_bias0=float(getattr(args, 'input_bias0', 0.02)),
                    input_F_hz=getattr(args, 'input_F_hz', 1000.0),
                    input_rect=getattr(args, 'input_rect', 'softplus'),
                    input_tau_v_ms=getattr(args, 'input_tau_v_ms', 20.0),
                    input_vth=getattr(args, 'input_vth', 1.0),
                    n_input=hp['n_input'], n_output=hp['n_output'])


def load_optimizer_state(opt, saved):
    """恢复优化器状态；若优化器类型/结构不兼容则安全跳过（不静默当作正常续训）。"""
    try:
        """兼容：MultiOpt({opts:[...]}) / 普通优化器({param_groups,state}) / 纯权重。"""
        if 'optimizer' not in saved:
            print('[optimizer] ckpt 无优化器状态：动量从零开始', flush=True)
            return
        sd = saved['optimizer']
        if isinstance(sd, dict) and 'opts' in sd:                    # MultiOpt
            if isinstance(opt, MultiOpt) and len(sd['opts']) == len(opt.opts):
                for _o, _s in zip(opt.opts, sd['opts']):
                    _o.load_state_dict(_s)
                print('[optimizer] 已恢复 MultiOpt 全部 %d 组状态' % len(opt.opts), flush=True)
            else:
                print('[optimizer] MultiOpt 组数不匹配（%s vs %s），跳过'
                      % (len(sd['opts']), len(getattr(opt, 'opts', []))), flush=True)
            return
        same_shape = all(len(a['params']) == len(b['params'])
                         for a, b in zip(opt.param_groups, sd['param_groups']))
        if same_shape:
            opt.load_state_dict(sd)
            print('[optimizer] 已恢复普通优化器状态', flush=True)
            return
        fresh = opt.state_dict()
        for new_grp, old_grp in zip(fresh['param_groups'], sd['param_groups']):
            for new_id, old_id in zip(new_grp['params'], old_grp['params']):
                state = sd['state'].get(old_id)
                if state is not None:
                    fresh['state'][new_id] = state
        opt.load_state_dict(fresh)
        print('[optimizer] 分组长度不同：按位置搬运旧动量，新参数从零动量起', flush=True)

    except Exception as exc:
        print('[optimizer] 跳过状态恢复（%s）' % type(exc).__name__, flush=True)

def setup(args):
    """建模型 + 优化器，载入 ckpt 并恢复 RNG。返回 (hp, model, opt, rngs, first_step)。"""
    if getattr(args, 'two_phase', False):
        if int(getattr(args, 'aux_every', 0)) < 1:
            raise ValueError('--aux_every 必须 >= 1')
        if int(getattr(args, 'steps', 0)) < 1:
            raise ValueError('--two_phase 需要正步数')
        print('[two_phase] 耦合层每步更新；输入/读出层每 %d 步更新一次'
              % int(args.aux_every), flush=True)
        if getattr(args, 'optimizer', 'adam') == 'muon':
            print('[two_phase] 警告：Muon 路径所有二维参数共用一个学习率组，'
                  '耦合层与输入/读出层的 lr 无法分开（Adam 路径是分开的）', flush=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    hp = task_hp(args.seed)
    hp['memory_delay_ms'] = getattr(args, 'memory_delay_ms', ())
    cfg = build_task_config(args, hp)
    if getattr(args, 'poisson_hz', None) is not None:
        print('[override] poisson_hz: %g -> %g' % (cfg.poisson_hz, args.poisson_hz), flush=True)
        cfg.poisson_hz = float(args.poisson_hz)
    saved = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
    tau_only = getattr(args, 'tau_only', False)
    continuing_tau = bool(saved and saved['config'].get('tau_only'))
    tau_joint = getattr(args, 'tau_joint', False)
    if tau_joint and tau_only:
        raise ValueError('--tau_joint and --tau_only are mutually exclusive')
    tau_full = (continuing_tau or tau_joint) and not tau_only
    if tau_only or tau_joint:
        if not saved or not np.isfinite(args.tau_lr) or args.tau_lr <= 0:
            raise ValueError('tau training requires --resume and positive --tau_lr')
        if (args.optimizer != 'adam' or args.strategy not in ('triton','eager','checkpoint')
                or args.window or args.eprop or args.two_phase or args.learn_tau_di
                or args.init_mode != 'none' or args.lya_mode != 'off' or args.train_edges != 'all'
                or any(getattr(args, k, False) for k in (
                    'input_layer','no_ei','no_autapse','freeze_except_readout','freeze_backbone',
                    'freeze_io','readout_nonneg','steady_controller','block_grad_balance',
                    'struct_q_weight','struct_mod_reg','intsyn_c'))
                or any(getattr(args, k, None) is not None for k in (
                    'tau_de_override','tau_di_override','tau_r_override','input_lr','poisson_hz'))
                or any(getattr(args, k, 1.) != 1. for k in (
                    'encoder_scale','external_scale','recurrent_scale'))):
            raise ValueError('tau training requires full BPTT, Adam and unchanged checkpoint weights/config')
        cfg = EIConfig(**dict(saved['config'], tau_only=True))
        args.dt = cfg.dt
    elif saved:
        saved_cfg = dict(saved['config'])
        if tau_full:
            cfg = EIConfig(**saved_cfg)
            args.dt = cfg.dt
            print('[tau_full] 从 tau-only checkpoint 解冻全部参数继续训练（保留逐突触 tau）', flush=True)
        else:
            saved_cfg['readout_window'] = args.readout_window
            saved_cfg['input_layer'] = bool(getattr(args, 'input_layer', False))
            saved_cfg['input_all'] = bool(getattr(args, 'input_all', False))
            saved_cfg['input_w_mult'] = float(getattr(args, 'input_w_mult', 2.0))
            saved_cfg['input_w_nonneg'] = bool(getattr(args, 'input_w_nonneg', False))
            saved_cfg['input_bias'] = bool(getattr(args, 'input_bias', False))
            saved_cfg['readout_nonneg'] = bool(getattr(args, 'readout_nonneg', False))
            saved_cfg['readout_inh_pool'] = bool(getattr(args, 'readout_inh_pool', False))
            saved_cfg['input_bias0'] = float(getattr(args, 'input_bias0', 0.02))
            saved_cfg['input_F_hz'] = float(getattr(args, 'input_F_hz', 1000.0))
            saved_cfg['input_rect'] = str(getattr(args, 'input_rect', 'softplus'))
            for key, val in (('tau_de', getattr(args, 'tau_de_override', None)),
                             ('tau_di', getattr(args, 'tau_di_override', None)),
                             ('tau_r', getattr(args, 'tau_r_override', None))):
                if val is not None:
                    print('[override] %s: %.6g -> %.6g（显式覆盖 ckpt config）'
                          % (key, float(saved_cfg.get(key, float('nan'))), float(val)), flush=True)
                    saved_cfg[key] = float(val)
            cfg = EIConfig(**saved_cfg)
    if args.cluster_json:
        _cj = json.loads(Path(args.cluster_json).read_text(encoding='utf-8'))
        _n = int(_cj['n_units'])
        _lab = -np.arange(1, _n + 1, dtype=np.int64)
        _lab[np.asarray(_cj['unit_ids'], dtype=int)] = np.asarray(_cj['labels'], dtype=int)
        assert _n == cfg.n_e, 'cluster n_units %d != n_e %d' % (_n, cfg.n_e)
        global STRUCT_MOD_LABELS, STRUCT_MOD_CROSS
        STRUCT_MOD_LABELS = torch.as_tensor(_lab, device=args.device)
        _same = (STRUCT_MOD_LABELS[:, None] == STRUCT_MOD_LABELS[None, :])
        STRUCT_MOD_CROSS = (~_same).to(args.device)
        print('[struct_mod] %d clusters | reg %.3f | train_edges %s' % (
            len(set(_lab.tolist())), getattr(args, 'struct_mod_reg', 0.0),
            getattr(args, 'train_edges', 'all')), flush=True)
    else:
        STRUCT_MOD_LABELS = None
        STRUCT_MOD_CROSS = None
    if float(getattr(args, 'encoder_scale', 1.0)) != 1.0:
        cfg.input_hz = float(cfg.input_hz) * float(args.encoder_scale)
        print('[encoder_scale] input_hz x %.3f -> %.0f' % (float(args.encoder_scale), cfg.input_hz), flush=True)
    model = EINetwork(cfg).to(args.device)
    model.triton_eprop = int(getattr(args, 'eprop', 0))
    if model.triton_eprop:
        print('[eprop] triton 反向改用 eprop 模式 %d (%s)' % (model.triton_eprop,
              {1: 'symmetric e-prop', 2: 'e-prop + I feedback'}.get(model.triton_eprop, '?')), flush=True)
    model._no_autapse = bool(getattr(args, 'no_autapse', False))
    if getattr(model, 'input_w', None) is not None:
        if getattr(args, 'input_w_fixed', False):
            # 冻结输入层权重：脉冲经固定随机投影（行和归一化）进网络，尺度恒定。
            model.input_w.requires_grad_(False)
            print('[input_layer] input_w 已冻结（随机行和归一化投影，不训练）', flush=True)
        else:
            print('[input_layer] input_w 可训练 (205x85)', flush=True)
    if getattr(args, 'freeze_backbone', False):
        # 只训输入通路（encoder，输入 LIF 前的率映射）与读出层；E/I 耦合 raw_g_* 冻结。
        n_train = 0
        for name_, prm in model.named_parameters():
            keep = (not name_.startswith('raw_g'))
            prm.requires_grad_(keep)
            if keep:
                n_train += int(prm.numel())
        print('[freeze_backbone] 只训练 encoder+读出 (%d 个参数)' % n_train, flush=True)
    if args.learn_tau_di:
        model.enable_learnable_tau_di()
        print('[learn_tau_di] tau_di 可学习, 初值 %.1f' % model.cfg.tau_di, flush=True)
    if getattr(args, 'no_ei', False):
        # 无 E/I 分群：n_i 仅作占位，I 相关耦合/背景全部切断，只训练 E->E 循环
        with torch.no_grad():
            for tag_ in ('ie', 'ei', 'ii'):
                getattr(model, 'raw_g_' + tag_).fill_(-30.0)
            if getattr(model, 'external_g', None) is not None:
                model.external_g[model.cfg.n_e:].zero_()
            if getattr(model, 'selection', None) is not None:
                model.selection[:, model.cfg.n_e:].zero_()
        for n_, prm in model.named_parameters():
            prm.requires_grad_(n_ == 'raw_g_ee')
        print('[no_ei] 单群 %d neurons，仅 raw_g_ee 可训练；I 耦合/背景已切断' % model.cfg.n_e, flush=True)
    if float(getattr(args, 'external_scale', 1.0)) != 1.0:
        with torch.no_grad():
            model.external_g.mul_(float(args.external_scale))
        print('[external_scale] external_g x %.3f -> %.4f' % (
            float(args.external_scale), float(model.external_g.mean())), flush=True)
    if float(getattr(args, 'recurrent_scale', 1.0)) != 1.0:
        with torch.no_grad():
            g = torch.nn.functional.softplus(model.raw_g_ee) * cfg.g_ref_ee * float(args.recurrent_scale)
            model.raw_g_ee.copy_(torch.log(torch.expm1(g / cfg.g_ref_ee)))
        print('[recurrent_scale] raw_g_ee x %.3f -> mean g %.5f' % (
            float(args.recurrent_scale), float((torch.nn.functional.softplus(model.raw_g_ee) * cfg.g_ref_ee).mean())), flush=True)
    if getattr(args, 'freeze_io', False):
        for n_, prm in model.named_parameters():
            prm.requires_grad_(n_.startswith('raw_g'))
        print('[freeze_io] 冻结 encoder/readout（%s），其余耦合全部可训练'
              % [n for n, _ in model.named_parameters() if not n.startswith('raw_g')], flush=True)
    if getattr(args, 'train_edges', 'all') == 'cross' and STRUCT_MOD_CROSS is not None:
        open_i = bool(getattr(args, 'open_i_blocks', False))
        keep = {'raw_g_ee'} | ({'raw_g_ie', 'raw_g_ei', 'raw_g_ii'} if open_i else set())
        for n_, prm in model.named_parameters():
            prm.requires_grad_(n_ in keep)
        print('[train_edges=cross%s] 可训练: %s；raw_g_ee 仅跨簇边生效（%d 个），其余冻结'
              % ('+I' if open_i else '', sorted(keep), int(STRUCT_MOD_CROSS.sum())), flush=True)
    if tau_only:
        model.requires_grad_(False)
        model.log_tau_ratio.requires_grad_(True)
        opt = torch.optim.Adam([model.log_tau_ratio], lr=args.tau_lr)
    elif tau_full:
        opt = optimizer_for(model, args.lr, args.g_lr)
        opt.add_param_group({'params': [model.log_tau_ratio], 'lr': args.tau_lr})
        print('[tau_full] 可训练: encoder/readout + raw_g + log_tau_ratio', flush=True)
    elif args.optimizer == 'muon':
        opt = build_muon(model, lr=args.muon_lr)
    else:
        opt = optimizer_for(model, args.lr, args.g_lr)
    opt = add_input_lr_group(opt, model, getattr(args, 'input_lr', None))
    noise = torch.Generator(device=args.device).manual_seed(args.seed + 100)
    scale_rng = np.random.RandomState(args.seed + 7777)
    first_step = 0
    if saved:
        missing, unexpected = model.load_state_dict(saved['model'], strict=False)
        allowed = {'tau_di_raw', 'input_w', 'tonic'}
        if tau_only or tau_joint:
            allowed = set() if continuing_tau else {'tonic', 'log_tau_ratio'}
            if not continuing_tau and 'log_tau_ratio' not in missing:
                raise ValueError('Unexpected trainable tau in fixed-tau checkpoint')
        if unexpected or not set(missing) <= allowed:
            raise ValueError(
                'checkpoint mismatch: missing=%r unexpected=%r' % (missing, unexpected))
        if 'input_w' in missing and getattr(model, 'input_w', None) is not None:
            # 老 ckpt 没有 input_w：从已载入的 encoder 的 E 行初始化（而非构造时的随机权重）
            with torch.no_grad():
                model.input_w.copy_(model.encoder.weight[:model.cfg.n_e])
    if saved and (not tau_only or continuing_tau):
        if tau_full:
            _sg = saved['optimizer'].get('param_groups', [])
            _same = (continuing_tau and len(_sg) == len(opt.param_groups) and all(
                len(a['params']) == len(b['params'])
                for a, b in zip(_sg, opt.param_groups)))
            if _same:
                opt.load_state_dict(saved['optimizer'])
                print('[tau_full] 优化器状态已复用（3 组匹配）', flush=True)
            else:
                print('[tau_full] 重置 Adam，联合训练权重和时间常数', flush=True)
        elif tau_only:
            opt.load_state_dict(saved['optimizer'])
        else:
            load_optimizer_state(opt, saved)
        # 按优化器类型设置各组实际学习率（Muon 路径：group0=Muon, group1=Adam(一维参数)）
        if tau_full:
            opt.param_groups[0]['lr'] = args.lr
            opt.param_groups[1]['lr'] = args.g_lr
            opt.param_groups[2]['lr'] = args.tau_lr
        elif tau_only:
            opt.param_groups[0]['lr'] = args.tau_lr
        elif args.optimizer == 'muon':
            opt.param_groups[0]['lr'] = args.muon_lr
            if len(opt.param_groups) > 1:
                opt.param_groups[1]['lr'] = args.g_lr
        else:
            opt.param_groups[0]['lr'] = args.lr
            opt.param_groups[1]['lr'] = args.g_lr
        print('[lr] 续训实际学习率: %s' % [float(g['lr']) for g in opt.param_groups], flush=True)
        if saved.get('task_rng') is not None:
            hp['rng'].set_state(saved['task_rng'])
        if saved.get('scale_rng') is not None:
            scale_rng.set_state(saved['scale_rng'])
        if saved.get('noise_rng') is not None:
            noise.set_state(saved['noise_rng'])
        if saved.get('torch_rng') is not None:
            torch.set_rng_state(saved['torch_rng'])
        first_step = saved['step']
    if getattr(args, 'readout_nonneg', False):
        _w_old = saved['model'].get('readout.weight') if saved else None
        if _w_old is not None:
            # ckpt 读出是有符号的：取 |W| 行归一化后再用逆 softplus 存成非负参数
            _w = _w_old.abs()
            _w = _w / _w.sum(1, keepdim=True).clamp_min(1e-6)
            model.readout.weight.data.copy_(torch.log(torch.expm1(_w.clamp_min(1e-6))))
            print('[readout_nonneg] 已从 ckpt 的有符号读出迁移：|W| 行归一化', flush=True)
        calibrate_readout_bias(model, args, hp)
    if getattr(args, 'freeze_except_readout', False):
        n_freeze = 0
        for name_, prm in model.named_parameters():
            keep = name_.startswith('readout')
            prm.requires_grad_(keep)
            if not keep: n_freeze += 1
        print('[freeze] 只训练读出层（冻结 %d 个参数张量）' % n_freeze, flush=True)
    record_base_lr(opt)
    _MOD['saved'] = saved                     # 续训时供突触智能等恢复状态
    return hp, model, opt, (noise, scale_rng), first_step


@torch.no_grad()
def calibrate_readout_bias(model, args, hp, n_rules=4):
    """非负读出：用初始网络在真实 trial 上的平均率态把读出偏置校准到"预激活≈0"。

    否则 W>=0 且 r>=0 时初始预激活 ~16，sigmoid 全部饱和到 1，梯度被压死。
    b_k = -sum_i W_ki * E[r_i]
    """
    import torch.nn.functional as F
    from toolkit.training import generate_trials, tensors
    rules = rules_dict['all'] if args.rule == 'all' else [r.strip() for r in args.rule.split(',') if r.strip()]
    pick = rules[:: max(1, len(rules) // n_rules)][:n_rules]
    acc, n = None, 0
    for rule in pick:
        tr = generate_trials(rule, hp, 'random', batch_size=max(2, args.batch))
        x, _, _ = tensors(tr, args.device)
        trace = []
        model(x, strategy=('triton' if args.device.startswith('cuda') else 'eager'), rate_trace=trace)
        r_bar = torch.stack(trace).mean(0).mean(0)                 # (n_e,)
        acc = r_bar if acc is None else acc + r_bar
        n += 1
    r_bar = acc / max(n, 1)
    w = F.softplus(model.readout.weight)
    if getattr(model.cfg, 'readout_inh_pool', False) and hasattr(model, 'readout_i'):
        w = w - F.softplus(model.readout_i)
    # 行归一化：把初始行和从 ~16 降到 1，避免 r≈3 时 sigmoid 全饱和
    w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
    if getattr(model.cfg, 'readout_inh_pool', False) and hasattr(model, 'readout_i'):
        raise RuntimeError('readout_inh_pool 暂不支持与行归一化同时使用')
    model.readout.weight.data.copy_(torch.log(torch.expm1(w.clamp_min(1e-6))))
    b = -(w @ r_bar)
    model.readout.bias.data.copy_(b)
    pre = (w @ r_bar + b)
    print('[readout_nonneg] 偏置校准: E[r] 均值 %.3f | 预激活 均值 %+.3f 范围 [%+.3f, %+.3f]'
          % (float(r_bar.mean()), float(pre.mean()), float(pre.min()), float(pre.max())), flush=True)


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

PERIOD_KEYS = ('fix', 'stim', 'delay', 'go')
# 时期独热顺序：fix, stim1, stim2, delay1, delay2, go
PHASE_ORDER = ['fix', 'stim1', 'stim2', 'delay1', 'delay2', 'go']
ANTI_DIM_OFFSET = 6
ANTI_TASKS = ('fdanti', 'reactanti', 'delayanti', 'dmsnogo', 'dmcnogo')


def phase_index(name):
    n = str(name)
    base = 'fix' if n.startswith('fix') else ('stim' if n.startswith('stim') else
            ('delay' if n.startswith('delay') else ('go' if n.startswith('go') else None)))
    if base is None:
        return None
    if base == 'fix':
        return 0
    if base == 'go':
        return 5
    num = 2 if n.endswith('2') else 1
    if base == 'stim':
        return 1 if num == 1 else 2
    return 3 if num == 1 else 4

TASK_DT_MS = 20.0


def period_of(name):
    for k in PERIOD_KEYS:
        if k in str(name):
            return k
    return None


def apply_input_mods(x, trial, args, hp, rule=None):
    """频率时钟 + 去 rule。x: (T_task_steps, batch, n_input)。"""
    import math as _m
    import numpy as _np
    if args.zero_rule:
        r0 = int(hp.get('rule_start', 65))
        nr = int(hp.get('n_rule', 20))
        x = x.clone()
        x[:, :, r0:r0 + nr] = 0.0
    if getattr(args, 'anti_bit', False):
        if str(rule) in ANTI_TASKS:
            x = x.clone()
            x[:, :, int(args.anti_dim)] = float(args.anti_amp)
    if getattr(args, 'period_onehot', False):
        import numpy as _np4
        T4 = x.shape[0]
        oh = _np4.zeros((T4, 7))
        for name, (a0_, b0_) in (getattr(trial, 'epochs', {}) or {}).items():
            k4 = phase_index(name)
            if k4 is None:
                continue
            i0_ = 0 if a0_ is None else int(_np4.asarray(a0_).ravel()[0])
            i1_ = T4 if b0_ is None else int(_np4.asarray(b0_).ravel()[0])
            oh[max(i0_, 0):min(i1_, T4), k4] = 1.0
        if str(rule) in ANTI_TASKS:
            oh[:, ANTI_DIM_OFFSET] = 1.0
        # 平滑过渡：对独热序列做滑动平均，消除阶跃（否则时期切换会把网络踢出稳定态）
        n_ramp = max(1, int(round(float(getattr(args, 'period_ramp_ms', 60.0)) / float(hp.get('dt', 20.0)))))
        if n_ramp > 1 and T4 > n_ramp:
            k = _np4.ones(n_ramp) / n_ramp
            oh = _np4.stack([_np4.convolve(oh[:, j], k, mode='same') for j in range(oh.shape[1])], axis=1)
        d0 = int(args.period_dim_start)
        amp = float(args.period_amp)
        x = x.clone()
        x[:, :, d0:d0 + 7] = torch.tensor(oh * amp, dtype=x.dtype, device=x.device).unsqueeze(1)
    if getattr(args, 'add_clock', False):
        import numpy as _np3
        fz = [float(v) for v in str(args.period_clock).split(',') if str(v).strip()] if args.period_clock else [5., 10., 20., 25.]
        fmap3 = {k: fz[i] for i, k in enumerate(PERIOD_KEYS) if i < len(fz)}
        T3, dt3 = x.shape[0], float(hp.get('dt', 20.0))
        fstep3 = _np3.full(T3, fz[0] if fz else 10.0)
        for name, (a0_, b0_) in (getattr(trial, 'epochs', {}) or {}).items():
            key3 = period_of(name)
            if key3 is None or key3 not in fmap3:
                continue
            i0_ = 0 if a0_ is None else int(_np3.asarray(a0_).ravel()[0])
            i1_ = T3 if b0_ is None else int(_np3.asarray(b0_).ravel()[0])
            fstep3[max(i0_, 0):min(i1_, T3)] = fmap3[key3]
        t3 = _np3.arange(T3) * dt3
        phase3 = 2 * _np3.pi * _np3.cumsum(fstep3 * dt3) / 1000.0
        sig3 = float(args.add_clock_amp) * _np3.sin(phase3)
        x = x.clone()
        x[:, :, int(args.add_clock_dim)] += torch.tensor(sig3, dtype=x.dtype, device=x.device).view(T3, 1)
    tones = [float(v) for v in str(getattr(args, 'cue_tone', '') or '').split(',') if str(v).strip()]
    if tones:
        import numpy as _np2
        rl = [r.strip() for r in str(args.rule).split(',') if r.strip()]
        idx = rl.index(trial.rule) if getattr(trial, 'rule', None) in rl else 0
        hz = tones[min(idx, len(tones) - 1)]
        T2, dt2 = x.shape[0], float(hp.get('dt', 20.0))
        tt = _np2.arange(T2) * dt2
        sig = float(args.cue_depth) * _np2.sin(2 * _np2.pi * hz * tt / 1000.0)
        x = x.clone()
        x[:, :, int(args.cue_dim)] += torch.tensor(sig, dtype=x.dtype, device=x.device).view(T2, 1)
    freqs = [float(v) for v in str(args.period_clock).split(',') if str(v).strip()] if args.period_clock else []
    if not freqs:
        return x
    fmap = {k: freqs[i] for i, k in enumerate(PERIOD_KEYS) if i < len(freqs)}
    T = x.shape[0]
    f_t = _np.zeros(T)
    for name, (a0, b0) in (getattr(trial, 'epochs', {}) or {}).items():
        key = period_of(name)
        if key is None or key not in fmap:
            continue
        i0 = 0 if a0 is None else int(_np.asarray(a0).ravel()[0])
        i1 = T if b0 is None else int(_np.asarray(b0).ravel()[0])
        f_t[max(i0, 0):min(max(i1, 0), T)] = fmap[key]
    phase = _np.cumsum(2 * _m.pi * f_t * TASK_DT_MS / 1000.0)
    mod = 1.0 + args.clock_depth * _np.sin(phase)
    x = x * torch.tensor(mod, dtype=x.dtype, device=x.device).view(T, 1, 1)
    return x



# ---- 背景噪声频率时钟（按时段调制 Poisson 背景强度）----
_BG_CLOCK = {'freqs': None, 'depth': 0.0, 'tick': 0, 'n_e': 0, 'n_i': 0, 'installed': False, 'rule_hz': 0.0}


def setup_bg_clock(model, args, hp, trial, rule=None):
    """记录时段频率表并给 model.background 打补丁。"""
    if not args.bg_clock:
        return
    import numpy as _np
    freqs = [float(v) for v in str(args.period_clock).split(',') if str(v).strip()] if args.period_clock else []
    if not freqs:
        freqs = [10.0] * 4
    fmap = {k: freqs[i] for i, k in enumerate(PERIOD_KEYS) if i < len(freqs)}
    T = getattr(setup_bg_clock, 'T', None)
    eps = getattr(trial, 'epochs', {}) or {}
    f_t = _np.zeros(1)
    tones = [float(v) for v in str(getattr(args, 'rule_tone', '') or '').split(',') if str(v).strip()]
    rule_list = [r.strip() for r in str(args.rule).split(',') if r.strip()]
    if tones and rule_list:
        idx = rule_list.index(rule) if rule in rule_list else 0
        _BG_CLOCK['rule_hz'] = tones[min(idx, len(tones) - 1)]
    elif tones:
        _BG_CLOCK['rule_hz'] = tones[0]
    else:
        _BG_CLOCK['rule_hz'] = 0.0
    _BG_CLOCK['freqs'] = (fmap, eps)
    _BG_CLOCK['depth'] = args.clock_depth
    _BG_CLOCK['tick'] = 0
    if not _BG_CLOCK['installed']:
        _orig = model.background

        def _patched_background(count, batch, generator):
            bg = _orig(count, batch, generator)
            fmap, eps = _BG_CLOCK['freqs']
            if not fmap:
                return bg
            import numpy as _np
            rs = max(1, int(round(float(hp.get('dt', 20.0)) / args.dt)))
            start = _BG_CLOCK['tick']
            _BG_CLOCK['tick'] = start + int(count)
            idx = (start + _np.arange(int(count))) // rs          # 转成 task-step
            fstep = _np.full(int(count), 10.0)
            for name, (a0, b0) in eps.items():
                key = period_of(name)
                if key is None or key not in fmap:
                    continue
                i0 = 0 if a0 is None else int(_np.asarray(a0).ravel()[0])
                i1 = 10 ** 9 if b0 is None else int(_np.asarray(b0).ravel()[0])
                m = (idx >= i0) & (idx < i1)
                fstep[m] = fmap[key]
            phase = _np.cumsum(2 * _np.pi * fstep * float(hp.get('dt', 20.0)) / 1000.0)
            rh = _BG_CLOCK.get('rule_hz', 0.0)
            if rh > 0:
                t_ms = (start + _np.arange(int(count))) * args.dt
                phase = 2 * _np.pi * rh * t_ms / 1000.0
            scale = 1.0 + _BG_CLOCK['depth'] * _np.sin(phase)
            scale = _np.clip(scale, 0.1, 2.0)
            sc = torch.tensor(scale, dtype=bg.dtype, device=bg.device)
            while sc.dim() < bg.dim():
                sc = sc.unsqueeze(-1)
            return bg * sc

        model.background = _patched_background
        _BG_CLOCK['installed'] = True


def make_batch(rule, hp, args, hard_set, scale_rng, model=None):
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
    if args.bg_clock or str(getattr(args, 'rule_tone', '') or '').strip():
        _BG_CLOCK['tick'] = 0
        setup_bg_clock(model, args, hp, tr, rule)
    else:
        x = apply_input_mods(x, tr, args, hp, rule)
    return tr, x, y, mask


class RollingPool:
    """Round-robin background trajectories. Task states never flow back into this pool."""
    keys = ('steady_pool', 'steady_update_every', 'steady_update_batch', 'steady_update_ms',
            'eval_steady_pool', 'eval_steady_warmup_ms', 'steady_chunk', 'seed', 'steady_warmup_ms')

    def __init__(self, model, args, saved):
        c = model.cfg
        if (args.bg_clock or model._max_delay or c.input_layer or c.rate_recurrent
                or c.readout != 'rate_state' or c.rate_count):
            raise ValueError('Rolling pool requires unmodulated background, DC input, zero delays and rate_state')
        if (min(args.steady_pool, args.steady_chunk, args.steady_update_every,
                args.steady_update_batch, args.eval_steady_pool) < 1
                or args.steady_update_batch > args.steady_pool):
            raise ValueError('Invalid rolling pool sizes or interval')
        durations = [(args.steady_update_ms, c.dt), (args.eval_steady_warmup_ms, c.task_dt)]
        if args.steady_warmup_ms != -1:
            durations.append((args.steady_warmup_ms, c.task_dt))
        for ms, unit in durations:
            if not np.isfinite(ms) or ms < unit or not np.isclose(ms/unit, round(ms/unit), rtol=0):
                raise ValueError('Invalid pool duration: update in microsteps, warmup in task steps')
        self.steps = round(args.steady_update_ms / c.dt)
        self.rng = torch.Generator(device=args.device).manual_seed(args.seed + 17)
        self.cursor = 0
        self.settings = {k: getattr(args, k) for k in self.keys}
        if saved is None:
            warm = None if args.steady_warmup_ms < 0 else args.steady_warmup_ms
            self.state, _ = model.steady_pool(args.steady_pool, self.rng, warm, chunk=args.steady_chunk)
            # Triton packs refractory counters as floats; persist the native integer state.
            self.state = (*self.state[:6], self.state[6].long(), *self.state[7:])
        else:
            expected = model.initial_state(args.steady_pool)
            state = saved['state']
            if (len(state) != len(expected) or not 0 <= saved['cursor'] < args.steady_pool or
                    any(x.shape != y.shape or x.dtype != y.dtype for x, y in zip(state, expected))):
                raise ValueError('Invalid rolling pool checkpoint')
            self.state = tuple(t.to(args.device) for t in state)
            self.cursor = saved['cursor']
            self.rng.set_state(saved['rng'])

    @torch.no_grad()
    def update(self, model, args):
        idx = (torch.arange(args.steady_update_batch, device=args.device) + self.cursor) % args.steady_pool
        subset = tuple(t.index_select(0, idx) for t in self.state)
        updated = model.advance_background(subset, self.steps, self.rng, args.strategy)
        for dst, src in zip(self.state, updated):
            dst.index_copy_(0, idx, src.to(dst.dtype))
        self.cursor = (self.cursor + args.steady_update_batch) % args.steady_pool

    def state_dict(self):
        return dict(state=self.state, cursor=self.cursor, rng=self.rng.get_state(), settings=self.settings)


def apply_steady(model, steady_pool, batch, device):
    idx = torch.randint(0, steady_pool[0].shape[0], (batch,))
    model.steady_state_override = tuple(t[idx].to(device) for t in steady_pool)


def balance_recurrent_block_grads(model, max_scale=10.0):
    """Equalize raw-g gradient norms before global clipping.

    The geometric-mean target is scale-neutral. A bounded multiplier avoids
    turning a nearly silent block into an unstable update. Returns diagnostics.
    """
    blocks = {}
    for tag in G_TAGS:
        p = getattr(model, 'raw_g_' + tag, None)
        if p is not None and p.grad is not None:
            blocks[tag] = p
    norms = {tag: float(p.grad.detach().double().norm()) for tag, p in blocks.items()}
    active = [v for v in norms.values() if np.isfinite(v) and v > 1e-30]
    if len(active) < 2:
        return dict(before=norms, after=norms, scales={tag: 1.0 for tag in norms})
    target = float(np.exp(np.mean(np.log(active))))
    scales = {}
    for tag, p in blocks.items():
        n = norms[tag]
        scale = target / max(n, 1e-30)
        scale = min(float(max_scale), max(1.0 / float(max_scale), scale))
        p.grad.mul_(scale)
        scales[tag] = scale
    after = {tag: float(p.grad.detach().double().norm()) for tag, p in blocks.items()}
    return dict(before=norms, after=after, scales=scales)


def recurrent_direction(model, previous):
    grads = [p.grad.detach().flatten() for n, p in model.named_parameters()
             if (n.startswith('raw_g') or n == 'log_tau_ratio') and p.grad is not None]
    current = torch.cat(grads) if grads else None
    if previous is None or current is None:
        return None, current
    cos = float(torch.nn.functional.cosine_similarity(current, previous, dim=0))
    return cos, current


def _phase_param_sets(model):
    """two_phase 的两组参数：耦合层 (raw_g* / tau_di_raw) 与输入/读出层（其余可训练）。"""
    coupling, aux = [], []
    for name, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        (coupling if (name.startswith('raw_g') or name == 'tau_di_raw') else aux).append(prm)
    return coupling, aux


def _clear_grads(params):
    for prm in params:
        prm.grad = None


def _probe_time(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    return time.perf_counter()


def background_i_cap_loss(rate_i, args):
    """Single-sided I budget, per-neuron mean; rate_i is in rate/25-Hz units."""
    return (getattr(args, 'noise_cap_reg_i', 0.0)
            * torch.relu(rate_i - getattr(args, 'noise_rate_cap_i_hz', 30.0) / 25.).square().mean())


def background_rate_loss(model, args, batch, step, steady_pool):
    """Background-only spike-rate loss from the existing detached steady pool.

    No encoder, rule, fixation or task clock. I defaults to unconstrained in
    E-band mode. This branch has no auxiliary parameters to update in pass B.
    """
    if steady_pool is None or steady_pool[0].shape[0] == 0:
        raise ValueError('background probe requires a nonempty steady_pool')
    started = _probe_time(args.device)
    gen = torch.Generator(device=args.device).manual_seed(args.seed + 700001 + step)
    batch = min(batch, args.noise_probe_batch) if args.noise_probe_batch > 0 else batch
    names = ('_spike_hist', '_delay_zeros', '_triton_tail', '_readout_history')
    saved = {name: getattr(model, name, None) for name in names}
    try:
        model.initial_state(batch, gen)  # reset private streaming buffers
        indices = torch.randint(steady_pool[0].shape[0], (batch,),
                                device=args.device, generator=gen)
        state = tuple(z.detach().index_select(0, indices.to(z.device)).to(args.device)
                      for z in steady_pool)
        micro = model.micro_steps
        burn = int(np.ceil(getattr(args, 'noise_probe_burnin_ms', 0.) / 20.))
        measure = max(1, int(np.ceil(args.noise_probe_ms / 20.)))
        with torch.no_grad():
            for _ in range(burn):
                bg = type(model).background(model, micro, batch, gen)
                for external in bg:
                    state = model.step(state, external)
        warmed = _probe_time(args.device)
        model.last_noise_probe_burnin_seconds = warmed - started
        # 逐神经元（不是群体平均）：每个神经元自己的稳态率都要落在 band / cap 内
        acc_e = torch.zeros(model.cfg.n_e, device=state[5].device, dtype=state[5].dtype)
        acc_i = torch.zeros(model.cfg.n_i, device=state[5].device, dtype=state[5].dtype)
        acc_ve = torch.zeros(model.cfg.n_e, device=state[5].device, dtype=state[5].dtype)
        for _ in range(measure):
            bg = type(model).background(model, micro, batch, gen)
            for external in bg:
                state = model.step(state, external)
                acc_e = acc_e + state[5][:, :model.cfg.n_e].mean(0)
                acc_i = acc_i + state[5][:, model.cfg.n_e:].mean(0)
                acc_ve = acc_ve + state[0][:, :model.cfg.n_e].mean(0)
        scale = 1000. / (model.cfg.dt * measure * micro * 25.)
        r_e, r_i = acc_e * scale, acc_i * scale          # [n_e], [n_i] per-neuron rate/25Hz
        band = getattr(args, 'noise_rate_band_hz', None)
        if band is None:
            e_pen = (r_e - args.noise_rate_target_hz / 25.).square().mean()
        else:
            e_pen = (torch.relu(band[0] / 25. - r_e).square()
                     + torch.relu(r_e - band[1] / 25.).square()).mean()
        penalty = args.noise_rate_reg * e_pen
        v_reg = float(getattr(args, 'noise_v_reg', 0.0))
        model.last_noise_v_loss = 0.0
        if v_reg > 0:
            v_t = float(getattr(args, 'noise_v_target_mv', model.cfg.v_th))
            v_mean = acc_ve / (measure * micro)
            v_pen = torch.relu(v_t - v_mean).square().mean()
            penalty = penalty + v_reg * v_pen
            model.last_noise_v_loss = float((v_reg * v_pen).detach())
        penalty = penalty + args.noise_cap_reg * torch.relu(r_e - args.noise_rate_cap_hz / 25.).square().mean()
        i_cap_pen = background_i_cap_loss(r_i, args)
        penalty = penalty + i_cap_pen
        model.last_noise_i_cap_loss = float(i_cap_pen.detach())
        w_i = args.noise_rate_reg_i
        if w_i is None:
            w_i = args.noise_rate_reg if band is None else 0.0
        if w_i > 0:
            penalty = penalty + w_i * (r_i - args.noise_rate_target_i_hz / 25.).square().mean()
        # 诊断：逐神经元的 min/median/max（Hz）
        model.last_noise_e_lo_hz = float(torch.quantile(r_e, 0.05).detach()) * 25.0
        model.last_noise_e_hi_hz = float(torch.quantile(r_e, 0.95).detach()) * 25.0
        model.last_noise_i_hi_hz = float(torch.quantile(r_i, 0.95).detach()) * 25.0
        model.last_noise_probe_measure_seconds = _probe_time(args.device) - warmed
        return penalty, r_e, r_i
    finally:
        for name, value in saved.items():
            setattr(model, name, value)


def task_phase_labels(trial, device):
    """Disjoint epoch labels, with response taking priority over stimulus."""
    labels = np.zeros(trial.x.shape[:2], dtype=np.int64)
    times = np.arange(len(trial.x))[:, None]
    for phase, prefix in enumerate(PERIOD_KEYS[1:], 1):
        for name, (start, stop) in trial.epochs.items():
            if name.startswith(prefix):
                start = 0 if start is None else np.asarray(start)
                stop = len(trial.x) if stop is None else np.asarray(stop)
                labels[np.broadcast_to((times >= start) & (times < stop), labels.shape)] = phase
    return torch.as_tensor(labels, device=device)


_Q_LABELS = {}


def struct_q_ee(model, labels, weight):
    """把 -weight*Q_ee 的梯度按与现有 FR 梯度同范数的方式加到 raw_g_ee.grad。

    Q 用 Newman modularity（对称化 W_ee），与 struct_q_train 口径一致。
    """
    prm = model.raw_g_ee
    if prm.grad is None:
        prm.grad = torch.zeros_like(prm)
    g_base = prm.grad.detach().clone()
    raw = prm.detach().clone().requires_grad_(True)
    W = torch.nn.functional.softplus(raw) * model.cfg.g_ref_ee
    A = 0.5 * (W + W.t())
    m = A.sum()
    k = A.sum(1)
    lab = torch.as_tensor(labels, device=W.device, dtype=torch.long)
    same = (lab[:, None] == lab[None, :]).to(W.dtype)
    Q = ((A - torch.outer(k, k) / m) * same).sum() / m
    (-Q).backward()
    gq = raw.grad.detach()
    scale = weight * float(g_base.norm()) / max(float(gq.norm()), 1e-12)
    prm.grad.copy_(g_base + scale * gq)
    return float(Q.detach())


def _loss_kwargs(args):
    """backward_trial 的损失项参数（两个 pass 共用同一份，避免重复逻辑）。"""
    return dict(rate_reg=args.rate_reg, rate_target_hz=args.rate_target_hz,
                fr_homeo_reg=getattr(args, 'fr_homeo_reg', 0.0),
                fr_homeo_target_hz=getattr(args, 'fr_homeo_target_e_hz', 25.0),
                fr_homeo_lambda=getattr(args, 'fr_homeo_lambda', 0.45),
                fr_homeo_target_i_hz=getattr(args, 'fr_homeo_target_i_hz', None),
                angle_weight=args.angle_loss_weight, l1_h=args.l1_h, l2_h=args.l2_h,
                l1_weight=args.l1_weight, l2_weight=args.l2_weight,
                fix_hinge_weight=args.fix_hinge_weight, fix_hinge_thresh=args.fix_hinge_thresh,
                fix_hinge_margin=args.fix_hinge_margin, peak_width_weight=args.peak_width_weight,
                min_rate_hz=args.min_rate_hz, min_rate_reg=args.min_rate_reg,
                min_rate_window_ms=args.min_rate_window_ms,
                max_rate_hz=args.max_rate_hz, max_rate_reg=args.max_rate_reg,
                max_mean_rate_hz=args.max_mean_rate_hz, max_mean_rate_reg=args.max_mean_rate_reg,
                homeo_ratio=args.homeo_target_ratio, homeo_reg=args.homeo_reg,
                tc_spike_reg=getattr(args, 'tc_spike_reg', 0.0),
                task_rate_budget_reg=getattr(args, 'task_rate_budget_reg', 0.0),
                task_rate_caps=getattr(args, 'task_rate_caps', (10., 10., 10., 10.)),
                task_loss_weight=float(getattr(args, 'task_loss_weight', 1.0)))


def apply_steady_controller(model, r_e_hz, r_i_hz, args):
    """逐神经元乘性控制器：直接缩放每个神经元的输入权重列，把背景稳态率推到目标带。
    不走梯度（probe 梯度只有任务梯度的 ~5%）。"""
    c = model.cfg
    band = getattr(args, 'noise_rate_band_hz', None)
    cap_i = float(getattr(args, 'noise_rate_cap_i_hz', 30.0))
    gain = float(getattr(args, 'steady_ctrl_gain', 1.0))
    lo, hi = getattr(args, 'steady_ctrl_clip', (0.7, 1.4))
    with torch.no_grad():
        # I：单侧上限
        s_i = torch.clamp((cap_i / r_i_hz.clamp_min(1e-3)) ** gain, lo, hi)
        s_i = torch.where(r_i_hz > cap_i, s_i, torch.ones_like(s_i))
        # E：双侧目标带
        s_e = torch.ones_like(r_e_hz)
        if band is not None:
            below = r_e_hz < float(band[0])
            above = r_e_hz > float(band[1])
            s_e[below] = torch.clamp((float(band[0]) / r_e_hz[below].clamp_min(1e-3)) ** gain, lo, hi)
            s_e[above] = torch.clamp((float(band[1]) / r_e_hz[above].clamp_min(1e-3)) ** gain, lo, hi)
        def scale_rows(prm, s):
            # 行 = 目标神经元；raw theta 参数化 g = g_ref*softplus(theta)
            factor = getattr(c, 'g_ref_' + prm[0], 1.) if c.g_normalized else 1.
            g = torch.nn.functional.softplus(prm[1]) * factor
            g_new = g * s[:, None].to(g.dtype)
            prm[1].copy_(torch.log(torch.expm1((g_new / factor).clamp_min(1e-8))))
        scale_rows(('ie', model.raw_g_ie), s_i)      # E -> I
        scale_rows(('ii', model.raw_g_ii), s_i)      # I -> I
        scale_rows(('ee', model.raw_g_ee), s_e)      # E -> E
        scale_rows(('ei', model.raw_g_ei), s_e)      # I -> E
    model.last_steady_ctrl_si = float(s_i.mean().detach())
    model.last_steady_ctrl_se = float(s_e.mean().detach())


def structural_modularity(raw_g_ee, ref_ee, labels):
    """固定 cluster 标签下的有向加权模块度 Q（可微，作用在 G_EE 物理权重上）。"""
    A = torch.nn.functional.softplus(raw_g_ee) * ref_ee
    m = A.sum().clamp_min(1e-12)
    k_out, k_in = A.sum(1), A.sum(0)
    same = (labels[:, None] == labels[None, :]).to(A.dtype)
    Q = ((A - torch.outer(k_out, k_in) / m) * same).sum() / m
    return Q, A


def train_step(model, opt, args, strategy, window, x, y, mask, noise, steady_pool, previous_grad,
               intsyn=None, step=0, trial=None):
    """一步：前向 + 反传 + 权重正则 + 梯度裁剪 + 更新。

    two_phase（phase3）：先反传并只更新耦合层；每 --aux_every 步用更新后的耦合
    重放同一条 trial（恢复同一噪声 RNG），再反传并只更新输入/读出层。
    """
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.last_aux_stepped = None
    model.last_aux_skipped = False
    model.last_aux_grad_norm = None
    model.last_block_grad_balance = None
    model.last_noise_rate_hz = None
    model.last_noise_rate_i_hz = None
    two_phase = bool(getattr(args, 'two_phase', False))
    noise_state = None
    if two_phase:
        if intsyn is not None:
            raise ValueError('--two_phase 与 --intsyn_c 互斥（路径积分语义未定义）')
        coupling_params, aux_params = _phase_param_sets(model)
        if not coupling_params or not aux_params:
            raise ValueError('--two_phase 需要耦合层与输入/读出层都可训练')
        noise_state = noise.get_state()        # pass B 必须重放同一条 trial 的同一噪声
    loss_kwargs = _loss_kwargs(args)
    if loss_kwargs['task_rate_budget_reg'] > 0:
        loss_kwargs['task_phases'] = task_phase_labels(trial, x.device)
    opt.zero_grad(set_to_none=True)
    if intsyn is not None:
        intsyn.before_step()
    if getattr(args, 'background_only', False):
        x = torch.zeros_like(x)                  # 纯 Poisson 背景，无任务输入
    apply_steady(model, steady_pool, x.shape[1], args.device)
    pred, data_loss = backward_trial(model, x, y, mask, noise, strategy, window,
                                     **loss_kwargs)
    if float(getattr(args, 'struct_q_weight', 0.0) or 0.0) > 0:
        _lab = _Q_LABELS.get('labels')
        if _lab is None:
            _lab = json.loads(Path(args.struct_q_cluster).read_text(encoding='utf-8'))['labels']
            _Q_LABELS['labels'] = _lab
        model.last_struct_q = struct_q_ee(model, _lab, float(args.struct_q_weight))
    # Pure-background regularization, separately warmed up and measured.
    model.last_noise_loss = 0.0
    model.last_noise_i_cap_loss = 0.0
    model.last_noise_probe_seconds = 0.0
    model.last_noise_probe_burnin_seconds = 0.0
    model.last_noise_probe_measure_seconds = 0.0
    model.last_noise_probe_backward_seconds = 0.0
    noise_probe_on = getattr(args, 'noise_probe_ms', 0.0) > 0 and (
        args.noise_rate_reg > 0 or args.noise_cap_reg > 0
        or float(getattr(args, 'noise_rate_reg_i', 0.0) or 0.0) > 0
        or getattr(args, 'noise_cap_reg_i', 0.0) > 0
        or getattr(args, 'noise_v_reg', 0.0) > 0
        or getattr(args, 'steady_controller', False))
    probe_every = max(1, int(getattr(args, 'noise_probe_every', 20)))
    if noise_probe_on and step % probe_every == 0:
        probe_started = _probe_time(args.device)
        noise_pen, r_e, r_i = background_rate_loss(model, args, x.shape[1], step, steady_pool)
        backward_started = _probe_time(args.device)
        noise_pen.backward()
        probe_finished = _probe_time(args.device)
        model.last_noise_probe_backward_seconds = probe_finished - backward_started
        model.last_noise_probe_seconds = probe_finished - probe_started
        model.last_noise_loss = float(noise_pen.detach())
        model.last_noise_rate_hz = float(r_e.mean().detach()) * 25.0
        model.last_noise_rate_i_hz = float(r_i.mean().detach()) * 25.0
        if getattr(args, 'steady_controller', False):
            apply_steady_controller(model, r_e.detach() * 25.0, r_i.detach() * 25.0, args)
    data_grads = None
    if intsyn is not None:
        data_grads = [None if p.grad is None else p.grad.detach().clone() for p in intsyn.params]
    reg = sum(p.square().mean() for p in (model.encoder.weight, model.readout.weight)) * 1e-6
    if reg.requires_grad:
        reg.backward()
    model.last_Q_ee = None
    model.last_struct_mod_loss = 0.0
    if STRUCT_MOD_LABELS is not None:
        _ref = getattr(model.cfg, 'g_ref_ee', 1.0) if model.cfg.g_normalized else 1.0
        with torch.no_grad():
            _Q, _ = structural_modularity(model.raw_g_ee, float(_ref), STRUCT_MOD_LABELS)
        model.last_Q_ee = float(_Q)
    if getattr(args, 'struct_mod_reg', 0.0) > 0 and STRUCT_MOD_LABELS is not None:
        ref_ee = getattr(model.cfg, 'g_ref_ee', 1.0) if model.cfg.g_normalized else 1.0
        Q, A = structural_modularity(model.raw_g_ee, float(ref_ee), STRUCT_MOD_LABELS)
        mod_loss = -args.struct_mod_reg * Q
        mod_loss.backward()
        model.last_Q_ee = float(Q.detach())
        model.last_struct_mod_loss = float(mod_loss.detach())
    if intsyn is not None and intsyn.c > 0:                 # 延续学习正则
        _int_loss = intsyn.reg_loss()
        if _int_loss is not None:
            _int_loss.backward()
    phase_rates_a = model.last_phase_rate_hz
    budget_loss_a = model.last_task_budget_loss
    mean_rate_a = getattr(model, 'last_mean_rate_hz', None)
    cos, previous_grad = recurrent_direction(model, previous_grad)
    if STRUCT_MOD_CROSS is not None and model.raw_g_ee.grad is not None:
        model.raw_g_ee.grad.mul_(STRUCT_MOD_CROSS.to(model.raw_g_ee.grad.dtype))
    if two_phase:
        # pass A：只更新耦合层（输入/读出层梯度丢弃）
        _clear_grads(aux_params)
        if getattr(args, 'block_grad_balance', False):
            model.last_block_grad_balance = balance_recurrent_block_grads(
                model, getattr(args, 'block_grad_balance_max_scale', 10.0))
        raw_norm, norm = clip_gradients(model, args.max_grad_norm)
        opt.step()
        if step % max(1, int(args.aux_every)) == 0:
            # pass B：恢复同一噪声 RNG，用更新后的耦合重放同一条 trial；
            # 只更新输入/读出层（耦合层梯度丢弃）
            noise.set_state(noise_state)
            opt.zero_grad(set_to_none=True)
            try:
                backward_trial(model, x, y, mask, noise, strategy, window, **loss_kwargs)
                reg_aux = sum(p.square().mean() for p in (model.encoder.weight, model.readout.weight)) * 1e-6
                reg_aux.backward()
                _clear_grads(coupling_params)
                _, aux_norm = clip_gradients(model, args.max_grad_norm)
            except FloatingPointError as _exc:
                # 耦合层本步已更新；aux 这一步跳过，不能把非有限梯度交给优化器
                opt.zero_grad(set_to_none=True)
                model.last_aux_skipped = True
                print('[two_phase] pass B 非有限梯度，跳过输入/读出更新: %r' % (_exc,), flush=True)
            else:
                opt.step()
                model.last_aux_stepped = True
                model.last_aux_grad_norm = float(aux_norm)
        if mean_rate_a is not None:            # 日志用 pass A 的量
            model.last_mean_rate_hz = mean_rate_a
        model.last_phase_rate_hz = phase_rates_a
        model.last_task_budget_loss = budget_loss_a
        total = data_loss + float(reg.detach()) + model.last_noise_loss
    else:
        if getattr(args, 'block_grad_balance', False):
            model.last_block_grad_balance = balance_recurrent_block_grads(
                model, getattr(args, 'block_grad_balance_max_scale', 10.0))
        raw_norm, norm = clip_gradients(model, args.max_grad_norm)
        opt.step()
        if model.cfg.tau_only:
            model.project_tau()
        total = data_loss + float(reg.detach()) + model.last_noise_loss
    if intsyn is not None:
        intsyn.after_step(data_grads)
    if getattr(args, 'mod_every', 0) > 0:
        _MOD['step'] = _MOD.get('step', 0) + 1
        if _MOD['step'] % int(args.mod_every) == 0:
            record_q(_MOD['step'] + _MOD.get('origin', 0), model, args)
    if getattr(args, 'lya_mode', 'off') == 'proj':
        _LYA['step'] += 1
        if _LYA['step'] % max(1, int(args.lya_every)) == 0:
            sig, f = project_lyapunov(model, args)
            if sig is not None:
                print('[lya] sigma=%+.6f /ms  f=%.4f  (第 %d 次投影)'
                      % (sig, f, _LYA['applied']), flush=True)
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return total, pred, cos, raw_norm, norm, elapsed, previous_grad


_LOG_FILES = {}


def log_step(out, args, step, rule, loss, pred, tr, cos, raw_norm, norm, elapsed, model):
    entry = dict(step=step, rule=str(rule), loss=loss, perf=performance(pred, tr.y_loc),
                 seconds=elapsed, grad_norm=float(raw_norm), clipped_grad_norm=float(norm),
                 recurrent_grad_cosine=cos, task_steps=len(tr.x) if hasattr(tr, 'x') else None,
                 mean_rate_hz=getattr(model, 'last_mean_rate_hz', None),
                 noise_rate_hz=getattr(model, 'last_noise_rate_hz', None),
                 noise_rate_i_hz=getattr(model, 'last_noise_rate_i_hz', None),
                 struct_Q_ee=getattr(model, 'last_Q_ee', None),
                 struct_mod_loss=getattr(model, 'last_struct_mod_loss', 0.0),
                 noise_e_lo_hz=getattr(model, 'last_noise_e_lo_hz', None),
                 noise_e_hi_hz=getattr(model, 'last_noise_e_hi_hz', None),
                 noise_i_hi_hz=getattr(model, 'last_noise_i_hi_hz', None),
                 tc_R=getattr(model, 'last_tc_R', None),
                 tc_lambda=getattr(model, 'last_tc_lambda', None),
                 tc_pen=float(model.last_tc_pen.detach()) if getattr(model, 'last_tc_pen', None) is not None else None,
                 lr=getattr(model, 'last_lr', None),
                 phase_rate_hz=getattr(model, 'last_phase_rate_hz', {}),
                 task_budget_loss=getattr(model, 'last_task_budget_loss', 0.0),
                 noise_regularization_loss=getattr(model, 'last_noise_loss', 0.0),
                 noise_i_cap_loss=getattr(model, 'last_noise_i_cap_loss', 0.0),
                 noise_v_loss=getattr(model, 'last_noise_v_loss', 0.0),
                 noise_probe_seconds=getattr(model, 'last_noise_probe_seconds', 0.0),
                 noise_probe_burnin_seconds=getattr(model, 'last_noise_probe_burnin_seconds', 0.0),
                 noise_probe_measure_seconds=getattr(model, 'last_noise_probe_measure_seconds', 0.0),
                 noise_probe_backward_seconds=getattr(model, 'last_noise_probe_backward_seconds', 0.0),
                 block_grad_balance=getattr(model, 'last_block_grad_balance', None),
                 memory_delay_ms=getattr(args, 'memory_delay_ms', ()),
                 rate_reg=args.rate_reg,
                 fr_homeo_reg=getattr(args, 'fr_homeo_reg', 0.0),
                 fr_homeo_target_hz=getattr(args, 'fr_homeo_target_e_hz', 25.0),
                 fr_homeo_lambda=getattr(args, 'fr_homeo_lambda', 0.45),
                fr_homeo_target_i_hz=getattr(args, 'fr_homeo_target_i_hz', None),
                 homeo_ratio=getattr(model, 'last_homeo_ratio', None),
                 aux_step=getattr(model, 'last_aux_stepped', None),
                 aux_grad_norm=getattr(model, 'last_aux_grad_norm', None),
                 peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20
                 if args.device.startswith('cuda') else None)
    if model.cfg.tau_only and step % max(1, args.log_every) == 0:
        tau = model.recurrent_tau().detach().cpu()
        grad = model.log_tau_ratio.grad.detach().cpu()
        for i, src in enumerate('ei'):
            for dst, sl in [('e', slice(None, model.cfg.n_e)), ('i', slice(model.cfg.n_e, None))]:
                v = tau[i, sl]
                entry['tau_' + dst + src] = dict(mean=float(v.mean()), std=float(v.std(unbiased=False)),
                    min=float(v.min()), max=float(v.max()), clipped_log_grad_norm=float(grad[i, sl].norm()))
    line = json.dumps(entry)
    key = str((out / 'train.jsonl').resolve())
    fh = _LOG_FILES.get(key)
    if fh is None:
        fh = open(key, 'a', encoding='utf-8')
        _LOG_FILES[key] = fh
    fh.write(line + '\n')
    every = max(1, int(getattr(args, 'log_every', 50) or 1))
    if step % every == 0:
        fh.flush()
        print(line, flush=True)


def save_latest(out, model, opt, step, hp, noise, scale_rng, intsyn=None, rolling=None):
    """原子写 latest.pt（Windows 上直接覆盖会被 reader 占用打断）。"""
    payload = dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step + 1,
                   config=model.config_dict(), task_rng=hp['rng'].get_state(),
                   scale_rng=scale_rng.get_state(), noise_rng=noise.get_state(),
                   torch_rng=torch.get_rng_state())
    if intsyn is not None:                                  # 延续学习状态（块边界重要性/锚点）
        payload['intsyn'] = intsyn.state_dict()
    if rolling is not None:
        payload['rolling_pool'] = rolling.state_dict()
    tmp = out / 'latest.pt.tmp'
    try:
        torch.save(payload, tmp)
        for _ in range(40):
            try:
                tmp.replace(out / 'latest.pt')
                break
            except PermissionError:
                time.sleep(0.25)
        else:
            raise PermissionError('Could not replace latest.pt')
    except Exception as exc:
        if rolling is not None:
            raise
        print(json.dumps(dict(save_warning=repr(exc)[:200], step=step + 1)), flush=True)


def run_eval(out, model, rules, args, strategy, step, steady_pool=None):
    prior = getattr(model, 'steady_state_override', None)
    eval_pool = None
    if args.rolling_steady:
        seed = args.seed + 20000
        gen = torch.Generator(device=args.device).manual_seed(seed)
        eval_pool, _ = model.steady_pool(args.eval_steady_pool, gen, args.eval_steady_warmup_ms,
                                         seed=seed, chunk=args.steady_chunk)
    elif model.cfg.tau_only:
        # Select deterministic positions from the current pool without advancing train RNG.
        idx = torch.arange(args.batch, device=steady_pool[0].device) % steady_pool[0].shape[0]
        model.steady_state_override = tuple(t[idx] for t in steady_pool)
    try:
        validation = evaluate(model, rules, args.device, strategy, args.eval_batches, args.batch,
                              args.seed + 10000, memory_delay_ms=args.memory_delay_ms, eval_pool=eval_pool)
    finally:
        model.steady_state_override = prior
    report = dict(step=step + 1, validation=validation)
    if args.rolling_steady:
        report.update(eval_steady_pool=args.eval_steady_pool, eval_warmup_ms=args.eval_steady_warmup_ms)
    print(json.dumps(report), flush=True)
    with (out / 'eval.jsonl').open('a') as f:
        f.write(json.dumps(report) + '\n')


# ---------------------------------------------------------------- 主流程
def train(args):
    if not np.isfinite(args.noise_cap_reg_i) or args.noise_cap_reg_i < 0:
        raise ValueError('noise_cap_reg_i must be finite and nonnegative')
    if not np.isfinite(args.noise_rate_cap_i_hz) or args.noise_rate_cap_i_hz < 0:
        raise ValueError('noise_rate_cap_i_hz must be finite and nonnegative')
    if args.noise_cap_reg_i > 0 and (not np.isfinite(args.noise_probe_ms) or args.noise_probe_ms <= 0):
        raise ValueError('noise_cap_reg_i requires positive finite noise_probe_ms')
    if args.noise_probe_every < 1 or args.noise_probe_batch < 0:
        raise ValueError('noise_probe_every must be >=1; noise_probe_batch must be >=0')
    if args.task_rate_budget_reg > 0 and (args.rate_reg > 0 or args.window != 0):
        raise ValueError('task_rate_budget_reg requires rate_reg=0 and window=0')
    if any(not np.isfinite(v) or v < 0 for v in args.task_rate_caps):
        raise ValueError('task_rate_caps must be finite and nonnegative')
    if args.noise_rate_band_hz is not None:
        lo, hi = args.noise_rate_band_hz
        if not (np.isfinite(lo) and np.isfinite(hi) and 0 <= lo <= hi):
            raise ValueError('invalid noise_rate_band_hz')
        if args.noise_probe_ms <= 0 or (args.noise_rate_reg <= 0
                                          and not getattr(args, 'steady_controller', False)):
            raise ValueError('noise_rate_band_hz requires positive noise_probe_ms and noise_rate_reg')
    if not np.isfinite(args.noise_probe_burnin_ms) or args.noise_probe_burnin_ms < 0:
        raise ValueError('noise_probe_burnin_ms must be finite and nonnegative')
    if args.memory_delay_ms:
        from task import sample_memory_delay
        check_hp = task_hp(args.seed)
        check_hp['memory_delay_ms'] = args.memory_delay_ms
        sample_memory_delay(check_hp, 1)
    hp, model, opt, (noise, scale_rng), first_step = setup(args)
    saved_pool = (_MOD.get('saved') or {}).get('rolling_pool') if first_step else None
    if saved_pool is not None:
        args.rolling_steady = True
        for key in RollingPool.keys:
            setattr(args, key, saved_pool['settings'][key])
    perturb_g(model, args)
    rolling = RollingPool(model, args, saved_pool) if args.rolling_steady else None

    out = Path(args.out)
    if model.cfg.tau_only and not first_step and out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose an empty output directory for tau transfer')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(model.config_dict(), indent=2))
    (out / 'arguments.json').write_text(json.dumps(vars(args), indent=2))

    rules = rules_dict['all'] if args.rule == 'all' else [r.strip() for r in args.rule.split(',') if r.strip()]
    _MOD['rules'] = list(rules)
    _MOD['hp'] = hp
    strategy = 'eager' if args.strategy == 'tbptt' else args.strategy
    window = args.window
    if window < 0:
        raise ValueError('window must be nonnegative; 0 means full BPTT')
    hard_set = set(t.strip() for t in args.hard_tasks.split(',') if t.strip())
    _MOD['out'] = out
    _MOD['origin'] = int(first_step)      # resume 起点：Q 记录用全局 step 标注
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

    if rolling is not None:
        steady_pool = rolling.state
        print(json.dumps(dict(rolling_steady=True, restored=saved_pool is not None,
                              cursor=rolling.cursor, **rolling.settings)), flush=True)
    else:
        warm = None if args.steady_warmup_ms < 0 else args.steady_warmup_ms
        steady_gen = torch.Generator(device=args.device).manual_seed(args.seed + 17)
        steady_pool, steady_info = model.steady_pool(args.steady_pool, steady_gen,
                                                     warmup_ms=warm, chunk=args.steady_chunk)
        print(json.dumps(dict(steady_init=True, method=steady_info['method'],
                              warmup_ms=steady_info['warmup_ms'],
                              pool=int(steady_pool[0].shape[0]), refresh=args.steady_refresh)), flush=True)

    previous_grad = None

    # ---- 顺序（延续）学习：解析任务块，覆盖总步数 ----
    blocks, block_starts, block_ends, intsyn = None, None, None, None
    if getattr(args, 'easy_task', False):
        hp['easy_task'] = True                       # DM 一致性 ×10（官方 sequential 设定）
        print('[easy_task] DM/DlyDM 的 coherence ×10', flush=True)
    if getattr(args, 'seq_blocks', ''):
        blocks = [[r.strip() for r in blk.split(',') if r.strip()]
                  for blk in args.seq_blocks.split('|') if blk.strip()]
        unknown = [r for blk in blocks for r in blk if r not in rules_dict['all']]
        if unknown:
            raise ValueError('seq_blocks 里有未知任务: %r' % unknown)
        per_task_steps = max(1, int(round(args.trials_per_task / max(1, args.batch))))
        block_steps = [per_task_steps * len(blk) for blk in blocks]
        total = sum(block_steps)
        if args.steps != total:
            print('[seq] --steps 被覆盖: %d → %d（%d trials/任务 × %d 任务 / batch %d）'
                  % (args.steps, total, args.trials_per_task,
                     sum(len(b) for b in blocks), args.batch), flush=True)
        args.steps = total
        if first_step > 0:                       # 续训：只跑剩余步数（块边界用绝对 step 判定）
            args.steps = max(0, total - int(first_step))
            print('[seq] 续训：从 step %d 继续，剩余 %d 步（总计划 %d）'
                  % (first_step, args.steps, total), flush=True)
        block_starts = np.cumsum([0] + block_steps[:-1]).tolist()
        block_ends = np.cumsum(block_steps).tolist()
        print('[seq] %d 个任务块:' % len(blocks), flush=True)
        for i, (blk, n) in enumerate(zip(blocks, block_steps)):
            print('  块%d [step %5d-%5d, %d 步] %s'
                  % (i + 1, block_starts[i], block_ends[i] - 1, n, ','.join(blk)), flush=True)
        if getattr(args, 'intsyn_c', 0.0) > 0:
            trainable = [p for p in model.parameters() if p.requires_grad]
            intsyn = IntSynapses(trainable, c=args.intsyn_c, ksi=args.intsyn_ksi)
            saved = _MOD.get('saved')
            if saved is not None and saved.get('intsyn') is not None:
                intsyn.load_state_dict(saved['intsyn'])
                print('[seq] 已恢复突触智能状态（已完成 %d 个块）' % intsyn.n_blocks, flush=True)
            print('[seq] 突触智能: c=%.2f ksi=%.3f 跟踪 %d 个参数张量'
                  % (args.intsyn_c, args.intsyn_ksi, len(trainable)), flush=True)

    if getattr(args, 'mod_every', 0) > 0 and blocks is None:
        record_q(int(first_step), model, args)       # 未训练基线（第 0 次更新前）
    if intsyn is not None and blocks is not None and intsyn.n_blocks == 0:
        intsyn.start_block()                          # 全新训练：第一个块设定锚点（续训已有状态）
    if model.cfg.tau_only and first_step == 0:
        run_eval(out, model, rules, args, strategy, -1, steady_pool)
    for step in range(first_step, first_step + args.steps):
        blk_idx = None
        if blocks is not None:
            blk_idx = int(np.searchsorted(block_ends, step, side='right'))
            if step == block_starts[blk_idx]:
                if intsyn is not None and not (step == first_step and intsyn.n_blocks == 1):
                    intsyn.start_block()              # 新任务块：结算 Ω、重置 ω、换锚点
                print('[seq] 进入块%d（step=%d）: %s'
                      % (blk_idx + 1, step, ','.join(blocks[blk_idx])), flush=True)
                record_q(int(step), model, args)      # 块起点：算一次 modularity
            cur_rules = blocks[blk_idx]
        else:
            cur_rules = rules
        if urn is not None:
            rule = urn.draw_rule()
        elif bias_probs is not None and blocks is None:
            rule = rules[int(hp['rng'].choice(len(rules), p=bias_probs))]
        elif blocks is not None:
            rule = cur_rules[int(hp['rng'].choice(len(cur_rules)))]
        else:
            rule = hp['rng'].choice(rules)
        tr, x, y, mask = make_batch(rule, hp, args, hard_set, scale_rng, model)
        if rolling is not None:
            if step > 0 and step % args.steady_update_every == 0:
                rolling.update(model, args)
        elif step > first_step and args.steady_refresh > 0 and step % args.steady_refresh == 0:
            steady_pool, _ = model.steady_pool(args.steady_pool, steady_gen,
                                               warmup_ms=warm, chunk=args.steady_chunk)
        apply_lr_schedule(opt, step - first_step, args.steps, args)
        model.last_lr = float(opt.param_groups[0]['lr'])
        try:
            loss, pred, cos, raw_norm, norm, elapsed, previous_grad = train_step(
                model, opt, args, strategy, window, x, y, mask, noise, steady_pool,
                previous_grad, intsyn=intsyn, step=step, trial=tr)
            _SKIP['consec'] = 0
            skipped = False
        except FloatingPointError as _exc:
            # 偶发 NaN/Inf 梯度：权重未被 opt.step 修改，跳过本步继续训练
            _SKIP['n'] += 1
            _SKIP['consec'] += 1
            opt.zero_grad(set_to_none=True)
            print('[guard] step=%d 非有限梯度，跳过（累计 %d，连续 %d）: %r'
                  % (step, _SKIP['n'], _SKIP['consec'], _exc), flush=True)
            skipped = True
            if _SKIP['consec'] >= _SKIP['max_consec']:
                raise
        if not skipped:
            log_step(out, args, step + int(model.cfg.tau_only), rule, loss, pred, tr, cos, raw_norm, norm, elapsed, model)
        # 存档与 eval 不因本步被跳过而丢失（否则 25k 倍数步被跳过 ⇒ 该 ckpt 永久缺失）
        ckpt_step = step + 1 if model.cfg.tau_only or rolling is not None else step
        archive = args.ckpt_every > 0 and ckpt_step > 0 and ckpt_step % args.ckpt_every == 0
        # Avoid rewriting the entire pool on every optimizer step.
        if (rolling is None or archive or (step + 1) % args.steady_update_every == 0
                or (step + 1) % args.eval_every == 0 or step + 1 == first_step + args.steps
                or (blocks is not None and step + 1 == block_ends[blk_idx])):
            save_latest(out, model, opt, step, hp, noise, scale_rng, intsyn=intsyn, rolling=rolling)
        if archive:
            import shutil
            _src = out / 'latest.pt'
            if _src.exists():
                shutil.copy2(_src, out / ('ckpt_%07d.pt' % ckpt_step))
        # 任务块结束：存 ckpt（后续算 modularity）+ 全 20 任务 eval + 记录 Q
        if blocks is not None and (step + 1) == block_ends[blk_idx]:
            import shutil
            _src = out / 'latest.pt'
            if _src.exists():
                shutil.copy2(_src, out / ('ckpt_block%d_step%07d.pt' % (blk_idx + 1, step + 1)))
            print('[seq] 块%d 结束于 step=%d，已存 ckpt_block%d' % (blk_idx + 1, step + 1, blk_idx + 1), flush=True)
            if intsyn is not None and intsyn.c > 0:
                O = [float(O.sum()) for O in intsyn.Omega]
                print('[seq] Ω 总量 %.3e | 各张量: %s'
                      % (sum(O), ' '.join('%.1e' % x for x in O)), flush=True)
            record_q(int(step + 1), model, args)
            run_eval(out, model, rules_dict['all'], args, strategy, step, steady_pool)
            continue
        if (step + 1) % args.eval_every == 0 or step == first_step + args.steps - 1:
            run_eval(out, model, cur_rules, args, strategy, step, steady_pool)


# ---------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser()
    g = p.add_argument_group('任务与优化')
    g.add_argument('--rule', default='fdgo', help="单任务 / 逗号列表 / 'all'")
    g.add_argument('--steps', type=int, default=100)
    g.add_argument('--batch', type=int, default=8)
    g.add_argument('--seed', type=int, default=1)
    g.add_argument('--lr', type=float, default=1e-3)
    g.add_argument('--optimizer', default='adam', choices=['adam', 'muon'], help='优化器选择')
    g.add_argument('--muon_lr', type=float, default=0.02, help='Muon 学习率（用于二维参数）')
    g.add_argument('--lr_schedule', default='const', choices=['const', 'cosine'],
                   help='学习率调度：const 恒定 / cosine 余弦缓降到 lr_final_frac×初始')
    g.add_argument('--lr_final_frac', type=float, default=0.1,
                   help='余弦缓降的终点比例（末步 lr = 初始 × 该值）')
    g.add_argument('--tau_only', action='store_true',
                   help='Transfer --resume weights; fit recurrent E/I decay only, with fixed gains')
    g.add_argument('--tau_joint', action='store_true',
                   help='Fit weights and recurrent decay together; reset Adam on fixed-tau transfer')
    g.add_argument('--tau_lr', type=float, default=3e-4)
    g.add_argument('--g_lr', type=float, default=1e-4)
    g.add_argument('--max_grad_norm', type=float, default=10.0)
    g.add_argument('--block_grad_balance', action='store_true',
                   help='?????? block ? raw-g ???????????')
    g.add_argument('--block_grad_balance_max_scale', type=float, default=10.0,
                   help='?? block ??????/??????? 10')
    g.add_argument('--two_phase', action='store_true',
                   help='梯度解耦：先反传并只更新耦合层，再重放同一条 trial 只更新输入/读出层')
    g.add_argument('--aux_every', type=int, default=4,
                   help='输入/读出层每多少步更新一次（仅 --two_phase；必须 >=1）')
    g.add_argument('--eval_every', type=int, default=50)
    g.add_argument('--log_every', type=int, default=50, help='控制台打印间隔（train.jsonl 仍每步写）')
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
    g.add_argument('--no_autapse', action='store_true',
                   help='屏蔽 W_ee / W_ii 的对角线（自突触），训练与评测都生效')
    g.add_argument('--tau_rate', type=float, default=100.0)
    g.add_argument('--readout_window', type=int, default=5)
    g.add_argument('--input_layer', action='store_true',
                   help='用 n_input 个 LIF 输入神经元（每维一个）经 input_w 投到 E，替代 encoder 电流')
    g.add_argument('--input_w_mult', type=float, default=2.0, help='输入权重行和倍数（相对 external_g）')
    g.add_argument('--input_w_nonneg', action='store_true', help='输入权重用 softplus 参数化，恒非负')
    g.add_argument('--input_bias', action='store_true', help='输入层加逐神经元恒常偏置（对应 softplus 地板）')
    g.add_argument('--readout_nonneg', action='store_true', help='读出权重非负（softplus 参数化，仅兴奋通路）')
    g.add_argument('--freeze_except_readout', action='store_true', help='只训练读出层，其余全部冻结')
    g.add_argument('--readout_inh_pool', action='store_true', help='非负读出的同时加一条独立非负抑制读出通路')
    g.add_argument('--input_bias0', type=float, default=0.02, help='输入偏置初值（电导单位）')
    g.add_argument('--input_all', action='store_true',
                   help='输入脉冲同时驱动 E 和 I（input_w 形状 (n_e+n_i)×n_input）')
    g.add_argument('--input_F_hz', type=float, default=1000.0, help='输入神经元满驱动时的发放率')
    g.add_argument('--input_rect', default='softplus', choices=['softplus', 'relu'],
                   help='encoder 输入的整流方式：softplus（有 0.693 地板）或 relu（无地板）')
    g.add_argument('--input_tau_v_ms', type=float, default=20.0, help='输入 LIF 的膜时间常数 (ms)')
    g.add_argument('--input_vth', type=float, default=1.0, help='输入 LIF 的发放阈值')
    g.add_argument('--freeze_backbone', action='store_true',
                   help='冻结 E/I 耦合与 encoder，只训练输入层 (input_w) 与读出层')
    g.add_argument('--input_rate_norm', action='store_true',
                   help='按各维平均发放率等化输入驱动（默认只列归一化，保留 fix/rule 的幅度）')
    g.add_argument('--input_w_fixed', action='store_true',
                   help='冻结输入层权重 input_w（随机行和归一化投影），只训练 E/I 与读出')
    g.add_argument('--input_lr', type=float, default=None,
                   help='input_w 的独立学习率（脉冲梯度含 40 微步累加，建议 lr/40 ≈ 1e-5）')
    g.add_argument('--tau_de', type=float, default=2.0)
    g.add_argument('--tau_di', type=float, default=9.0)
    g.add_argument('--tau_r', type=float, default=0.5)
    # 续训默认沿用 ckpt 的 config（含 tau_*），下面三个只有显式传入才覆盖。
    g.add_argument('--tau_de_override', type=float, default=None,
                   help='续训时显式覆盖 ckpt 的 tau_de（不传=沿用 ckpt config）')
    g.add_argument('--tau_di_override', type=float, default=None,
                   help='续训时显式覆盖 ckpt 的 tau_di')
    g.add_argument('--tau_r_override', type=float, default=None,
                   help='续训时显式覆盖 ckpt 的 tau_r（phase3：恢复电导低通）')
    g.add_argument('--g_ee', type=float, default=0.006)
    g.add_argument('--g_ie', type=float, default=0.012)
    g.add_argument('--g_ei', type=float, default=0.090)
    g.add_argument('--g_ii', type=float, default=0.155)
    # ── timecode 读出（0-360° 映射为时间）──
    g.add_argument('--readout', default='rate_state', choices=['rate_state', 'timecode', 'ring_softmax'],
                   help='读出方式：rate_state=线性速率读出；timecode=时间码；'
                        'ring_softmax=输出 0.05+0.8·softmax(logits/T) 的调谐波')
    g.add_argument('--tc_window_ms', type=float, default=300.0, help='相位窗长 (ms)')
    g.add_argument('--tc_slots', type=int, default=15, help='相位槽数（=window/task_dt）')
    g.add_argument('--tc_aux_steps', type=int, default=6000, help='速率辅助头 bootstrap 步数')
    g.add_argument('--tc_aux_lambda0', type=float, default=0.5, help='辅助头初始混合权重')
    g.add_argument('--tc_tau_slots', type=float, default=0.0,
                   help='首脉冲加权时间常数（槽为单位；>0 ⇒ 窗内最早脉冲主导，0=均匀）')
    g.add_argument('--tc_spike_reg', type=float, default=0.0,
                   help='雪崩约束权重：惩罚每单元每周期超过 1 个脉冲（>0 才生效）')
    # ── 归一化耦合（θ 化）──
    g.add_argument('--g_normalized', action='store_true',
                   help='raw_g 存 θ（初值 1.0），物理 g = g_ref·softplus(θ)')
    g.add_argument('--g_ref_ee', type=float, default=0.006)
    g.add_argument('--g_ref_ie', type=float, default=0.012)
    g.add_argument('--g_ref_ei', type=float, default=0.099)
    g.add_argument('--g_ref_ii', type=float, default=0.1783)

    g = p.add_argument_group('稳态初始化')
    g.add_argument('--rolling_steady', action='store_true',
                   help='Advance background trajectories instead of full refresh; evaluate independently')
    g.add_argument('--steady_update_every', type=int, default=16)
    g.add_argument('--steady_update_batch', type=int, default=32)
    g.add_argument('--steady_update_ms', type=float, default=150.)
    g.add_argument('--eval_steady_pool', type=int, default=64)
    g.add_argument('--eval_steady_warmup_ms', type=float, default=3000.)
    g.add_argument('--steady_pool', type=int, default=512)
    g.add_argument('--steady_warmup_ms', type=float, default=-1.0, help='<0 = 用模型默认')
    g.add_argument('--steady_refresh', type=int, default=5000, help='0 = 只生成一次')
    g.add_argument('--steady_chunk', type=int, default=32)

    g = p.add_argument_group('正则与惩罚')
    g.add_argument('--task_rate_budget_reg', type=float, default=0.0,
                   help='Phase-specific E population upper-budget penalty; requires rate_reg=0, window=0')
    g.add_argument('--task_rate_caps', type=float, nargs=4, default=[10., 10., 10., 10.],
                   metavar=('FIX', 'STIM', 'DELAY', 'GO'), help='E rate upper budgets in Hz')
    g.add_argument('--memory_delay_ms', type=float, nargs='+', default=[],
                   help='Physical-ms delay choices, e.g. 200 600 1000 1400; random mode, shared within batch')
    g.add_argument('--noise_v_reg', type=float, default=0.0,
                   help='亚阈值稳态项权重：逐 E 神经元 relu(v_th - mean_v)^2，拉动静默神经元')
    g.add_argument('--noise_v_target_mv', type=float, default=-50.0,
                   help='亚阈值项的目标膜电位 (mV)，默认 v_th=-50')
    g.add_argument('--noise_rate_band_hz', type=float, nargs=2, default=None,
                   metavar=('LOW', 'HIGH'), help='E background band, e.g. 3 5; replaces E point target')
    g.add_argument('--noise_probe_burnin_ms', type=float, default=0.0,
                   help='Optional unscored adaptation from steady_pool; 0 reuses cached state directly')
    g.add_argument('--rate_reg', type=float, default=0.0)
    g.add_argument('--fr_homeo_reg', type=float, default=0.0, help='逐神经元 homeostatic 率正则权重 C_FR')
    g.add_argument('--fr_homeo_target_e_hz', type=float, default=25.0, help='homeostasis 目标 E 率')
    g.add_argument('--fr_homeo_lambda', type=float, default=0.45, help='homeostasis EMA 系数（每 task step）')
    g.add_argument('--fr_homeo_target_i_hz', type=float, default=None, help='I 群 homeostasis 目标率（Hz）；不给则只约束 E')
    g.add_argument('--struct_q_weight', type=float, default=0.0, help='结构 Q(W_ee) 梯度权重（相对 FR 梯度范数）')
    g.add_argument('--struct_q_cluster', default='', help='簇标签 json（含 labels）')
    g.add_argument('--background_only', action='store_true', help='把任务输入置零（纯噪声预训练用）')
    g.add_argument('--rate_target_hz', type=float, default=25.0)
    g.add_argument('--min_rate_hz', type=float, default=0.0, help='每单元最低发放率(Hz)；0=关闭')
    g.add_argument('--min_rate_reg', type=float, default=0.0, help='最低发放率 hinge 权重')
    g.add_argument('--min_rate_window_ms', type=float, default=200.0, help='窗口长度(ms)：每个窗口内每单元至少要活跃')
    g.add_argument('--task_loss_weight', type=float, default=1.0,
                   help='任务 loss 的权重；0 = 忽略任务，只训练发放率等正则')
    g.add_argument('--eprop', type=int, default=0, choices=[0, 1, 2],
                   help='0=BPTT；1=对称 eprop；2=eprop+i_feedback（triton 反向）')
    g.add_argument('--encoder_scale', type=float, default=1.0,
                   help='缩放 encoder 任务输入增益（乘 cfg.input_hz）')
    g.add_argument('--recurrent_scale', type=float, default=1.0,
                   help='缩放 E->E 循环权重（物理 g）')
    g.add_argument('--external_scale', type=float, default=1.0,
                   help='缩放外部输入电导 external_g（默认 1.0 = 600k 参数）')
    g.add_argument('--rate_recurrent', action='store_true',
                   help='读出 r 作为循环输入: I = W_in x + W_rec r（W_rec 可训练）')
    g.add_argument('--rate_rec_init', type=float, default=0.02)
    g.add_argument('--rate_rec_scale', type=float, default=1.0)
    g.add_argument('--no_ei', action='store_true',
                   help='无 E/I 分群：仅训练 E->E 循环（n_i 占位、I 相关全部切断）')
    g.add_argument('--freeze_io', action='store_true',
                   help='冻结 encoder/readout，只训练 raw_g_ee/ie/ei/ii 全部耦合')
    g.add_argument('--open_i_blocks', action='store_true',
                   help='train_edges=cross 时同时放开 raw_g_ie/ei/ii（簇内 E→E 仍冻结）')
    g.add_argument('--train_edges', default='all', choices=['all', 'cross'],
                   help='cross: 只训练跨 cluster 的 E->E 边（其余参数全部冻结）')
    g.add_argument('--struct_mod_reg', type=float, default=0.0,
                   help='结构模块度正则权重（-λ·Q_EE，最大化 G_EE 相对固定 cluster 的模块度）')
    g.add_argument('--cluster_json', default='',
                   help='cluster json（labels/unit_ids）；给出则启用结构模块度正则')
    g.add_argument('--steady_controller', action='store_true',
                   help='每次 probe 后按逐神经元稳态率乘性缩放输入权重（不走梯度）')
    g.add_argument('--steady_ctrl_gain', type=float, default=1.0)
    g.add_argument('--steady_ctrl_clip', type=float, nargs=2, default=[0.7, 1.4])
    g.add_argument('--noise_probe_ms', type=float, default=0.0,
                   help='Measured background-only duration in ms, after separate burn-in')
    g.add_argument('--noise_probe_every', type=int, default=20,
                   help='Probe interval (default 20); weights are NOT multiplied by the interval')
    g.add_argument('--noise_probe_batch', type=int, default=4,
                   help='噪声探针只用前多少个 trial（0=用满 batch；率是群体均值，2-4 足够）')
    g.add_argument('--noise_rate_target_hz', type=float, default=3.0, help='纯噪声稳态目标 E 率(Hz)')
    g.add_argument('--noise_rate_reg', type=float, default=0.0, help='纯噪声稳态 E 率偏离目标的权重')
    g.add_argument('--noise_rate_cap_i_hz', type=float, default=30.0,
                   help='Background I population upper budget in Hz; no lower target')
    g.add_argument('--noise_cap_reg_i', type=float, default=0.0,
                   help='Single-sided background I penalty weight; 0 disables it')
    g.add_argument('--noise_rate_target_i_hz', type=float, default=5.0, help='纯噪声稳态目标 I 率(Hz)')
    g.add_argument('--noise_rate_reg_i', type=float, default=None,
                   help='I weight: default off in E-band mode, otherwise inherits E weight')
    g.add_argument('--noise_rate_cap_hz', type=float, default=30.0, help='纯噪声稳态 E 率上限(Hz)')
    g.add_argument('--noise_cap_reg', type=float, default=0.0, help='纯噪声稳态 E 率上限 hinge 权重')
    g.add_argument('--max_rate_hz', type=float, default=0.0, help='每单元 E 率上限(Hz)；0=关闭')
    g.add_argument('--max_rate_reg', type=float, default=0.0, help='E 率上限 hinge 权重')
    g.add_argument('--max_mean_rate_hz', type=float, default=0.0, help='群体平均 E 率上限(Hz)；0=关闭')
    g.add_argument('--max_mean_rate_reg', type=float, default=0.0, help='平均率上限 hinge 权重')
    g.add_argument('--homeo_target_ratio', type=float, default=3.0, help='目标 r_I/r_E ✓')
    g.add_argument('--lya_mode', default='off', choices=['off', 'proj'], help='Lyapunov 临界性投影 ✓')
    g.add_argument('--mod_every', type=int, default=0, help='每多少步记录一次模块度（0=关 ✓）')
    g.add_argument('--mod_mode', default='both', choices=['both', 'struct', 'activity'],
                   help='模块度记录内容：both=活动度+结构（旧行为）；struct=只结构 Q（快）；activity=只活动度')
    g.add_argument('--ckpt_every', type=int, default=0, help='每多少步存一个 ckpt（0=关 ✓）')
    g.add_argument('--mod_k_max', type=int, default=40, help='Q 的 k 扫描上界（2..k_max）✓')
    g.add_argument('--mod_batch', type=int, default=32, help='Q 探针每个 rule 的 trial 数（=600k 口径 32）✓')
    g.add_argument('--lya_target', type=float, default=-0.001, help='目标 σ (1/ms)；≤0 ⇒ 不发散 ✓')
    g.add_argument('--lya_every', type=int, default=100, help='每多少步测一次 σ ✓')
    g.add_argument('--lya_max_step', type=float, default=0.02, help='单次最多收缩 2%% ✓')
    g.add_argument('--homeo_reg', type=float, default=0.0, help='E/I 平衡正则权重 ✓')
    g.add_argument('--ring_weight', type=float, default=1.0)
    g.add_argument('--angle_loss_weight', type=float, default=0.0)
    g.add_argument('--l1_h', type=float, default=0.0)
    g.add_argument('--l2_h', type=float, default=0.0)
    g = p.add_argument_group('输入改造（频率时钟 / 去 rule）')
    g.add_argument('--zero_rule', action='store_true', help='把 rule one-hot 输入维置零')
    g.add_argument('--period_clock', default='', help="每题期输入调制频率(Hz)，如 '5,10,20,25' 对应 fix,stim,delay,go")
    g.add_argument('--clock_depth', type=float, default=0.4, help='调制深度 A: x <- x*(1 + A*sin(2*pi*f*t))')
    g.add_argument('--cue_tone', default='',
                   help="按任务给一个微小正弦提示(Hz)，逗号列表，顺序与 --rule 一致；叠加在空闲输入维上")
    g.add_argument('--cue_depth', type=float, default=0.15, help='提示正弦幅度（相对输入尺度）')
    g.add_argument('--cue_dim', type=int, default=65, help='承载提示正弦的输入维（默认 65，即被置零的 rule 首维）')
    g.add_argument('--rule_tone', default='',
                   help="按任务定频的背景频率(Hz)，逗号列表，顺序与 --rule 一致。例: '10,5'")
    g.add_argument('--add_clock', action='store_true',
                   help='加性时期时钟：在独立输入维上叠加按时段变频的正弦（不改背景）')
    g.add_argument('--add_clock_dim', type=int, default=66, help='承载加性时期时钟的输入维')
    g.add_argument('--add_clock_amp', type=float, default=0.35, help='加性时期时钟幅度')
    g.add_argument('--anti_bit', action='store_true',
                   help='只在 rule 维首维写入全程恒定的 anti 标志（1=anti，0=pro）；不提供任何时期信息')
    g.add_argument('--anti_dim', type=int, default=65, help='anti 标志所在输入维')
    g.add_argument('--anti_amp', type=float, default=1.0, help='anti 标志幅度')
    g.add_argument('--period_onehot', action='store_true',
                   help='用 rule 维做"时期独热 + anti 标志"：65..70=fix/stim1/stim2/delay1/delay2/go, 71=anti')
    g.add_argument('--period_dim_start', type=int, default=65, help='时期独热起始维')
    g.add_argument('--period_amp', type=float, default=1.0, help='独热幅度')
    g.add_argument('--period_ramp_ms', type=float, default=60.0, help='时期独热的过渡时长(ms)，避免阶跃')
    g.add_argument('--bg_clock', action='store_true',
                   help='调制背景噪声强度（按时段频率），而不是乘在 x 上')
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
    g.add_argument('--poisson_hz', type=float, default=None,
                   help='覆盖 cfg.poisson_hz；设为 0 即训练时不加 Poisson 背景噪声')
    g.add_argument('--init_mode', choices=['none', 'gauss', 'uniform'], default='none',
                   help='载入后对 raw_g 施加扰动；uniform 与 gauss 同方差')
    g.add_argument('--init_sigma', type=float, default=0.2)
    g.add_argument('--task_bias', default='', help='按任务加权采样，如 dmsnogo=3.0,dm2=2.0')
    g.add_argument('--urn', action='store_true', help='用 Urn Model with Triggering 采样任务')
    g.add_argument('--urn_rho', type=float, default=10.0)
    g.add_argument('--urn_boost', default='contextdelaydm2=8,multidelaydm=4,dmsnogo=4')
    g.add_argument('--seq_blocks', default='',
                   help='顺序学习任务块，块内交错、块间顺序，如 "fdgo,reactgo|dm1,dm2"；非空则覆盖 --steps')
    g.add_argument('--trials_per_task', type=int, default=100000,
                   help='顺序学习中每个任务的 trial 数（官方 sequential 为 400000）')
    g.add_argument('--intsyn_c', type=float, default=0.0,
                   help='突触智能正则强度 c（0=关闭；官方 1.0）')
    g.add_argument('--intsyn_ksi', type=float, default=0.01,
                   help='突触智能阻尼 ξ（官方 0.01）')
    g.add_argument('--easy_task', action='store_true',
                   help='DM/DlyDM 的刺激一致性 ×10（官方 sequential 训练设定）')
    g.add_argument('--resume', help='本地训练 ckpt')
    g.add_argument('--out', default=str(Path(__file__).parent / 'runs' / 'fdgo_independent'))
    return p


if __name__ == '__main__':
    train(build_parser().parse_args())
