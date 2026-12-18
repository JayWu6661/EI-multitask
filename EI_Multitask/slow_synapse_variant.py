# -*- coding: utf-8 -*-
"""慢突触变体 / SLOW-SYNAPSE VARIANT -- 完全外接，不改动源模型文件。

改动只有三个时间常数（通过 config 注入，源模型代码一行不改）：

    源模型 (independent_ei_network.py:29-31)      本变体
    tau_de = 2.0  ms                             tau_de = 100.0 ms
    tau_di = 9.0  ms                             tau_di = 100.0 ms
    tau_r  = 0.5  ms                             tau_r  ~= 0  (见下)

为什么 tau_r 设成极小就等于"删掉它"：
    a_r = exp(-dt/tau_r)，dt = 0.2 ms
    tau_r = 1e-3 ms  =>  a_r = exp(-200) ~ 4e-88 ~ 0
    于是  ge = a_r*ge + (1-a_r)*xe/tau_de  ->  ge = xe/tau_de
    即 exactly 去掉了那一级低通，无需改方程。

为什么这样最有价值：
    1) 源模型完全不动（这个文件是唯一的新增物）。
    2) tau_* 只是派生量（a_de/a_di/a_r 由 cfg 算出，见 ei_network.py:140-142），
       四个耦合矩阵的形状与含义不变 => 已训练好的权重可以直接 load 进来。
    3) triton 内核从 cfg 读 DE/DI/R（ei_independent_triton.py:195-196），
       所以 --strategy triton 同样适用，不必换后端。

注意（必须知道，否则会误读结果）：
    源模型 xe 的方程是  xe = a_de*xe + de + external
    外部刺激是加在 tau_de 滤波***之前***的，所以把 tau_de 拉长到 100 ms
    也会把感觉输入本身变慢（不只是循环记忆）。这是这个变体的固有副作用。
"""
import argparse, dataclasses, math, sys
from pathlib import Path

ROOT = Path(r'E:\multitask')
sys.path.insert(0, str(ROOT / 'EI_SRNN'))
sys.path.insert(0, str(ROOT / 'pytorch'))
sys.path.insert(0, str(ROOT / 'EI_Multitask'))
import torch
sys.modules.pop('ei_network', None)            # several models share this name
from independent_ei_network import IndependentEIConfig, IndependentEINetwork

SLOW = dict(tau_de=100.0, tau_di=100.0, tau_r=1e-3)     # 变体
BASE = dict(tau_de=2.0,   tau_di=9.0,   tau_r=0.5)      # 源模型初值


def _filtered(d, cls):
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in d.items() if k in names}


def make_cfg(ckpt=None, slow=True, **overrides):
    """从 checkpoint 的 config 造一个变体 config；没有 ckpt 就用默认 class。"""
    cls = IndependentEIConfig
    values = {}
    if ckpt:
        raw = torch.load(ckpt, map_location='cpu', weights_only=False)['config']
        values = _filtered(raw, cls)
    values.update(overrides)
    values.update(SLOW if slow else BASE)
    return cls(**values), cls


def build(ckpt=None, slow=True, device='cuda', **overrides):
    cfg, cls = make_cfg(ckpt, slow=slow, **overrides)
    model = IndependentEINetwork(cfg).to(device).eval()
    if ckpt:
        sd = torch.load(ckpt, map_location='cpu', weights_only=False)['model']
        model.load_state_dict(sd)          # tau 是派生量 => 权重原样可用
    return model, cfg


def report(model, cfg, tag):
    c = model.cfg
    print('--- %s ---' % tag)
    print('  tau_de %7.3f ms   tau_di %7.3f ms   tau_r %9.5f ms   dt %.3f ms'
          % (c.tau_de, c.tau_di, c.tau_r, c.dt))
    print('  a_de %.6f   a_di %.6f   a_r %.3e%s'
          % (model.a_de, model.a_di, model.a_r,
             '   <= a_r~0 即 tau_r 那一级已消失' if model.a_r < 1e-6 else ''))
    print('  读出 features() = state[9]，tau_rate %.1f ms（这一步本来就已经是慢的）' % c.tau_rate)
    print('  单指数时间常数 tau_de %.1f ms  =>  10%%-90%% 上升时间 %.1f ms'
          % (c.tau_de, c.tau_de * math.log(9)))
    return model


def step_response(model, cfg, device='cuda'):
    """喂一个瞬时突触输入，看 ge 的响应，验证'慢'确实生效。"""
    c = model.cfg
    n_e, n_i = c.n_e, c.n_i
    st = model.initial_state(1)
    st = tuple(x.to(device) for x in st)
    gs = tuple(g.to(device) for g in model.couplings())
    n_syn = n_e + n_i
    ext = torch.zeros(1, n_syn, device=device)
    dt = c.dt
    n = max(int(400.0 / dt), 1)                     # 400 ms
    peak, t_peak, g_ge = 0.0, 0.0, []
    with torch.no_grad():
        for k in range(n):
            if k == 0:
                ext[:, :n_e] = 1.0                  # 一次性突触输入
            else:
                ext.zero_()
            st = model.step(st, ext, gs)
            g = float(st[3][:, :n_e].mean())
            g_ge.append(g)
            if g > peak:
                peak, t_peak = g, k * dt
    half = next((k * dt for k, g in enumerate(g_ge) if g <= peak / 2), float('nan'))
    e1 = next((k * dt for k, g in enumerate(g_ge) if g <= peak / math.e), float('nan'))
    print('  脉冲响应: ge 峰值 %.6f 在 %.2f ms 达到（上升是瞬时的，见下），'
          '衰减到一半 %.2f ms，衰减到 1/e %.2f ms' % (peak, t_peak, half, e1))
    print('  说明: xe = a_de*xe + de + external，输入加在滤波***之后***，'
          '所以上升瞬时、只有衰减时间常数 = tau_de = %.1f ms' % c.tau_de)
    return g_ge


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ckpt', default=str(ROOT / 'EI_Multitask' / 'runs' / 'independent_r_best' / 'latest.pt'),
                    help='已训练权重（可选）；tau 是派生量，权重可直接套用')
    ap.add_argument('--no-slow', action='store_true', help='回到源模型的 tau，作为对照')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() or a.device == 'cpu' else 'cpu'
    ck = a.ckpt if Path(a.ckpt).exists() else None
    print('checkpoint: %s' % (ck or '(none -> 未训练模型)'))
    m, cfg = build(ck, slow=not a.no_slow, device=dev)
    report(m, cfg, '未训练的慢突触变体' if a.no_slow is False else '源 tau 对照')
    step_response(m, cfg, dev)
    # 前向冒烟
    x = torch.zeros(3, 4, cfg.n_input, device=dev)
    with torch.no_grad():
        y, _ = m(x, strategy='eager', return_state=True)
    print('  前向冒烟: 输出 %s  有限 %s' % (tuple(y.shape), bool(torch.isfinite(y).all())))


if __name__ == '__main__':
    main()
