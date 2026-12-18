"""检查：paired 减基线时，"被 detach 掉的 ∂b/∂W 项"（用 x=0 资格迹乘同一个 δ）有多大。

对每个噪声实现：
    e_task  : 任务态资格迹（训练实际用的）
    e_base  : x=0、同噪声种子下的资格迹（∂b/∂W 的代理）
    δ̃       : 由 centered r = r - b 算出的学习信号
    g_task = Σ_t δ̃_t e_task(t)         # = 训练用的梯度
    g_b    = Σ_t δ̃_t e_base(t)         # 被 detach 掉的那一项（精确梯度应为 g_task - g_b）
输出 ‖g_b‖/‖g_task‖、cos(g_b, g_task)、cos(g_task-g_b, g_task)。

用法: python -m eprop.paired_trace_check --run_dir <cfg> [--rule delaydm1] [--k 8]
"""
import argparse

import numpy as np
import torch

from toolkit.training import task_hp
from . import TAGS
from .learning import EpropOptions, eprop_gradients, inject_family_grads
from .models import build_models, load_config
from .tasks import make_batch


def _flat(p):
    return torch.zeros_like(p).flatten() if p.grad is None else \
        p.grad.detach().flatten().clone()


def _vec(net):
    return torch.cat([_flat(getattr(net, 'raw_g_' + t)) for t in TAGS]
                     + [_flat(net.encoder.weight)])


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm().clamp_min(1e-30) * b.norm().clamp_min(1e-30)))


def _learn(net, delta):
    gs = net.couplings()
    iscale = float(getattr(net, '_i_grad_scale', 0.03))
    le = delta @ net.readout.weight
    return torch.cat((le, -(le @ gs[2]) * iscale), dim=-1)


def _accum(net, coll, y, mask, x, elig=None):
    c = net.cfg
    imask = mask.reshape_as(y)
    sums = [x.new_zeros(c.n_e + c.n_i, k) for k in (c.n_e, c.n_i, c.n_input + 1)]
    for t in range(len(x)):
        feat = coll['feature'][t]              # 已减基线（paired 模式）
        pred = net.readout(feat).sigmoid()
        delta = (2 * (pred - y[t]) * imask[t].square() / y.numel()) * pred * (1 - pred)
        L = _learn(net, delta)
        e = (elig if elig is not None else coll)['elig'][t]
        for fam in range(3):
            sums[fam].add_(torch.einsum('bj,bji->ji', L, e[fam]))
    net.zero_grad(set_to_none=True)
    inject_family_grads(net, sums)
    return _vec(net)


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = load_config(args.run_dir)
    mode = 'count' if getattr(cfg, 'rate_count', False) else 'ema'
    net = build_models(cfg, args.seed, device)['eprop_i_feedback']
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        net.load_state_dict(ck['model'], strict=False)
        print('[trace_check] 加载 ckpt:', args.ckpt, 'step', ck.get('step'))
    h = task_hp(args.seed + 100)
    h['rng'] = np.random.RandomState(args.seed + 100)
    trial, x, y, mask = make_batch(args.rule, h, args.batch, device)

    sums_task, sums_b = [], []
    g_task_all, g_b_all = [], []
    for k in range(args.k):
        seed = args.seed + 1000 + k
        ctask = {}
        o_task = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=0.03,
                              readout_mode=mode, paired_baseline=True,
                              generator_seed=seed)
        net.zero_grad(set_to_none=True)
        _, _ = eprop_gradients(net, x, y, mask,
                               torch.Generator(device=device).manual_seed(seed),
                               options=o_task, collect=ctask)
        gt = _vec(net)                          # eprop 自己算的（= g_task 的对照）
        # x=0 的资格迹
        cbase = {}
        o_base = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=0.03,
                              readout_mode=mode)
        net.zero_grad(set_to_none=True)
        eprop_gradients(net, torch.zeros_like(x), y, mask,
                        torch.Generator(device=device).manual_seed(seed),
                        options=o_base, collect=cbase)
        g_task_manual = _accum(net, ctask, y, mask, x)             # 用 task 资格迹重算
        g_b = _accum(net, ctask, y, mask, x, elig=cbase)           # 用 x=0 资格迹
        g_task_all.append(g_task_manual)
        g_b_all.append(g_b)
        if k == 0:
            print('[检查] eprop 原生梯度 vs 手算(centered)差：%.2e'
                  % float((gt - g_task_manual).norm() / gt.norm().clamp_min(1e-30)))

    G = torch.stack(g_task_all).mean(0)
    B = torch.stack(g_b_all).mean(0)
    print('[trace_check] rule=%s K=%d batch=%d poisson=%.1f mode=%s'
          % (args.rule, args.k, args.batch, cfg.poisson_hz, mode))
    print('  ‖g_task(centered, e_task)‖ = %.3e' % G.norm())
    print('  ‖g_b (centered δ · e_{x=0})‖ = %.3e' % B.norm())
    print('  ‖g_b‖/‖g_task‖ = %.2f%%' % (100 * float(B.norm() / G.norm())))
    print('  cos(g_b, g_task) = %+.4f' % _cos(B, G))
    print('  精确梯度应为 g_task − g_b：‖g_task−g_b‖/‖g_task‖ = %.2f%%'
          % (100 * float((G - B).norm() / G.norm())))
    print('  cos(g_task−g_b, g_task) = %+.4f' % _cos(G - B, G))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--rule', default='delaydm1')
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ckpt', default='')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
