"""三分解：把训练梯度拆成 Cov 伪信用 / 曲率 / 均值场三部分。

同一 trial 采 K 次噪声实现（保持 poisson 工作点），记每步：
    δ_k(t) = 2(pred_k - y)mask²/N · pred(1-pred)     （逐实现）
    e_k(t) = 资格迹（window 平均）
三个估计量（γ=1，忽略 FR）：
    g_std = mean_k Σ_t δ_k(t) ⊗ e_k(t)          # 训练实际用的
    g_V1  = Σ_t δ(ȳ_t) ⊗ ē_t                    # K-average（δ 由平均率算）
    g_V2  = Σ_t mean_k δ_k(t) ⊗ ē_t             # 乘积均值（E[δ]·E[e]）
分解：
    Cov 伪信用  Δcov  = g_std - g_V2
    曲率项      Δcurv = g_V1 - g_V2
    剩余（均值场）= g_V2 本身（无噪声反事实无法在此测得）

用法: python -m eprop.credit_split --run_dir <cfg> [--rule delaydm1] [--k 8] [--ckpt ...]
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


def _delta(net, pred, y_t, mask_t, y_numel):
    return (2 * (pred - y_t) * mask_t.square() / y_numel) * pred * (1 - pred)


def _learning(net, delta):
    gs = net.couplings()
    le = delta @ net.readout.weight
    li = -(le @ gs[2]) * float(getattr(net, '_i_grad_scale', 0.03))
    return torch.cat((le, li), dim=-1)


def _make_sums(net, x):
    c = net.cfg
    return [x.new_zeros(c.n_e + c.n_i, k) for k in (c.n_e, c.n_i, c.n_input + 1)]


def _inject(net, sums):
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
        print('[credit_split] 加载 ckpt:', args.ckpt, 'step', ck.get('step'))
    h = task_hp(args.seed + 100)
    h['rng'] = np.random.RandomState(args.seed + 100)
    trial, x, y, mask = make_batch(args.rule, h, args.batch, device)
    imask = mask.reshape_as(y)
    opts = EpropOptions(eprop_gamma=1.0, i_feedback=True,
                        i_grad_scale=float(getattr(net, '_i_grad_scale', 0.03)),
                        readout_mode=mode)

    collects = []
    for k in range(args.k):
        net.zero_grad(set_to_none=True)
        coll = {}
        eprop_gradients(net, x, y, mask,
                        torch.Generator(device=device).manual_seed(args.seed + 1000 + k),
                        options=opts, collect=coll)
        collects.append(coll)

    # γ=1：直接按 task step 累加
    sums_std, sums_v1, sums_v2 = (_make_sums(net, x) for _ in range(3))
    for t in range(len(x)):
        y_t, m_t = y[t], imask[t]
        feats = torch.stack([cl['feature'][t] for cl in collects], 0)     # [K,B,ne]
        preds = torch.stack([cl['pred'][t] for cl in collects], 0)       # [K,B,out]
        eligs = [torch.stack([cl['elig'][t][fam] for cl in collects], 0) for fam in range(3)]
        deltas = torch.stack([_delta(net, preds[k], y_t, m_t, y.numel())
                              for k in range(args.k)], 0)               # [K,B,out]
        feat_bar = feats.mean(0)
        pred_bar = net.readout(feat_bar).sigmoid()
        d_bar = _delta(net, pred_bar, y_t, m_t, y.numel())
        d_mean = deltas.mean(0)
        ei_bar = [e.mean(0) for e in eligs]
        L_std = [_learning(net, deltas[k]) for k in range(args.k)]
        L_v1 = _learning(net, d_bar)
        L_v2 = _learning(net, d_mean)
        for fam in range(3):
            for k in range(args.k):
                sums_std[fam].add_(torch.einsum('bj,bji->ji', L_std[k], eligs[fam][k]))
            sums_v1[fam].add_(torch.einsum('bj,bji->ji', L_v1, ei_bar[fam]))
            sums_v2[fam].add_(torch.einsum('bj,bji->ji', L_v2, ei_bar[fam]))

    for fam in range(3):                    # g_std = mean_k
        sums_std[fam].mul_(1.0 / args.k)
    g_std = _inject(net, sums_std)
    g_v1 = _inject(net, sums_v1)
    g_v2 = _inject(net, sums_v2)

    cov = g_std - g_v2
    curv = g_v1 - g_v2
    print('[credit_split] rule=%s K=%d batch=%d poisson=%.1f mode=%s'
          % (args.rule, args.k, args.batch, cfg.poisson_hz, mode))
    print('  ‖g_std‖ %.3e | ‖g_V1‖ %.3e | ‖g_V2‖ %.3e' % (g_std.norm(), g_v1.norm(), g_v2.norm()))
    print('  cos(g_std,g_V2) %.4f | cos(g_V1,g_V2) %.4f | cos(g_std,g_V1) %.4f'
          % (_cos(g_std, g_v2), _cos(g_v1, g_v2), _cos(g_std, g_v1)))
    print('  Δcov  = ‖g_std-g_V2‖/‖g_std‖ = %6.2f%%' % (100 * float(cov.norm() / g_std.norm())))
    print('  Δcurv = ‖g_V1-g_V2‖/‖g_std‖  = %6.2f%%' % (100 * float(curv.norm() / g_std.norm())))
    print('  （剩余 = V2 的均值场项，需要无噪声反事实才能测）')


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
