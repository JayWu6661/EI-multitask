"""测量噪声对信用的污染占比（Cov 项）。

同一 trial/输入下采 K 次独立噪声实现（poisson 保持模型工作点）：
    g_std = mean_k g(ξ_k)                                   # 训练实际用的梯度
    g_den = Σ_t L̄_t · ē_t                                    # 噪声平均后的"干净"梯度
            L̄ 由噪声平均特征 r̄ 算出，ē = mean_k(资格迹)
    Δg = g_std − g_den                                      # Cov(L,e) 等噪声污染

输出：‖Δg‖/‖g_std‖、cos(g_std,g_den)，以及各块（raw_g + encoder）的占比。

用法: python -m eprop.noise_credit --run_dir <cfg> [--rule delaydm1] [--k 8] [--batch 2]
"""
import argparse

import numpy as np
import torch

from toolkit.training import task_hp
from . import TAGS
from .learning import EpropOptions, eprop_gradients, inject_family_grads
from .models import build_models, load_config
from .tasks import make_batch

BLOCKS = TAGS + ('enc_w',)


def _flat(param):
    if param.grad is None:
        return torch.zeros_like(param).flatten()
    return param.grad.detach().flatten().clone()


def _vec(net):
    vals = [_flat(getattr(net, 'raw_g_' + t)) for t in TAGS]
    vals.append(_flat(net.encoder.weight))
    return torch.cat(vals)


def _block_offsets(net):
    off, cur = {}, 0
    for t in TAGS:
        n = getattr(net, 'raw_g_' + t).numel()
        off[t] = (cur, cur + n)
        cur += n
    n = net.encoder.weight.numel()
    off['enc_w'] = (cur, cur + n)
    return off


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm().clamp_min(1e-30) * b.norm().clamp_min(1e-30)))


def _sums_from_denoised(net, x, y, mask, collects, k_sizes):
    """由 K 次实现的特征/资格迹构造去噪梯度（γ=1，无 FR）。"""
    c = net.cfg
    imask = mask.reshape_as(y)
    n_steps = len(x)
    gs = net.couplings()
    i_scale = float(getattr(net, '_i_grad_scale', 0.03))
    for_scale = i_scale
    sums = [x.new_zeros(c.n_e + c.n_i, k) for k in k_sizes]
    for t in range(n_steps):
        feat_bar = torch.stack([cl['feature'][t] for cl in collects], 0).mean(0)
        pred_bar = net.readout(feat_bar).sigmoid()
        error = 2 * (pred_bar - y[t]) * imask[t].square() / y.numel()
        delta = error * pred_bar * (1 - pred_bar)
        learning_e = delta @ net.readout.weight
        learning_i = -(learning_e @ gs[2]) * for_scale
        learning = torch.cat((learning_e, learning_i), dim=-1)
        for fam in range(3):
            elig_bar = torch.stack([cl['elig'][t][fam] for cl in collects], 0).mean(0)
            sums[fam].add_(torch.einsum('bj,bji->ji', learning, elig_bar))
    inject_family_grads(net, sums)


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = load_config(args.run_dir)          # 保持 config 的 poisson（工作点不变）
    net = build_models(cfg, args.seed, device)['eprop_i_feedback']
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        net.load_state_dict(ck['model'], strict=False)
        print('[noise_credit] 加载 ckpt:', args.ckpt, 'step', ck.get('step'))
    h = task_hp(args.seed + 100)
    h['rng'] = np.random.RandomState(args.seed + 100)
    trial, x, y, mask = make_batch(args.rule, h, args.batch, device)
    mode = 'count' if getattr(cfg, 'rate_count', False) else 'ema'
    opts = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=0.03,
                        readout_mode=mode)
    off = _block_offsets(net)
    baseline = None
    if args.baseline:
        x0 = torch.zeros_like(x)
        bsum = None
        for k in range(args.baseline_k):
            coll = {}
            net.zero_grad(set_to_none=True)
            eprop_gradients(net, x0, y, mask,
                            torch.Generator(device=device).manual_seed(args.seed + 9000 + k),
                            options=opts, collect=coll)
            f = torch.stack(coll['feature'], 0).mean(0)          # [B, ne]
            bsum = f if bsum is None else bsum + f
        baseline = (bsum / args.baseline_k).detach()
        print('[noise_credit] 基线 b: |mean| %.4f | shape %s'
              % (float(baseline.abs().mean()), tuple(baseline.shape)))
        opts.feature_baseline = baseline

    grads, collects = [], []
    for k in range(args.k):
        net.zero_grad(set_to_none=True)
        coll = {}
        eprop_gradients(net, x, y, mask,
                        torch.Generator(device=device).manual_seed(args.seed + 1000 + k),
                        options=opts, collect=coll)
        grads.append(_vec(net))
        collects.append(coll)
    g_std = torch.stack(grads).mean(0)

    net.zero_grad(set_to_none=True)
    _sums_from_denoised(net, x, y, mask, collects,
                        (cfg.n_e, cfg.n_i, cfg.n_input + 1))
    g_den = _vec(net)

    dg = g_std - g_den
    print('[noise_credit] rule=%s K=%d batch=%d poisson=%.1f mode=%s baseline=%s'
          % (args.rule, args.k, args.batch, cfg.poisson_hz, mode, bool(args.baseline)))
    print('  ‖g_std‖ %.3e | ‖g_den‖ %.3e | ‖Δg‖ %.3e | ‖Δg‖/‖g_std‖ = %.2f%% | cos = %.4f'
          % (g_std.norm(), g_den.norm(), dg.norm(),
             100 * float(dg.norm() / g_std.norm()), _cos(g_std, g_den)))
    print('  %-6s | %-10s | %-10s | %-10s | %-8s' % ('block', '‖g_std‖', '‖g_den‖', '‖Δg‖', 'Δ占比'))
    for b in BLOCKS:
        i, j = off[b]
        a, d = g_std[i:j], dg[i:j]
        print('  %-6s | %-10.3e | %-10.3e | %-10.3e | %6.2f%%'
              % (b, a.norm(), g_den[i:j].norm(), d.norm(),
                 100 * float(d.norm() / a.norm())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--rule', default='delaydm1')
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--baseline', action='store_true', help='方案 B：读出前减去噪声自发率基线')
    ap.add_argument('--baseline_k', type=int, default=4)
    run(ap.parse_args())


if __name__ == '__main__':
    main()
