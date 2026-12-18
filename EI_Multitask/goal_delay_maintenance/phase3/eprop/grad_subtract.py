"""方案 C 探针：梯度差分（g_task ≈ g_full − g_noise）是否更接近"期望率梯度"。

定义（同一 trial、同一目标、同一权重）：
    g_full  = mean_ξ g(W; x, ξ)                  # 任务输入 + 背景噪声
    g_noise = mean_ξ g(W; x=0, ξ)                # 无任务输入、只有背景噪声
    g_sub   = g_full − g_noise                   # 方案 C
参考（期望率目标的真实梯度，来自 K-average 定义）：
    g_den   = Σ_t L̄_t ē_t，L̄ 由噪声平均特征 r̄ 算出，ē 为 K 次资格迹平均

比较 ||g_sub − g_den|| 与 ||g_full − g_den||（越小说明减掉了噪声信用）；
同时报告 cos(g_sub, g_FR)（silencing 方向）与 cos(g_full, g_FR)。

用法: python -m eprop.grad_subtract --run_dir <cfg> [--rule delaydm1] [--k 8]
"""
import argparse

import numpy as np
import torch

from toolkit.training import task_hp
from . import TAGS
from .hemostasis import FiringRateHomeostasis
from .learning import EpropOptions, eprop_gradients, inject_family_grads
from .models import build_models, load_config
from .tasks import make_batch

BLOCKS = TAGS + ('enc_w',)


def _flat(p):
    return torch.zeros_like(p).flatten() if p.grad is None else \
        p.grad.detach().flatten().clone()


def _vec(net):
    vals = [_flat(getattr(net, 'raw_g_' + t)) for t in TAGS]
    vals.append(_flat(net.encoder.weight))
    return torch.cat(vals)


def _offsets(net):
    off, cur = {}, 0
    for t in TAGS:
        n = getattr(net, 'raw_g_' + t).numel()
        off[t] = (cur, cur + n)
        cur += n
    off['enc_w'] = (cur, cur + net.encoder.weight.numel())
    return off


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm().clamp_min(1e-30) * b.norm().clamp_min(1e-30)))


def _run_realizations(net, x, y, mask, opts, k, seed0):
    grads, collects = [], []
    for i in range(k):
        net.zero_grad(set_to_none=True)
        coll = {}
        eprop_gradients(net, x, y, mask,
                        torch.Generator(device=x.device).manual_seed(seed0 + i),
                        options=opts, collect=coll)
        grads.append(_vec(net))
        collects.append(coll)
    return torch.stack(grads).mean(0), collects


def _expected_rate_grad(net, x, y, mask, collects, k_sizes):
    """g_den：噪声平均特征 + 平均资格迹 的梯度。"""
    c = net.cfg
    imask = mask.reshape_as(y)
    gs = net.couplings()
    i_scale = float(getattr(net, '_i_grad_scale', 0.03))
    sums = [x.new_zeros(c.n_e + c.n_i, k) for k in k_sizes]
    for t in range(len(x)):
        feat_bar = torch.stack([cl['feature'][t] for cl in collects], 0).mean(0)
        pred_bar = net.readout(feat_bar).sigmoid()
        delta = (2 * (pred_bar - y[t]) * imask[t].square() / y.numel()
                 * pred_bar * (1 - pred_bar))
        learning = torch.cat((delta @ net.readout.weight,
                              -(delta @ net.readout.weight @ gs[2]) * i_scale), dim=-1)
        for fam in range(3):
            e_bar = torch.stack([cl['elig'][t][fam] for cl in collects], 0).mean(0)
            sums[fam].add_(torch.einsum('bj,bji->ji', learning, e_bar))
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
        print('[grad_subtract] 加载 ckpt:', args.ckpt, 'step', ck.get('step'))
    h = task_hp(args.seed + 100)
    h['rng'] = np.random.RandomState(args.seed + 100)
    trial, x, y, mask = make_batch(args.rule, h, args.batch, device)
    opts = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=0.03,
                        readout_mode=mode)
    off = _offsets(net)
    k_sizes = (cfg.n_e, cfg.n_i, cfg.n_input + 1)

    g_full, coll_full = _run_realizations(net, x, y, mask, opts, args.k, args.seed + 1000)
    g_noise, _ = _run_realizations(net, torch.zeros_like(x), y, mask, opts,
                                   args.k, args.seed + 3000)
    g_sub = g_full - g_noise
    g_den = _expected_rate_grad(net, x, y, mask, coll_full, k_sizes)

    # FR 方向（silencing）
    fr = FiringRateHomeostasis(cfg.n_e, cfg.n_i, target_e_hz=10.0, lambda_f=0.98,
                               only_e=True, grad_weight=1.0)
    net.zero_grad(set_to_none=True)
    opts_fr = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=0.03,
                           fr=fr, fr_penalty_weight=0.0, readout_mode=mode)
    eprop_gradients(net, x, y, mask,
                    torch.Generator(device=device).manual_seed(args.seed + 1000),
                    options=opts_fr)
    g_fr = _vec(net) - g_full

    print('[grad_subtract] rule=%s K=%d batch=%d poisson=%.1f mode=%s'
          % (args.rule, args.k, args.batch, cfg.poisson_hz, mode))
    print('  ‖g_full‖ %.3e | ‖g_noise‖ %.3e | ‖g_sub‖ %.3e | cos(g_full,g_noise) %+.3f'
          % (g_full.norm(), g_noise.norm(), g_sub.norm(), _cos(g_full, g_noise)))
    print('  %-28s | %-10s | %-10s' % ('与期望率梯度 g_den 比较', 'g_full', 'g_sub(C)'))
    print('  %-28s | %-10.3f | %-10.3f' % ('cos(·, g_den)',
                                           _cos(g_full, g_den), _cos(g_sub, g_den)))
    print('  %-28s | %-10.3e | %-10.3e' % ('‖· − g_den‖ / ‖g_den‖',
                                           (g_full - g_den).norm() / g_den.norm(),
                                           (g_sub - g_den).norm() / g_den.norm()))
    print('  %-28s | %-10.3f | %-10.3f' % ('cos(·, g_FR 降率方向)',
                                           _cos(g_full, g_fr), _cos(g_sub, g_fr)))
    print('  %-6s | %-9s | %-9s | %-9s | %-9s'
          % ('block', '‖g_full‖', '‖g_noise‖', '‖g_sub‖', '噪声占比'))
    for b in BLOCKS:
        i, j = off[b]
        a, n = g_full[i:j], g_noise[i:j]
        print('  %-6s | %-9.2e | %-9.2e | %-9.2e | %6.1f%%'
              % (b, a.norm(), n.norm(), (a - n).norm(), 100 * float(n.norm() / a.norm())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--rule', default='delaydm1')
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ckpt', default='')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
