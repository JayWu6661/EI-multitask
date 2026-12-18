"""诊断：任务梯度里是否含"压噪声驱动发放"的成分（silencing pressure）。

无需构造 ∂r/∂W：直接用 FR 的精确梯度 g_FR（方向 = 降率方向）作为参照。
    g_FR = g(FR 开) - g(FR 关)
    cos(g_task, g_FR) > 0  → 任务梯度与"降率"同向（silencing 压力）
    cos(g_task, g_FR) < 0  → 任务梯度倾向于升率（编码信号）
比较背景噪声开/关条件下的 cos，量化噪声是否额外引入 silencing。

用法: python -m eprop.noise_effect --run_dir <cfg> [--rule delaydm1] [--trials 8]
"""
import argparse

import numpy as np
import torch

from toolkit.training import task_hp
from . import TAGS
from .hemostasis import FiringRateHomeostasis
from .learning import EpropOptions, eprop_gradients
from .models import build_models, load_config
from .tasks import make_batch


def _flat(param):
    if param.grad is None:
        return torch.zeros_like(param).flatten()
    return param.grad.detach().flatten().clone()


def _vec(net, include_dec=False):
    vals = [_flat(getattr(net, 'raw_g_' + t)) for t in TAGS]
    vals += [_flat(net.encoder.weight)]
    if include_dec:
        vals += [_flat(net.readout.weight)]
    return torch.cat(vals)


def _grad(net, x, y, mask, seed, with_fr):
    net.zero_grad(set_to_none=True)
    fr = None
    if with_fr:
        fr = FiringRateHomeostasis(net.cfg.n_e, net.cfg.n_i, target_e_hz=10.0,
                                   lambda_f=0.98, only_e=True, grad_weight=1.0)
    opts = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=0.03,
                        fr=fr, fr_penalty_weight=0.0, readout_mode='count')
    eprop_gradients(net, x, y, mask,
                    torch.Generator(device=x.device).manual_seed(seed), options=opts)
    return _vec(net)


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm().clamp_min(1e-30) * b.norm().clamp_min(1e-30)))


def _mean_over_trials(fn, trials):
    vecs = [fn(k) for k in range(trials)]
    return torch.stack(vecs).mean(0)


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = load_config(args.run_dir)
    h = task_hp(args.seed + 100)
    h['rng'] = np.random.RandomState(args.seed + 100)
    trial, x, y, mask = make_batch(args.rule, h, args.batch, device)
    print('[noise_effect] rule=%s batch=%d trials=%d' % (args.rule, args.batch, args.trials))
    print('%-10s | %-12s | %-12s | %-22s' % ('poisson', '|g_task|', '|g_FR|', 'cos(g_task, g_FR)'))
    rows = []
    for poisson in (5.6, 0.0):
        cfg.poisson_hz = poisson
        net = build_models(cfg, args.seed, device)['eprop_i_feedback']
        g_task = _mean_over_trials(
            lambda k: _grad(net, x, y, mask, args.seed + 1000 + k, False), args.trials)
        g_fr_on = _mean_over_trials(
            lambda k: _grad(net, x, y, mask, args.seed + 1000 + k, True), args.trials)
        g_fr = g_fr_on - g_task
        # 排除 decoder 权重（率方向在其上恒为 0，会稀释余弦）
        n_raw = sum(getattr(net, 'raw_g_' + t).numel() for t in TAGS) + net.encoder.weight.numel()
        g_task_r, g_fr_r = g_task[:n_raw], g_fr[:n_raw]
        c = _cos(g_task_r, g_fr_r)
        rows.append((poisson, float(g_task.norm()), float(g_fr.norm()), c))
        print('%-10.1f | %-12.3e | %-12.3e | %+.4f  %s'
              % (poisson, float(g_task.norm()), float(g_fr.norm()), c,
                 '（压率）' if c > 0 else '（升率）'))
    print('\n解读：cos>0 = 任务梯度与 FR 的降率方向同向（silencing 压力）；'
          'cos<0 = 任务梯度倾向于升率（编码信号）。')
    print('噪声开 vs 关 的 Δcos = %.4f' % (rows[0][3] - rows[1][3]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--rule', default='delaydm1')
    ap.add_argument('--trials', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    run(ap.parse_args())


if __name__ == '__main__':
    main()
