"""方案 B 探针：基线中心化读出（r - b，b = 无任务输入时的噪声自发率）是否让任务 loss 更干净。

对固定 trial 采 K 次噪声实现，收集每 task step 的计数率特征 r_k(t)；
另用 x=0（无任务输入、背景噪声不变）采 K' 次，得到 b = mean_{k',t} r^{(x=0)}（detach）。
比较三种读出的 loss 分解：
    raw      : ℓ(σ(W r_k))
    centered : ℓ(σ(W (r_k - b)))
    kavg     : ℓ(σ(W mean_k r_k))          # 期望率参考
指标（逐 trial）：
    mean loss、within-trial noise std（跨 K 的实现波动）、across-trial std（任务差异）、
    SNR = across^2 / within^2（越大说明任务信号相对噪声越干净）。

用法: python -m eprop.baseline_probe --run_dir <cfg> [--rule delaydm1] [--k 8] [--ckpt ...]
"""
import argparse

import numpy as np
import torch

from toolkit.training import task_hp, masked_loss
from .learning import EpropOptions, eprop_gradients
from .models import build_models, load_config
from .tasks import make_batch


def _features(net, x, y, mask, seed, mode):
    net.zero_grad(set_to_none=True)
    coll = {}
    eprop_gradients(net, x, y, mask,
                    torch.Generator(device=x.device).manual_seed(seed),
                    options=EpropOptions(eprop_gamma=1.0, i_feedback=True,
                                         i_grad_scale=0.03, readout_mode=mode),
                    collect=coll)
    return torch.stack(coll['feature'], 0).detach()   # [T, B, ne]


def _losses(net, feats, y, mask):
    """feats [T,B,ne] → 每 trial 的逐 task-step masked loss 均值 [B]。"""
    dev = next(net.parameters()).device
    feats = feats.to(dev)
    T, B, _ = feats.shape
    pred = net.readout(feats.reshape(T * B, feats.shape[-1])).sigmoid().reshape(T, B, -1)
    m = mask.reshape_as(y).double()
    yy = y.double()
    pp = pred.double()
    per = (m * (pp - yy)) ** 2                        # [T,B,n_out]
    return per.mean(dim=(0, 2)).detach().cpu()        # [B]


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = load_config(args.run_dir)
    mode = 'count' if getattr(cfg, 'rate_count', False) else 'ema'
    net = build_models(cfg, args.seed, device)['eprop_i_feedback']
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        net.load_state_dict(ck['model'], strict=False)
        print('[baseline_probe] 加载 ckpt:', args.ckpt, 'step', ck.get('step'))
    h = task_hp(args.seed + 100)
    h['rng'] = np.random.RandomState(args.seed + 100)
    trial, x, y, mask = make_batch(args.rule, h, args.batch, device)

    # K 次任务态实现
    R = [_features(net, x, y, mask, args.seed + 1000 + k, mode) for k in range(args.k)]
    R = torch.stack(R, 0)                             # [K, T, B, ne]
    # K' 次无任务输入（同一初始状态、背景噪声不变）
    x0 = torch.zeros_like(x)
    B0 = [_features(net, x0, y, mask, args.seed + 5000 + k, mode) for k in range(args.k)]
    B0 = torch.stack(B0, 0)                           # [K, T, B, ne]
    b = B0.mean(dim=(0, 1))                           # [B, ne] 逐 trial 基线（也可只用群体均值）

    loss_raw = torch.stack([_losses(net, R[k], y, mask) for k in range(args.k)], 0)      # [K, B]
    loss_cen = torch.stack([_losses(net, R[k] - b, y, mask) for k in range(args.k)], 0)
    loss_avg = _losses(net, R.mean(0), y, mask).unsqueeze(0)                              # [1, B]

    def stats(L):          # L: [K, B]
        within = L.std(0)                      # 每 trial 的噪声波动
        across = L.mean(0).std()               # 任务差异
        return (float(L.mean()), float(within.mean()), float(across),
                float(across ** 2 / max(within.mean() ** 2, 1e-30)))

    print('[baseline_probe] rule=%s K=%d batch=%d poisson=%.1f mode=%s'
          % (args.rule, args.k, args.batch, cfg.poisson_hz, mode))
    print('  %-10s | %-10s | %-14s | %-12s | %-8s' % ('读出', 'mean loss', 'within-noise', 'across-task', 'SNR'))
    for name, L in (('raw', loss_raw), ('centered', loss_cen)):
        m, w, a, snr = stats(L)
        print('  %-10s | %-10.4f | %-14.4f | %-12.4f | %-8.2f' % (name, m, w, a, snr))
    print('  %-10s | %-10.4f | %-14s | %-12s | %-8s'
          % ('kavg(K)', float(loss_avg.mean()), '-', '-', '-'))
    print('\n说明：within-noise = 同一 trial 换噪声实现的 loss 波动；'
          'across-task = 不同 trial 之间的 loss 差异；SNR = across^2/within^2。')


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
