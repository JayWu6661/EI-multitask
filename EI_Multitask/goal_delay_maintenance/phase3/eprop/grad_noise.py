"""梯度噪声诊断：e-prop 梯度在噪声下的 SNR（判断任务能否学）。

两类方差分开测：
1) 标准 trial 方差：每次重复换一个 trial（任务参数 + 输入噪声 + 背景噪声都变）；
2) 纯噪声方差：固定同一个 trial（x 固定），只换背景噪声的生成器种子。

指标（每个权重块）：
    g_mean = mean_i g_i
    noise_sd = sqrt(mean_i ||g_i - g_mean||^2)
    SNR = ||g_mean|| / noise_sd
    逐样本 cos_i = cos(g_i, g_mean)，报 mean±std
    批大小 k 的 SNR_k = ||g_mean|| / (noise_sd/sqrt(k))（独立样本近似）

用法:
    python -m eprop.grad_noise --run_dir <cfg> [--rule delaydm1] [--trials 32] [--batch 8]
"""
import argparse
import json
import math
import sys

import numpy as np
import torch

from toolkit.training import task_hp
from . import TAGS
from .learning import EpropOptions, eprop_gradients
from .models import build_models, load_config
from .tasks import make_batch

BLOCKS = TAGS + ('enc_w', 'enc_b', 'dec_w', 'dec_b')


def _grad_vectors(net):
    out = {}
    for tag in TAGS:
        out[tag] = getattr(net, 'raw_g_' + tag).grad.detach().flatten().clone()
    out['enc_w'] = net.encoder.weight.grad.detach().flatten().clone()
    out['enc_b'] = net.encoder.bias.grad.detach().flatten().clone()
    out['dec_w'] = net.readout.weight.grad.detach().flatten().clone()
    out['dec_b'] = net.readout.bias.grad.detach().flatten().clone()
    return out


def _one_grad(net, x, y, mask, seed, mode, fr_off=True):
    net.zero_grad(set_to_none=True)
    opts = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=1.0,
                        readout_mode=mode, fr=None, fr_penalty_weight=0.0)
    eprop_gradients(net, x, y, mask,
                    torch.Generator(device=x.device).manual_seed(seed), options=opts)
    return _grad_vectors(net)


def _stats(grads):
    """grads: list[dict[block]->tensor] -> per-block 指标。"""
    out = {}
    for b in BLOCKS:
        stacked = torch.stack([g[b].double() for g in grads], 0)      # [N, D]
        mean = stacked.mean(0)
        noise = (stacked - mean).norm(dim=1)
        sd = float((noise ** 2).mean().sqrt())
        mnorm = float(mean.norm())
        snr = mnorm / max(sd, 1e-30)
        cos = (stacked @ mean) / (stacked.norm(dim=1).clamp_min(1e-30) * mean.norm().clamp_min(1e-30))
        out[b] = dict(mean_norm=mnorm, noise_sd=sd, snr=snr,
                      cos_mean=float(cos.mean()), cos_std=float(cos.std()),
                      snr_batch8=snr * math.sqrt(8.0))
    return out


def _run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = load_config(args.run_dir)
    mode = 'count' if getattr(cfg, 'rate_count', False) else 'ema'
    net = build_models(cfg, args.seed, device)['eprop_i_feedback']
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        net.load_state_dict(ck['model'], strict=False)
        print('[grad_noise] 加载 ckpt:', args.ckpt, 'step', ck.get('step'))
    hp = task_hp(args.seed + 100)
    hp['rng'] = np.random.RandomState(args.seed + 100)
    noise_on = not args.no_input_noise

    # 场景 A：标准 trial 方差（poisson 按配置）
    grads_a = []
    for k in range(args.trials):
        h = task_hp(args.seed + 100 + k)
        h['rng'] = np.random.RandomState(args.seed + 100 + k)
        tr, x, y, mask = make_batch(args.rule, h, args.batch, device, noise_on=noise_on)
        grads_a.append(_one_grad(net, x, y, mask, args.seed + 10000 + k, mode))
    a = _stats(grads_a)

    # 场景 B：纯背景噪声方差（同一 trial，换 bg 种子）
    h = task_hp(args.seed + 100)
    h['rng'] = np.random.RandomState(args.seed + 100)
    tr, x, y, mask = make_batch(args.rule, h, args.batch, device, noise_on=noise_on)
    grads_b = [_one_grad(net, x, y, mask, args.seed + 20000 + k, mode) for k in range(args.trials)]
    b = _stats(grads_b)

    print('[grad_noise] rule=%s mode=%s batch=%d trials=%d poisson=%.1f noise_on=%s'
          % (args.rule, mode, args.batch, args.trials, cfg.poisson_hz, noise_on))
    print('%-6s | %-40s | %-40s' % ('block', '标准 trial 方差', '纯背景噪声方差'))
    print('%-6s | %-40s | %-40s' % ('', '|g|mean  sd   SNR  cos  SNR@8', '|g|mean  sd   SNR  cos  SNR@8'))
    for blk in BLOCKS:
        A, B = a[blk], b[blk]
        print('%-6s | %.2e %.2e %5.2f %.2f %5.2f | %.2e %.2e %5.2f %.2f %5.2f'
              % (blk, A['mean_norm'], A['noise_sd'], A['snr'], A['cos_mean'], A['snr_batch8'],
                 B['mean_norm'], B['noise_sd'], B['snr'], B['cos_mean'], B['snr_batch8']))
    if args.save:
        with open(args.save, 'w', encoding='utf-8') as f:
            json.dump(dict(rule=args.rule, mode=mode, batch=args.batch, trials=args.trials,
                           poisson_hz=float(cfg.poisson_hz), noise_on=noise_on,
                           trial_variance=a, noise_only_variance=b),
                      f, indent=1, ensure_ascii=False)
        print('[saved]', args.save)


@torch.no_grad()
def stdp_audit(folder, steps=(1000, 4000, 10000, 20000)):
    """在训练目录读取保存的 Adam 和模型，每任务固定一批，单步回放后恢复。"""
    from pathlib import Path
    from argparse import Namespace
    from . import trainer as tr
    folder = Path(folder)
    args = Namespace(**json.loads((folder / 'meta.json').read_text(encoding='utf8'))['args'])
    method = 'eprop_i_feedback'
    assert args.stdp and args.task_adam and not args.steady_pool and not args.grad_ema_beta
    cfg = tr._build_config(args)
    mode = tr._readout_mode(args, cfg)
    _, models, opts = tr._build_arms(cfg, args, args.device)
    net = models[method]
    param = net.raw_g_ee
    def angle(a, b):
        return np.degrees(np.arccos(np.clip(tr.cosine(a, b), -1, 1)))

    for n in steps:
        ck = torch.load(folder / method / ('ckpt_%07d.pt' % n), map_location='cpu', weights_only=False)
        opts[method].load_state_dict(ck['optimizer'])
        rows = []
        for j, rule in enumerate(args.rules):
            net.load_state_dict(ck['model'])
            seed = args.seed + 91000 + j
            _, x, y, mask = make_batch(rule, task_hp(seed), args.batch, args.device)
            gen = torch.Generator(device=args.device).manual_seed(seed + 100)
            audit = {}
            tr._forward_backward(net, method, tr.Batch(x, y, mask), gen, args, cfg, mode,
                                 tr._make_fr(args, cfg), None, audit=audit)
            g, g0, m = audit['task'], audit['plain'], audit['m']
            total = param.grad.clone()
            saved = [p.grad.clone() if p.grad is not None else None for p in net.parameters()]
            old = param.clone()
            w = net.couplings()[0].clone()
            opt = opts[method].for_task(rule)
            # 两分支各自全局裁剪。仅更新 EE，避免改变其他参数和任务状态。
            def update(grad):
                import copy
                for p, val in zip(net.parameters(), saved):
                    p.grad = val.clone() if val is not None else None
                param.grad.copy_(grad)
                tr.clip_gradients(net, tr.CLIP_NORM)
                param.copy_(old)
                trial = torch.optim.Adam([param], lr=args.g_lr)
                trial.state[param] = copy.deepcopy(opt.state[param])
                trial.step()
                return param - old, net.couplings()[0] - w

            d, dw = update(total)
            d0, dw0 = update(total - g + g0)
            q = torch.quantile(m, m.new_tensor([.05, .5, .95]))
            rows.append(dict(rule=rule, p05=float(q[0]), p50=float(q[1]), p95=float(q[2]),
                outside=float(((m - 1).abs() > .1).float().mean()),
                angle=angle(g, g0), rel=float((g - g0).norm()/g0.norm()),
                adam_angle=angle(d, d0), adam_rel=float((d - d0).norm()/d0.norm()),
                phys_angle=angle(dw, dw0), phys_rel=float((dw - dw0).norm()/dw0.norm()),
                flip=float((dw * dw0 < 0).float().mean()), descent=tr.cosine(-g, d),
                net_change=float(dw.mean()/w.mean()), off_change=float(dw0.mean()/w.mean())))
        yield n, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--rule', default='delaydm1')
    ap.add_argument('--trials', type=int, default=32)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--no_input_noise', action='store_true')
    ap.add_argument('--save', default='')
    ap.add_argument('--ckpt', default='', help='可选：用训练后的权重测梯度噪声')
    ap.add_argument('--stdp_audit', action='store_true', help='run_dir 指向 STDP 训练输出目录')
    args = ap.parse_args()
    if args.stdp_audit:
        for step, rows in stdp_audit(args.run_dir):
            print(json.dumps(dict(step=step, rows=rows)), flush=True)
    else:
        _run(args)


if __name__ == '__main__':
    main()
