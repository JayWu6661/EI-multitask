"""数值验证：e-prop 梯度 vs autodiff/BPTT 梯度（官方 numerical_verification 姿态）。

用法: python -m eprop.verify_bptt --run_dir <cfg_dir> [--rule fdgo] [--trials 4]
"""
import argparse
import sys

import numpy as np
import torch

from toolkit.training import task_hp
from . import TAGS
from .bptt import bptt_gradients
from .learning import EpropOptions, eprop_gradients
from .models import build_models, cosine, load_config, raw_grads, rel_err
from .tasks import make_batch


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = load_config(args.run_dir)
    if args.poisson_hz is not None:
        cfg.poisson_hz = float(args.poisson_hz)
    mode = args.readout or ('count' if getattr(cfg, 'rate_count', False) else 'ema')
    print('[verify] readout_mode=%s | poisson=%.1f' % (mode, cfg.poisson_hz), flush=True)
    net = build_models(cfg, args.seed, device)['eprop_i_feedback']
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        net.load_state_dict(ck['model'], strict=False)
        print('[verify] 从 ckpt 加载权重: %s (step %s)' % (args.ckpt, ck.get('step')), flush=True)
    rule = args.rule
    hp = task_hp(args.seed + 100)
    hp['rng'] = np.random.RandomState(args.seed + 100)
    accs = {t: [] for t in TAGS}
    for k in range(args.trials):
        torch.manual_seed(args.seed + k)
        trial, x, y, mask = make_batch(rule, hp, args.batch, net.raw_g_ee.device)
        net.zero_grad(set_to_none=True)
        _, loss_b = bptt_gradients(net, x, y, mask,
                                   torch.Generator(device=device).manual_seed(args.seed + 100 + k))
        g_b = raw_grads(net)
        net.zero_grad(set_to_none=True)
        pred_e, loss_e = eprop_gradients(
            net, x, y, mask,
            torch.Generator(device=device).manual_seed(args.seed + 100 + k),
            options=EpropOptions(eprop_gamma=1.0, i_feedback=True,
                                 i_grad_scale=1.0, readout_mode=mode))
        g_e = raw_grads(net)
        line = ['trial %d loss bptt %.4f eprop %.4f' % (
            k, float(loss_b.detach()), float(loss_e.detach()))]
        for t in TAGS:
            c, r = cosine(g_e[t], g_b[t]), rel_err(g_e[t], g_b[t])
            accs[t].append(c)
            line.append('%s cos %.4f rel %.2e' % (t, c, r))
        print(' | '.join(line))
    means = {t: float(np.nanmean(v)) for t, v in accs.items()}
    print('\nmean cosine over trials: %s' % {t: round(v, 4) for t, v in means.items()})
    if args.strict:
        ok = all(means[t] > 0.95 for t in ('ee', 'ei'))
        if not ok:
            print('[strict] FAIL: E 源块 cos 未达 0.95')
        return ok
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--ckpt', default='', help='可选：加载训练后的权重再对拍')
    ap.add_argument('--poisson_hz', type=float, default=None, help='对拍时覆盖背景噪声（建议 0：两条路径噪声一致）')
    ap.add_argument('--rule', default='fdgo')
    ap.add_argument('--trials', type=int, default=4)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--readout', choices=['count', 'ema'], default=None)
    ap.add_argument('--strict', action='store_true', help='E 源块 cos>0.95 才返回成功')
    sys.exit(0 if run(ap.parse_args()) else 1)


if __name__ == '__main__':
    main()
