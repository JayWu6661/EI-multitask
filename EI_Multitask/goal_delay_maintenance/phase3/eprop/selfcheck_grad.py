"""验收自检（按用户复核意见组织）：

① 前向一致性：eprop 前向 pred/loss 必须与 `net(x)`（同一读出模式）逐位一致；
② 读出层：读出权重梯度与 FD 中心差分一致（读出是精确梯度，应严格通过）；
③ 循环/编码器：完整 BPTT 用于**度量**被 e-prop 近似的循环信用，报告
   每块 cos / 范数比 / 相对误差（不设 0.999 门槛；e-prop 本身是截断近似，
   复位项与自突触路径都会造成偏差）。

用法:
  python -m eprop.selfcheck_grad --run_dir <cfg_dir> [--rule delaydm1]
"""
import argparse
import sys

import numpy as np
import torch

from toolkit.training import task_hp, masked_loss
from .learning import EpropOptions, eprop_gradients
from .models import build_models, cosine, load_config, raw_grads, rel_err
from .tasks import make_batch
from . import TAGS


def _loss64(pred, y, mask):
    return float(masked_loss(pred.double(), y.double(), mask.reshape_as(y).double()))


def _eprop(net, x, y, mask, seed, mode):
    net.zero_grad(set_to_none=True)
    opts = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=1.0, readout_mode=mode)
    pred, _ = eprop_gradients(net, x, y, mask,
                              torch.Generator(device=x.device).manual_seed(seed), options=opts)
    return pred


def _bptt(net, x, y, mask, seed):
    net.zero_grad(set_to_none=True)
    pred = net(x, generator=torch.Generator(device=x.device).manual_seed(seed),
               strategy='checkpoint')
    loss = masked_loss(pred, y, mask)
    loss.backward()
    return pred


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = load_config(args.run_dir)
    cfg.poisson_hz = 0.0
    mode = args.readout or ('count' if getattr(cfg, 'rate_count', False) else 'ema')
    net = build_models(cfg, args.seed, device)['eprop_i_feedback']
    hp = task_hp(args.seed + 100)
    hp['rng'] = np.random.RandomState(args.seed + 100)
    trial, x, y, mask = make_batch(args.rule, hp, args.batch, device)
    print('[selfcheck] rule=%s mode=%s poisson=0 batch=%d' % (args.rule, mode, args.batch))

    # ① 前向
    pred_e = _eprop(net, x, y, mask, args.seed + 7, mode)
    g_e = raw_grads(net)
    enc_e = net.encoder.weight.grad.detach().clone()
    dec_e = net.readout.weight.grad.detach().clone()
    with torch.no_grad():
        pred_b = net(x, generator=torch.Generator(device=device).manual_seed(args.seed + 7),
                     strategy='checkpoint')
    d = float((pred_e - pred_b).abs().max())
    l_e, l_b = _loss64(pred_e, y, mask), _loss64(pred_b, y, mask)
    ok_fwd = d < 1e-6 and abs(l_e - l_b) < 1e-8
    print('[①前向] max|pred_eprop-pred_net| = %.3e | loss %.8f vs %.8f | %s'
          % (d, l_e, l_b, 'OK' if ok_fwd else 'FAIL'))

    # ② 读出梯度 FD（精确梯度，严格）
    print('[②读出 FD] eps=%.0e' % args.eps)
    p = net.readout.weight
    with torch.no_grad():
        grad = p.grad.detach().clone()
        amp, idx = grad.flatten().abs().max(0)
        i, j = np.unravel_index(int(idx), tuple(grad.shape))
        orig = p[i, j].item()
        p[i, j] = orig + args.eps
        lp = _loss64(_eprop(net, x, y, mask, args.seed + 7, mode), y, mask)
        p[i, j] = orig - args.eps
        lm = _loss64(_eprop(net, x, y, mask, args.seed + 7, mode), y, mask)
        p[i, j] = orig
        fd = (lp - lm) / (2 * args.eps)
    ad = float(grad[i, j])
    rel = abs(ad - fd) / max(abs(fd), 1e-30)
    ok_dec = rel < args.tol
    print('    readout[%d,%d] analytic % .4e | fd % .4e | rel %.4f | %s'
          % (i, j, ad, fd, rel, 'OK' if ok_dec else 'FAIL'))

    # ③ BPTT 度量循环信用（仅报告）
    _bptt(net, x, y, mask, args.seed + 7)
    g_b = raw_grads(net)
    enc_b = net.encoder.weight.grad.detach().clone()
    dec_b = net.readout.weight.grad.detach().clone()
    print('[③e-prop vs BPTT]（截断近似，仅报告）')
    for tag in TAGS:
        a, b = g_e[tag], g_b[tag]
        print('    %-3s cos %.4f | |eprop| %.3e | |bptt| %.3e | ratio %.2f | rel %.2f'
              % (tag, cosine(a, b), float(a.norm()), float(b.norm()),
                 float(b.norm() / a.norm().clamp_min(1e-30)), rel_err(a, b)))
    print('    enc cos %.4f ratio %.2f | dec cos %.4f ratio %.2f'
          % (cosine(enc_e, enc_b), float(enc_b.norm() / enc_e.norm().clamp_min(1e-30)),
             cosine(dec_e, dec_b), float(dec_b.norm() / dec_e.norm().clamp_min(1e-30))))
    print('[结论] 前向一致 %s | 读出 FD %s' % (ok_fwd, ok_dec))
    return ok_fwd and ok_dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--rule', default='delaydm1')
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--eps', type=float, default=2e-2)
    ap.add_argument('--tol', type=float, default=0.05)
    ap.add_argument('--readout', choices=['count', 'ema'], default=None)
    sys.exit(0 if run(ap.parse_args()) else 1)


if __name__ == '__main__':
    main()
