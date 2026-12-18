"""配对噪声实验：同一 trial、同一噪声种子，分别跑 (a) 任务+噪声 与 (b) 只有噪声，
在读出前减掉 (b) 的 r，再比较两种梯度。

对每个噪声实现 k：
    r_k      = task+noise 的 task-step 计数率
    b_k      = x=0、同噪声种子的自发率
    g_task,k = Σ_t δ(r_k) e_k
    g_cent,k = Σ_t δ(r_k - b_k) e_k         # 方案 B（配对版）
比较跨实现的均值/方差（SNR）、两者 cos/范数比。

用法: python -m eprop.paired_noise --run_dir <cfg> [--rule delaydm1] [--k 16]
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


def _collect(net, x, y, mask, seed, opts):
    net.zero_grad(set_to_none=True)
    coll = {}
    eprop_gradients(net, x, y, mask,
                    torch.Generator(device=x.device).manual_seed(seed),
                    options=opts, collect=coll)
    return coll


def _grad_from_coll(net, coll, y, mask, feat_override=None, k_sizes=None):
    """用采集到的 feature（可替换）与资格迹重算三因子梯度。"""
    c = net.cfg
    imask = mask.reshape_as(y)
    gs = net.couplings()
    iscale = float(getattr(net, '_i_grad_scale', 0.03))
    k_sizes = k_sizes or (c.n_e, c.n_i, c.n_input + 1)
    sums = [torch.zeros(c.n_e + c.n_i, k, device=y.device) for k in k_sizes]
    for t in range(len(y)):
        feat = feat_override[t] if feat_override is not None else coll['feature'][t]
        pred = net.readout(feat).sigmoid()
        delta = (2 * (pred - y[t]) * imask[t].square() / y.numel()) * pred * (1 - pred)
        le = delta @ net.readout.weight
        learning = torch.cat((le, -(le @ gs[2]) * iscale), dim=-1)
        for fam in range(3):
            sums[fam].add_(torch.einsum('bj,bji->ji', learning, coll['elig'][t][fam]))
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
        print('[paired] 加载 ckpt:', args.ckpt, 'step', ck.get('step'))
    h = task_hp(args.seed + 100)
    h['rng'] = np.random.RandomState(args.seed + 100)
    trial, x, y, mask = make_batch(args.rule, h, args.batch, device)
    x0 = torch.zeros_like(x)
    opts = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=0.03,
                        readout_mode=mode)
    k_sizes = (cfg.n_e, cfg.n_i, cfg.n_input + 1)

    g_task, g_cent, g_noise = [], [], []
    for k in range(args.k):
        seed = args.seed + 1000 + k
        ct = _collect(net, x, y, mask, seed, opts)
        cb = _collect(net, x0, y, mask, seed, opts)      # 同一噪声种子
        g_task.append(_grad_from_coll(net, ct, y, mask, k_sizes=k_sizes))
        feat_cent = [ct['feature'][t] - cb['feature'][t] for t in range(len(x))]
        g_cent.append(_grad_from_coll(net, ct, y, mask, feat_override=feat_cent,
                                      k_sizes=k_sizes))
        g_noise.append(_grad_from_coll(net, cb, y, mask, k_sizes=k_sizes))

    def stats(gs):
        G = torch.stack(gs)
        mean = G.mean(0)
        sd = (G - mean).norm(dim=1).pow(2).mean().sqrt()
        return mean, sd

    m_t, sd_t = stats(g_task)
    m_c, sd_c = stats(g_cent)
    m_n, sd_n = stats(g_noise)
    # 把 g_task 投影到噪声梯度方向，看减法消掉了什么
    a = float(torch.dot(m_t, m_n) / m_n.norm().clamp_min(1e-30) ** 2)
    resid = m_t - a * m_n
    # 分块 cos(g_task, g_noise)
    c = cfg
    off, cur = [], 0
    for t in TAGS:
        n = getattr(net, 'raw_g_' + t).numel(); off.append((t, cur, cur + n)); cur += n
    off.append(('enc_w', cur, cur + net.encoder.weight.numel()))
    print('[paired] rule=%s K=%d batch=%d poisson=%.1f mode=%s'
          % (args.rule, args.k, args.batch, cfg.poisson_hz, mode))
    print('  g_task: ‖mean‖ %.3e | 实现 sd %.3e | SNR %.2f'
          % (m_t.norm(), sd_t, m_t.norm() / sd_t.clamp_min(1e-30)))
    print('  g_cent: ‖mean‖ %.3e | 实现 sd %.3e | SNR %.2f'
          % (m_c.norm(), sd_c, m_c.norm() / sd_c.clamp_min(1e-30)))
    print('  cos(mean_task, mean_cent) %.4f | ‖mean_cent‖/‖mean_task‖ %.3f'
          % (_cos(m_t, m_c), float(m_c.norm() / m_t.norm())))
    print('  相对 g_task 的均值差：‖g_cent-g_task‖/‖g_task‖ = %.2f%%'
          % (100 * float((m_c - m_t).norm() / m_t.norm())))
    print('[纯梯度对比]')
    print('  ‖g_task‖ %.3e | ‖g_noise‖ %.3e | ‖g_cent‖ %.3e'
          % (m_t.norm(), m_n.norm(), m_c.norm()))
    print('  cos(g_task,g_noise) %.4f | cos(g_cent,g_noise) %.4f | cos(g_task,g_cent) %.4f'
          % (_cos(m_t, m_n), _cos(m_c, m_n), _cos(m_t, m_c)))
    print('  g_task 在噪声方向上的投影系数 a=%.3f；残余 ‖g_task-a*g_noise‖/‖g_task‖=%.2f%%'
          % (a, 100 * float(resid.norm() / m_t.norm())))
    print('  %-6s | %-10s | %-10s | %-10s' % ('block', 'cos(task,noise)', '‖task‖', '‖noise‖'))
    for name, i, j in off:
        print('  %-6s | %-10.4f | %-10.2e | %-10.2e'
              % (name, _cos(m_t[i:j], m_n[i:j]), m_t[i:j].norm(), m_n[i:j].norm()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--rule', default='delaydm1')
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ckpt', default='')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
