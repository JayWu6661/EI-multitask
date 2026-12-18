"""仅背景 Poisson、仅 EE 可塑。运行 python -m eprop.stdp_train --help。
参考 SpikingJelly 0.0.0.0.14，activation_based/learning.py:stdp_linear_single_step
https://github.com/fangwei123456/spikingjelly/blob/0.0.0.0.14/spikingjelly/activation_based/learning.py
权重单位为 theta = g/g_ref；默认 f_pre=f_post=identity。每个 trial 内固定权重，
按时间和 batch 求和。direct 在 theta 更新，adam 通过 softplus 的链式法则更新 raw。
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ei_independent_triton import unroll_history
from .models import build_models, load_config, make_optimizer
from .traces import Stdp


def spikes(net, batch, steps, seed):
    c = net.cfg
    gen = torch.Generator(device=net.tonic.device).manual_seed(seed)
    state = net.initial_state(batch, gen)
    gs = net.couplings()
    parts, tail = [], None
    for start in range(0, steps, c.checkpoint_steps):
        bg = net.background(min(c.checkpoint_steps, steps-start), batch, gen)
        state, _, hist, tail = unroll_history(state, bg + net.tonic, gs, c, tail=tail)
        # history 存微步前状态；最后一个新脉冲取自末状态。
        parts.extend((hist[1:, 5].clone(), state[5][None].clone()))
    return torch.cat(parts)


def pairs(z, dt, rule):
    """[time,batch,E] -> [post,pre]。两条迹时间常数相等，反向计数即转置。
    官方同一步的两项完全抵消，省略 lag=0。v4_trace 只换成现有的
    指数迹与 500 ms 历史，取末端 P；不把正倍率 M 当作有符号更新。
    """
    cfg = Stdp()
    official = rule == 'official'
    decay = 1 - dt / cfg.plus_ms if official else math.exp(-dt / cfg.plus_ms)
    carry = torch.zeros_like(z[0])
    p = z.new_zeros(z.size(2), z.size(2))
    for start in range(0, len(z), 128):
        block = z[start:start+128].flatten(1)
        t = torch.arange(len(block), device=z.device)
        lag = t[:, None] - t[None, :]
        kernel = (decay ** lag.clamp_min(0)).tril(-1)
        past = kernel @ block + (decay ** (t+1))[:, None] * carry.flatten()
        carry = (past[-1] + block[-1]).view_as(carry)
        if not official:
            past *= torch.exp((t + start + 1 - len(z)) * (dt / cfg.history_ms))[:, None]
        n = z.size(2)
        p.addmm_(block.reshape(-1, n).T, past.reshape(-1, n))
    return p.fill_diagonal_(0)


def update(net, opt, p, lr, ltd):
    raw = net.raw_g_ee
    w = F.softplus(raw)
    dw = w * (p - ltd * p.T)
    if opt is None:
        target = w + lr * dw
        if not (target > 0).all():
            raise ValueError('direct 目标非正，请降低 lr')
        raw.copy_(torch.where(dw == 0, raw, target + torch.log(-torch.expm1(-target))))
    else:
        opt.zero_grad(set_to_none=True)
        raw.grad = -dw * raw.sigmoid()
        opt.step()
    return dw, F.softplus(raw) - w


def corr(x, y):
    x, y = x.flatten(), y.flatten()
    denom = x.norm() * y.norm()
    return float(x @ y / denom) if denom > 0 else None


def evaluate(net, args, steps, initial):
    """固定独立噪声。10 ms 计数逐 trial 去均值后算 Pearson；
    第一半选高相关对，第二半复测，避免同一批数据选对又验证。"""
    c = net.cfg
    z = spikes(net, args.batch, steps, args.seed + 2**32 // 2)
    hz = z.mean((0, 1)) * (1000 / c.dt)
    w = net.couplings()[0]
    mask = ~torch.eye(c.n_e, device=z.device, dtype=torch.bool)
    bins = z[:, :, :c.n_e].reshape(-1, round(10/c.dt), args.batch, c.n_e).sum(1)
    def matrix(x):
        x = (x - x.mean(0)).flatten(0, 1)
        norm = x.norm(dim=0)
        x = F.normalize(x, dim=0)
        return x.T @ x, norm > 0
    (a, va), (b, vb) = map(matrix, bins.chunk(2, dim=1))
    valid = va & vb
    keep = mask.triu(1) & valid[:, None] & valid[None, :]
    rec = dict(e_hz=float(hz[:c.n_e].mean()), i_hz=float(hz[c.n_e:].mean()),
               ee_mean=float(w[mask].mean()), ee_cv=float(w[mask].std()/w[mask].mean()),
               active_pairs=int(keep.sum()))
    if keep.any():
        top = a[keep].topk(max(1, int(keep.sum())//20)).indices
        delta = w - initial
        sym = ((delta + delta.T)/2)[keep]
        rec.update(cofire_mean=float(b[keep].mean()), cofire_top5_heldout=float(b[keep][top].mean()),
                   top5_excess_delta_g=float(sym[top].mean()-sym.mean()))
    return rec


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run_dir', default='实验/runs/exp.1/train256_cfg_20task_ema')
    ap.add_argument('--out', required=True, help='新目录，拒绝覆盖')
    ap.add_argument('--rule', choices=['official', 'v4_trace'], default='official')
    ap.add_argument('--optimizer', choices=['direct', 'adam'], default='adam')
    ap.add_argument('--ltd', type=float, default=1., help='官方对称=1；单独测试原非对称设置用 1.05')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--duration_ms', type=int, default=1000)
    ap.add_argument('--ckpt_every', type=int, default=1000)
    args = ap.parse_args()
    c = load_config(args.run_dir)
    c.input_shift = .5
    steps = round(args.duration_ms/c.dt)
    if (not c.g_normalized or c.initial_warmup_ms or not 0 < c.dt <= 10
            or not math.isclose(round(10/c.dt)*c.dt, 10)
            or args.duration_ms < 20 or args.duration_ms % 10 or args.batch < 2
            or min(args.steps, args.ckpt_every) < 1
            or not all(math.isfinite(v) and v > 0 for v in (args.lr, args.ltd))):
        ap.error('需要归一化、无预热配置，时长为10ms的倍数且>=20，batch>=2，步数、lr及ltd为正')
    net = build_models(c, args.seed, 'cuda', sigma=.2)['eprop_i_feedback']
    net.requires_grad_(False)
    net.raw_g_ee.requires_grad_(True)
    opt = make_optimizer(net, args.lr, args.lr) if args.optimizer == 'adam' else None
    initial = net.couplings()[0].clone()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    with (out/'train.jsonl').open('x', encoding='utf8') as f:
        for step in range(args.steps+1):
            row = dict(step=step)
            if step:
                z = spikes(net, args.batch, steps, args.seed+step)
                p = pairs(z[:, :, :c.n_e], c.dt, args.rule)
                dw, actual = update(net, opt, p, args.lr, args.ltd)
                row.update(stdp_norm=float(dw.norm()), update_norm=float(actual.norm()),
                           update_cos=corr(dw, actual))
            if step % args.ckpt_every == 0 or step == args.steps:
                row.update(evaluate(net, args, steps, initial))
                torch.save(dict(model=net.state_dict(), step=step, config=vars(c),
                                args=vars(args), optimizer=opt.state_dict() if opt else None),
                           out / f'ckpt_{step:07d}.pt')
                print(row, flush=True)
            f.write(json.dumps(row, allow_nan=False)+'\n')
            if step % 100 == 0:
                f.flush()


if __name__ == '__main__':
    main()
