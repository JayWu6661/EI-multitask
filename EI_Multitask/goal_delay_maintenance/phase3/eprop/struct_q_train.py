"""用"结构 Q(EE) + firing-rate homeostasis"训练一个纯噪声驱动的网络。

目标：
    L = -λ_Q · Q_ee(W_ee) + C_FR · FR(E 群 = 10 Hz)
其中 Q_ee 用固定簇标签（cluster256_init20task.json）计算；
输入 x=0（只有 Poisson 背景），没有任务 loss。
梯度：
    - FR 梯度：调用 eprop_gradients（mask=0 ⇒ 任务项为 0，只剩 FR 项）
    - Q 梯度：对 W_ee = softplus(raw_g_ee)·g_ref_ee 直接 autograd
    - 两者按 ‖g_FR‖ 自适应缩放后相加（λ_Q 归一，默认 1:1）

用法:
    python -m eprop.struct_q_train --steps 30000 --out 实验/runs/exp.1/train256_structq_noise
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .models import build_models, load_config, make_optimizer, TAGS
from .learning import EpropOptions, eprop_gradients
from .hemostasis import FiringRateHomeostasis


def _full_matrix(net):
    """拼出 [E;I]×[E;I] 的 256x256 权重矩阵。"""
    c = net.cfg
    sp = torch.nn.functional.softplus
    ee = sp(net.raw_g_ee) * c.g_ref_ee          # E<-E
    ei = sp(net.raw_g_ei) * c.g_ref_ei          # E<-I
    ie = sp(net.raw_g_ie) * c.g_ref_ie          # I<-E
    ii = sp(net.raw_g_ii) * c.g_ref_ii          # I<-I
    W = torch.cat((torch.cat((ee, ei), 1), torch.cat((ie, ii), 1)), 0)
    return W


def _q_full(net, labels_all):
    W = _full_matrix(net)
    A = 0.5 * (W + W.t())
    m = A.sum(); k = A.sum(1)
    lab = torch.as_tensor(labels_all, device=W.device, dtype=torch.long)
    same = (lab[:, None] == lab[None, :]).to(W.dtype)
    return (((A - torch.outer(k, k) / m) * same).sum() / m), W


def _q_ee(net, labels, raw=None):
    """W_ee 的 Newman modularity（对称化），可微。"""
    c = net.cfg
    r = net.raw_g_ee if raw is None else raw
    W = torch.nn.functional.softplus(r) * c.g_ref_ee
    A = 0.5 * (W + W.t())
    m = A.sum()
    k = A.sum(1)
    lab = torch.as_tensor(labels, device=W.device, dtype=torch.long)
    same = (lab[:, None] == lab[None, :]).to(W.dtype)
    Q = ((A - torch.outer(k, k) / m) * same).sum() / m
    return Q, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', default='实验/runs/exp.1/train256_cfg_20task')
    ap.add_argument('--cluster_json', default='实验/runs/exp.1/cluster256_init20task.json')
    ap.add_argument('--out', default='实验/runs/exp.1/train256_structq_noise')
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--T', type=int, default=25)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--fr_weight', type=float, default=1.0)
    ap.add_argument('--fr_target', type=float, default=10.0)
    ap.add_argument('--q_ratio', type=float, default=1.0, help='Q 梯度相对 FR 梯度（ee 块）的范数比')
    ap.add_argument('--q_scope', default='ee', choices=['ee', 'full'], help='ee=只约束 W_ee；full=全部 4 块拼成 256x256')
    ap.add_argument('--l2_ratio', type=float, default=0.0, help='L2 梯度相对 Q 梯度的范数比（0=不加）')
    ap.add_argument('--init_ckpt', default='', help='从该 ckpt 初始化权重（给出时 sigma=0，块内常数被替换）')
    ap.add_argument('--fr_lambda', type=float, default=0.98, help='FR 的 EMA 系数')
    ap.add_argument('--init_sigma', type=float, default=0.2, help='无 init_ckpt 时的 theta 高斯扰动；0=块内常数')
    ap.add_argument('--fr_target_i', type=float, default=0.0, help='I 群 FR 目标；>0 时也约束 I（同时更新 W_ie/W_ii）')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--log_every', type=int, default=200)
    ap.add_argument('--ckpt_every', type=int, default=10000)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    root = Path(__file__).resolve().parents[1]
    run_dir = root / args.run_dir
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(run_dir)
    labels = json.loads((root / args.cluster_json).read_text(encoding='utf-8'))['labels']
    assert len(labels) == cfg.n_e, (len(labels), cfg.n_e)

    net = build_models(cfg, args.seed, device, sigma=(0.0 if args.init_ckpt else args.init_sigma))['eprop_i_feedback']
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
        net.load_state_dict(ck['model'], strict=False)
        print('[init] 载入 %s (step %s)' % (args.init_ckpt, ck.get('step')))
    if args.q_scope == 'full':
        from sklearn.cluster import KMeans
        with torch.no_grad():
            wie = (torch.nn.functional.softplus(net.raw_g_ie) * cfg.g_ref_ie).cpu().numpy()
        lab_i = KMeans(n_clusters=9, n_init=10, random_state=0).fit_predict(wie)
        labels_all = list(labels) + [int(v) for v in lab_i]
        print('[q_scope=full] E 簇', len(labels), '+ I 簇', len(labels_all) - len(labels), '(按 W_ie 行聚类)')
    else:
        labels_all = None
    net.train()
    opt = torch.optim.Adam([{'params': [p for n, p in net.named_parameters() if n.startswith('raw_g_')],
                             'lr': args.lr}])
    fr = FiringRateHomeostasis(cfg.n_e, cfg.n_i, target_e_hz=args.fr_target,
                              target_i_hz=(args.fr_target_i or 15.0),
                              lambda_f=args.fr_lambda, only_e=(args.fr_target_i <= 0),
                              grad_weight=args.fr_weight)
    zeros_x = torch.zeros(args.T, args.batch, cfg.n_input, device=device)
    zeros_y = torch.zeros(args.T, args.batch, cfg.n_output, device=device)
    zeros_m = torch.zeros(args.T, args.batch, cfg.n_output, device=device)

    log_path = out / 'train.jsonl'
    t0 = time.time()
    for step in range(args.steps):
        net.zero_grad(set_to_none=True)
        opts = EpropOptions(eprop_gamma=1.0, i_feedback=True, i_grad_scale=0.0,
                            readout_mode='count', fr=fr, fr_penalty_weight=0.0)
        eprop_gradients(net, zeros_x, zeros_y, zeros_m,
                        torch.Generator(device=device).manual_seed(args.seed + 1000 + step),
                        options=opts)
        # 冻结 encoder/readout：噪声输入下它们不应被更新
        for p in (net.encoder.weight, net.encoder.bias, net.readout.weight, net.readout.bias):
            p.grad = None
        g_fr = net.raw_g_ee.grad.detach().norm().clone()
        g_fr_t = net.raw_g_ee.grad.detach().clone()
        fr_snapshot = {t: (getattr(net, 'raw_g_' + t).grad.detach().clone()
                           if getattr(net, 'raw_g_' + t).grad is not None else None)
                       for t in TAGS}
        # Q 梯度：对 detached 副本求，避免覆盖 FR 梯度
        if args.q_scope == 'ee':
            raw = net.raw_g_ee.detach().clone().requires_grad_(True)
            Q, W = _q_ee(net, labels, raw)
            (-Q).backward()
            q_grads = {'ee': raw.grad.detach()}
        else:
            # 临时把四块替换成 detached 副本求 Q，再取这些副本的梯度
            saved = {t: getattr(net, 'raw_g_' + t) for t in TAGS}
            tmps = {}
            for t in TAGS:
                tmps[t] = torch.nn.Parameter(saved[t].detach().clone())
                setattr(net, 'raw_g_' + t, tmps[t])
            Q, W = _q_full(net, labels_all)
            (-Q).backward()
            for t in TAGS:
                setattr(net, 'raw_g_' + t, saved[t])
            q_grads = {t: (tmps[t].grad.detach() if tmps[t].grad is not None else None) for t in TAGS}
        g_q = torch.tensor(float(np.sqrt(sum(float(q_grads[t].norm()) ** 2
                                            for t in TAGS if q_grads.get(t) is not None))))
        if float(g_q) > 0:
            scale = args.q_ratio * float(g_fr / g_q)
            for t in TAGS:
                base = fr_snapshot[t] if fr_snapshot[t] is not None else torch.zeros_like(getattr(net, 'raw_g_' + t))
                add = q_grads[t] * scale if q_grads.get(t) is not None else 0.0
                getattr(net, 'raw_g_' + t).grad = base + add
        else:
            for t in TAGS:
                getattr(net, 'raw_g_' + t).grad = fr_snapshot[t]
        opt.step()
        if (step + 1) % args.log_every == 0:
            Qv, Wv = (_q_ee(net, labels) if args.q_scope == 'ee' else _q_full(net, labels_all))
            with torch.no_grad():
                rate = float(fr.bar_e.mean() * 25.0) if fr.bar_e is not None else float('nan')
            rate_i = (float(fr.bar_i.mean() * 25.0)
                      if (fr.bar_i is not None and args.fr_target_i > 0) else None)
            rec = dict(step=step + 1, Q=float(Qv), fr_rate_hz=rate, fr_rate_i_hz=rate_i,
                       g_fr=float(g_fr), g_q=float(g_q), sec=time.time() - t0)
            with log_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            print('[%6d/%d] Q=%.4f | rate=%.1f Hz | g_fr=%.2e g_q=%.2e | %.0fs'
                  % (step + 1, args.steps, float(Qv), rate, float(g_fr), float(g_q), time.time() - t0),
                  flush=True)
        if (step + 1) % args.ckpt_every == 0:
            torch.save(dict(model=net.state_dict(), step=step + 1), out / 'latest.pt')
    torch.save(dict(model=net.state_dict(), step=args.steps), out / 'latest.pt')
    print('[done] saved', out / 'latest.pt')


if __name__ == '__main__':
    main()
