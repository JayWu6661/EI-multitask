# -*- coding: utf-8 -*-
"""从头训练「慢突触变体」-- 完全外接，不改动任何既有文件。

背景
    train_independent_ei.py 的 train() 在第 117-119 行用构造参数直接建 EIConfig，
    没有 tau_* 的 CLI，所以那份 trainer 只能训源模型的时间常数（2 / 9 / 0.5 ms）。

做法（不碰 trainer，也不碰模型）
    1) 用慢 tau 造一个 **step-0 种子 checkpoint**：权重 = 新鲜初始化、
       Adam 状态 = 空、RNG 状态 = 与"从零训练"逐位一致的种。
    2) 把 train_independent_ei.py 用 --resume 指向这个种子来跑。
       --resume 分支会执行 cfg = EIConfig(**saved['config'])（第 122 行），
       于是慢 tau 生效；first_step = saved['step'] = 0，所以这就是一次从零训练。

本文件除 sys.path/导入外不做任何修改；训练结束后 runs/ 下的产物与普通 run 完全一样
（config.json / arguments.json / train.jsonl / eval.jsonl / latest.pt）。
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r'E:\multitask')
sys.path.insert(0, str(ROOT / 'EI_SRNN'))
sys.path.insert(0, str(ROOT / 'pytorch'))
sys.path.insert(0, str(ROOT / 'EI_Multitask'))
sys.modules.pop('ei_network', None)          # several models share this name
from independent_ei_network import IndependentEIConfig, IndependentEINetwork
import train_independent_ei as T

TRAINER = ROOT / 'EI_Multitask' / 'train_independent_ei.py'
SLOW = dict(tau_de=100.0, tau_di=100.0, tau_r=1e-3)   # 变体
TAU_KEYS = ('--tau_de', '--tau_di', '--tau_r')


def split_tau(argv):
    """把 --tau_de/--tau_di/--tau_r 抽出来，其余原样转发给 trainer。"""
    tau, rest, i = dict(SLOW), [], 0
    while i < len(argv):
        a = argv[i]
        if a in TAU_KEYS or any(a.startswith(k + '=') for k in TAU_KEYS):
            if '=' in a:
                k, v = a[2:].split('=', 1)
                tau[k] = float(v); i += 1
            else:
                tau[a[2:]] = float(argv[i + 1]); i += 2
        else:
            rest.append(a); i += 1
    return tau, [t for t in rest if t != '--seed-only']


def main():
    tau, rest = split_tau(sys.argv[1:])
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--out', default=str(ROOT / 'EI_Multitask' / 'runs' / 'independent_slow_r_best'))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n_e', type=int, default=205)
    ap.add_argument('--n_i', type=int, default=51)
    ap.add_argument('--dt', type=float, default=0.20)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--tau_rate', type=float, default=100.0)
    ap.add_argument('--surrogate_gain', type=float, default=0.01)
    ap.add_argument('--block', type=int, default=400)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--g_lr', type=float, default=1e-4)
    ap.add_argument('--seed-only', dest='seed_only', action='store_true')
    known, _ = ap.parse_known_args(rest)

    dev = known.device if (torch.cuda.is_available() or known.device == 'cpu') else 'cpu'
    hp = T.task_hp(known.seed)
    cfg = IndependentEIConfig(seed=known.seed, dt=known.dt, n_e=known.n_e, n_i=known.n_i,
                              checkpoint_steps=known.block, surrogate_gain=known.surrogate_gain,
                              tau_rate=known.tau_rate, n_input=hp['n_input'], n_output=hp['n_output'],
                              **tau)
    torch.manual_seed(known.seed)
    model = IndependentEINetwork(cfg)
    opt = T.optimizer_for(model, known.lr, known.g_lr)
    noise = torch.Generator(device=dev).manual_seed(known.seed + 100)
    payload = dict(model=model.state_dict(), optimizer=opt.state_dict(), step=0,
                   config=model.config_dict(), task_rng=hp['rng'].get_state(),
                   scale_rng=np.random.RandomState(known.seed + 7777).get_state(),
                   noise_rng=noise.get_state(), torch_rng=torch.get_rng_state())
    out = Path(known.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seed_path = out.parent / (out.name + '_seed0.pt')
    torch.save(payload, seed_path)
    saved_cfg = payload['config']
    print(json.dumps(dict(seed_checkpoint=str(seed_path), device=dev,
                          tau_de=saved_cfg.get('tau_de'), tau_di=saved_cfg.get('tau_di'),
                          tau_r=saved_cfg.get('tau_r'), n_e=cfg.n_e, n_i=cfg.n_i, dt=cfg.dt,
                          lr=known.lr, g_lr=known.g_lr), indent=2), flush=True)
    if known.seed_only:
        return
    cmd = [sys.executable, str(TRAINER), '--resume', str(seed_path)] + rest
    print('LAUNCH ' + subprocess.list2cmdline(cmd), flush=True)
    raise SystemExit(subprocess.call(cmd))


if __name__ == '__main__':
    main()
