# -*- coding: utf-8 -*-
"""训练监督器：这台机器的 GPU 驱动会周期性重置（nvlddmkm Event 153），
每次重置都会硬杀正在跑的 CUDA 进程（无 traceback、无残留进程）。本脚本在
外层循环里自动用最新 checkpoint 续跑，直到达到 --total 步。

用法:
  python run_resilient.py --out OUTDIR --total 100000 [--init SEED0.pt] \
      [--max-restarts 100] -- <python exe> <trainer.py> <trainer args...>

监督器自己负责追加 --resume <checkpoint> --steps <remaining>，调用方不要传。
"""
import argparse, subprocess, sys, time
from pathlib import Path
import torch


def ckpt_step(path):
    if path is None or not path.exists():
        return None
    try:
        d = torch.load(path, map_location='cpu', weights_only=False)
        return int(d['step'])
    except Exception as exc:
        print('[supervisor] cannot read %s: %r' % (path, exc), flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--total', type=int, required=True)
    ap.add_argument('--init', default=None,
                    help='checkpoint to resume from when OUT/latest.pt does not exist yet')
    ap.add_argument('--max-restarts', type=int, default=100)
    ap.add_argument('--grace', type=float, default=25.0,
                    help='seconds to wait after a crash before relaunching')
    known, rest = ap.parse_known_args()
    if rest and rest[0] == '--':
        rest = rest[1:]
    out = Path(known.out)
    latest = out / 'latest.pt'
    init = Path(known.init) if known.init else None
    attempt = 0
    fails = 0
    while True:
        src = latest if latest.exists() else init
        done = ckpt_step(src)
        if done is None:
            print('[supervisor] no usable checkpoint (latest=%s init=%s); aborting'
                  % (latest.exists(), init), flush=True)
            break
        remaining = known.total - done
        if remaining <= 0:
            print('[supervisor] target reached: step %d >= %d' % (done, known.total), flush=True)
            break
        if attempt >= known.max_restarts:
            print('[supervisor] max restarts (%d) reached at step %d' % (attempt, done), flush=True)
            break
        cmd = list(rest) + ['--resume', str(src), '--steps', str(remaining)]
        print('[supervisor %s] attempt %d: resume %s @ step %d, remaining %d'
              % (time.strftime('%H:%M:%S'), attempt, src.name, done, remaining), flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd)
        new = ckpt_step(latest)
        new = 0 if new is None else new
        print('[supervisor %s] attempt %d exited rc=%s after %.1f min; step %d -> %d'
              % (time.strftime('%H:%M:%S'), attempt, rc, (time.time() - t0) / 60.0, done, new), flush=True)
        if new > done:
            fails = 0
        else:
            fails += 1
            print('[supervisor] attempt %d made no progress (fail streak %d)' % (attempt, fails), flush=True)
            if fails >= 6:
                print('[supervisor] 6 consecutive restarts with no progress; stopping', flush=True)
                break
        attempt += 1
        time.sleep(known.grace)
    print('[supervisor] exiting', flush=True)


if __name__ == '__main__':
    main()
