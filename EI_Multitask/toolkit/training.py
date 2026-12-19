"""训练公共件（单一实现）：任务超参、损失、性能、张量、优化器分组、梯度裁剪、评测。"""
# 与 train_ei.py 的对应函数逐字一致；唯一差异 = optimizer_for 多一个 extra 参数（用于 tau_di_raw）。
import os
import numpy as np
import torch
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]          # EI_Multitask/ 的父目录（= 仓库根）
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pytorch'))
from config import get_default_hp                   # noqa: E402
from task import rules_dict                         # noqa: E402

# 任务时间轴选择：TASK_SET=long（默认，原 task.py）| short（task_shorter.py，三阶段各减半）
TASK_SET = os.environ.get('TASK_SET', 'long').strip().lower()
if TASK_SET.startswith('short'):
    from task_shorter import generate_trials         # noqa: E402
else:
    from task import generate_trials                 # noqa: E402


def task_hp(seed=1):
    hp = get_default_hp('all')
    hp['rng'] = np.random.RandomState(seed)
    return hp


def masked_loss(prediction, target, mask):
    n = prediction.shape[-1]
    return ((prediction.reshape(-1, n) - target.reshape(-1, n)) * mask.reshape(-1, n)).square().mean()


def performance(prediction, locations):
    y = prediction[-1].detach().cpu().numpy()
    pref = np.arange(y.shape[-1] - 1) * 2 * np.pi / (y.shape[-1] - 1)
    angle = np.angle((y[:, 1:] * np.exp(1j * pref)).sum(-1)) % (2 * np.pi)
    target = locations[-1]
    dist = np.abs((angle - target + np.pi) % (2 * np.pi) - np.pi)
    return float(np.where(target < 0, y[:, 0] > .5, (y[:, 0] < .5) & (dist < .2 * np.pi)).mean())


def tensors(trial, device):
    return tuple(torch.as_tensor(a, device=device) for a in (trial.x, trial.y, trial.c_mask))


def optimizer_for(model, lr=1e-3, g_lr=1e-4, extra=()):
    """encoder/readout 用 lr；raw_g* 与 extra 里的参数用 g_lr。"""
    return torch.optim.Adam([
        {'params': list(model.encoder.parameters()) + list(model.readout.parameters()), 'lr': lr},
        {'params': [p for n, p in model.named_parameters() if n.startswith('raw_g') or n in extra], 'lr': g_lr},
    ])


def clip_gradients(model, max_norm=10.0):
    if not np.isfinite(max_norm) or max_norm <= 0:
        raise ValueError('max_grad_norm must be finite and positive')
    params = [(name, p) for name, p in model.named_parameters() if p.grad is not None]
    for name, p in params:
        if not torch.isfinite(p.grad).all():
            raise FloatingPointError(f'non-finite gradient: {name}')
    norm = sum(float(p.grad.detach().double().square().sum()) for _, p in params) ** 0.5
    factor = min(1.0, max_norm / max(norm, 1e-30))
    if factor < 1:
        for _, p in params:
            p.grad.mul_(factor)
    return norm, norm * factor


@torch.no_grad()
def evaluate(model, rules, device, strategy, batches, batch, seed, memory_delay_ms=(),
             eval_pool=None):
    """评测：独立随机流，不推进训练使用的 generator。"""
    hp = task_hp(seed)
    hp['memory_delay_ms'] = memory_delay_ms
    noise = torch.Generator(device=device).manual_seed(seed + 100)
    report = {}
    model.eval()
    for rule in rules:
        scores, losses = [], []
        for b in range(batches):
            if eval_pool is not None:
                # Use the same sequence of initial states for every rule.
                idx = torch.arange(b*batch, (b+1)*batch, device=device) % len(eval_pool[0])
                model.steady_state_override = tuple(t.index_select(0, idx) for t in eval_pool)
            trial = generate_trials(rule, hp, 'random', batch_size=batch)
            x, y, mask = tensors(trial, device)
            pred = model(x, generator=noise, strategy=strategy)
            scores.append(performance(pred, trial.y_loc))
            losses.append(float(masked_loss(pred, y, mask)))
        report[rule] = dict(perf=float(np.mean(scores)), loss=float(np.mean(losses)), trials=batches * batch)
    model.train()
    return report
