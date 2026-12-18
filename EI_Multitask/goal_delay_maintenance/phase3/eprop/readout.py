"""读出：task-step 计数率 / EMA 两种 r 的定义与损失、性能。"""
import torch

from toolkit.training import masked_loss, performance


def step_rate_from_history(H, n_e, dt):
    """H: [micro, 10, b, N] 逐微步状态历史 -> task-step 计数率 [b, N]（25Hz 单位）。"""
    return H[:, 5].mean(0) * (1000.0 / dt) / 25.0


def ema_rate(state):
    """旧口径：state[9] 的 EMA 率状态（25Hz 单位）。"""
    return state[9]


def trial_performance(pred, y_loc):
    return float(performance(pred, y_loc))


__all__ = ['masked_loss', 'performance', 'step_rate_from_history', 'ema_rate', 'trial_performance']
