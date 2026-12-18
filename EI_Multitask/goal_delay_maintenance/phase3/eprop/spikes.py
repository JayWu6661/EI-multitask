"""替代梯度 psi（对齐官方 models.py 的 pseudo_derivative / SpikeFunction 语义）。

官方:  psi = dampening_factor * max(0, 1 - |v_scaled|),  v_scaled = (v - thr)/thr
本模型: 原实现用 sigmoid surrogate（surrogate_width / surrogate_gain），
        这里统一成一个函数，供 traces/learning/自检共享；数值与旧实现逐元素一致。
"""
import torch


def spike_psi(candidate, v_th, width, gain, active):
    """返回替代梯度 psi（与旧实现完全相同的公式）。

    candidate: [..., N] 膜电位候选值（已含不应期处理前的积分结果）
    active:    [..., N] 0/1，refractory == 0 时为 1
    """
    q = ((candidate - v_th) / width).sigmoid()
    return gain / width * q * (1.0 - q) * active


def spike_mask(candidate, v_th):
    """前向硬脉冲（Heaviside），供参考实现与自检使用。"""
    return (candidate >= v_th).to(candidate.dtype)
