"""雪崩统计（单一实现）：平均 ISI 箱宽切雪崩 + KS/Vuong 幂律检验。"""
# 相对旧实现：min_tail 入口抬到 50；Vuong 只留 _vuong 一处；新增 verdict 字段（|z|<2 判不可区分）。
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

MIN_TAIL_FLOOR = 50          # 与 _loglik 内部门槛一致
ZETA_TAIL = 200000           # 保留旧值以保证数值一致（优化留待后续切片）


def mean_isi(rate_hz: float, n_neurons: int) -> float:
    """池化平均 ISI（ms）——雪崩箱宽的参考口径。"""
    return 1000.0 / (rate_hz * n_neurons)


def activity_from_spikes(spike_times_ms: np.ndarray, bin_ms: float, t0: Optional[float] = None) -> np.ndarray:
    """按固定箱宽把脉冲时刻变成群体活动序列（雪崩从这里切）。"""
    times = np.asarray(spike_times_ms, float)
    if t0 is not None:
        times = times[times >= t0] - t0
    if times.size == 0:
        return np.zeros(0)
    n_bins = int(np.ceil((times.max() + 1e-9) / bin_ms))
    activity, _ = np.histogram(times, bins=np.arange(n_bins + 1) * bin_ms)
    return activity.astype(float)


def sizes_from_activity(activity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把活动序列切成雪崩，返回 (sizes, durations)。"""
    activity = np.asarray(activity, float)
    is_active = activity > 0
    sizes, durations = [], []
    index, n_bins = 0, activity.size
    while index < n_bins:
        if is_active[index]:
            end = index
            while end < n_bins and is_active[end]:
                end += 1
            sizes.append(activity[index:end].sum())
            durations.append(end - index)
            index = end
        else:
            index += 1
    return np.asarray(sizes, float), np.asarray(durations, float)


def sizes_from_spikes(spike_times_ms: np.ndarray, bin_ms: float, t0: Optional[float] = None) -> np.ndarray:
    sizes, _ = sizes_from_activity(activity_from_spikes(spike_times_ms, bin_ms, t0))
    return sizes


def branching_ratio(activity: np.ndarray) -> float:
    """分支比 sigma = <A(t+1)> / <A(t)>（只在活动箱上统计）。"""
    activity = np.asarray(activity, float)
    current, following = activity[:-1], activity[1:]
    active = current > 0
    return float(following[active].sum() / current[active].sum()) if active.sum() else float("nan")


def _zeta(alpha: float, xmin: float) -> float:
    k = np.arange(int(xmin), int(xmin) + ZETA_TAIL)
    return float(np.sum(k ** (-alpha)))


def _loglik(x: np.ndarray, kind: str, xmin: float):
    x = np.asarray(x, float)
    x = x[x >= xmin]
    n = x.size
    if n < MIN_TAIL_FLOOR:
        return None
    if kind == "power_law":
        alpha = 1.0 + n / np.sum(np.log(x / (xmin - 0.5)))
        return {"n": n, "par": alpha, "ll_i": -alpha * np.log(x) - np.log(_zeta(alpha, xmin))}
    lam = 1.0 / max(np.mean(x) - xmin + 0.5, 1e-6)
    return {"n": n, "par": lam, "ll_i": np.log(1 - np.exp(-lam)) - lam * (x - xmin)}


def _ks_power_law(x: np.ndarray, xmin: float, alpha: float) -> float:
    x = np.asarray(x, float)
    tail = np.sort(x[x >= xmin])
    n = tail.size
    empirical = np.arange(1, n + 1) / n
    model = 1 - (tail / xmin) ** (-(alpha - 1.0))
    return float(np.max(np.abs(empirical - model)))


def _vuong(sizes: np.ndarray, xmin: float):
    """唯一的 Vuong 实现：返回 None 或 {z, alpha, n}。"""
    power_law = _loglik(sizes, "power_law", xmin)
    exponential = _loglik(sizes, "exponential", xmin)
    if power_law is None or exponential is None:
        return None
    delta = power_law["ll_i"] - exponential["ll_i"]
    n = power_law["n"]
    total = float(delta.sum())
    sd = float(np.sqrt(max(np.mean(delta ** 2) - (total / n) ** 2, 1e-12)))
    return {"z": float(total / (np.sqrt(n) * sd)), "alpha": float(power_law["par"]), "n": int(n)}


def vuong_z(sizes: np.ndarray, xmin: float) -> float:
    """给定 xmin 的 Vuong z（>0 偏向幂律）。"""
    result = _vuong(sizes, xmin)
    return float("nan") if result is None else result["z"]


def zscan(sizes: np.ndarray, xmins: Iterable[float]) -> list[tuple[int, float, float, int]]:
    """Vuong z 随 xmin 的曲线 -> [(xmin, z, alpha, n_tail), ...]。"""
    curve = []
    for xmin in xmins:
        result = _vuong(sizes, xmin)
        if result is None:
            continue
        curve.append((int(xmin), result["z"], result["alpha"], result["n"]))
    return curve


def powerlaw_test(sizes: np.ndarray, xmin_max: int = 30, min_tail: int = 100):
    """KS 最优 xmin + Vuong 检验（幂律 vs 指数）。

    返回 {xmin, alpha, KS, n, z, winner, verdict}；|z| < 2 时 verdict = "indistinguishable"。
    """
    sizes = np.asarray(sizes, float)
    min_tail = max(int(min_tail), MIN_TAIL_FLOOR)
    best = None
    for xmin in range(2, int(xmin_max)):
        fit = _loglik(sizes, "power_law", xmin)
        if fit is None or fit["n"] < min_tail:
            continue
        ks = _ks_power_law(sizes, xmin, fit["par"])
        if best is None or ks < best["KS"]:
            best = {"xmin": xmin, "KS": float(ks), "alpha": float(fit["par"]), "n": int(fit["n"])}
    if best is None:
        return None
    vuong = _vuong(sizes, best["xmin"])
    if vuong is None:
        return None
    best["z"] = vuong["z"]
    best["winner"] = "power law" if best["z"] > 0 else "exponential"     # 旧语义，保持兼容
    best["verdict"] = "indistinguishable" if abs(best["z"]) < 2 else best["winner"]
    return best


def avalanche_sizes_from_events(spike_events: np.ndarray, dt: float, trials: int, n_neurons: int,
                                duration_ms: float, bin_ms: Optional[float] = None) -> np.ndarray:
    """按"每 trial 单独切雪崩再合并"的参考口径，从事件数组 (trial, neuron, micro_step) 得到 sizes。"""
    duration_s = duration_ms / 1000.0 * trials
    rate_hz = len(spike_events) / (duration_s * n_neurons)
    width_ms = mean_isi(rate_hz, n_neurons) if bin_ms is None else float(bin_ms)
    all_sizes = []
    for trial in range(trials):
        times_ms = np.sort(spike_events[spike_events[:, 0] == trial, 2]) * dt
        if times_ms.size == 0:
            continue
        sizes = sizes_from_spikes(times_ms, width_ms, t0=times_ms[0])
        all_sizes.append(sizes)
    return np.concatenate(all_sizes) if all_sizes else np.zeros(0, dtype=float)
