"""实验运行时（单一实现）：载 ckpt → 稳态 → rollout → 记录事件与群体轨迹。"""
# 命名：语义名优先，保留领域缩写（ge/gi/xe/xi/dt/ms/hz/tau_*）。
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

# 模型 state 元组的槽位（与 IndependentEINetwork 的 10 元组一致；只读，不改索引）
STATE_MEMBRANE = 0
STATE_EXC_CONDUCTANCE = 3
STATE_INH_CONDUCTANCE = 4
STATE_SPIKES = 5
STATE_RATE = 9

TRACE_NAMES = ("exc_membrane", "inh_membrane", "exc_conductance", "inh_conductance",
               "exc_input", "inh_input", "leak")


@dataclass
class RuntimeConfig:
    """一次测量的全部参数（无隐式全局状态）。"""
    checkpoint_path: str
    dt: float = 0.5                      # 积分步长 (ms)
    trials: int = 8                      # 独立试次数
    duration_ms: float = 3000.0          # 录制时长 (ms)
    warmup_ms: float = 3000.0            # 稳态预热 (ms)
    seed: int = 7
    trace_interval_ms: float = 1.0       # 轨迹采样间隔 (ms)
    device: Optional[str] = None         # None -> cuda 可用则 cuda


@dataclass
class Recording:
    """一次 rollout 的结果。事件时间列是微步索引：t_ms = micro_step * dt。"""
    spike_events_exc: np.ndarray         # (n, 3) -> trial, neuron, micro_step
    spike_events_inh: np.ndarray
    traces: Dict[str, np.ndarray]        # 每个 trace_interval_ms 一个采样
    dt: float
    duration_ms: float
    trials: int
    micro_steps: int
    n_exc: int
    n_inh: int
    tau_di_ms: float

    def firing_rates(self) -> Dict[str, float]:
        duration_s = self.duration_ms / 1000.0 * self.trials
        return {
            "exc_hz": float(len(self.spike_events_exc) / (duration_s * self.n_exc)),
            "inh_hz": float(len(self.spike_events_inh) / (duration_s * self.n_inh)),
        }

    def input_current_means(self) -> Dict[str, float]:
        """单位 mV/ms：兴奋/抑制/漏电/净输入。"""
        exc = float(self.traces["exc_input"].mean())
        inh = float(self.traces["inh_input"].mean())
        return {"exc_input": exc, "inh_input": inh, "leak": float(self.traces["leak"].mean()),
                "net_input": exc + inh}

    def membrane_means_mv(self) -> Dict[str, float]:
        return {"exc_membrane_mv": float(self.traces["exc_membrane"].mean()),
                "inh_membrane_mv": float(self.traces["inh_membrane"].mean())}


class ExperimentRuntime:
    """载入一个 ckpt 并做自发态测量。`load_model()` 可重复调用（无 module 级缓存）。"""

    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.cfg = None
        self.gen = None

    # ---- 载入 ----
    def load_model(self):
        from independent_ei_network import IndependentEIConfig, IndependentEINetwork

        checkpoint = torch.load(self.config.checkpoint_path, map_location="cpu", weights_only=False)
        cfg = IndependentEIConfig(**checkpoint["config"])
        cfg.dt = self.config.dt
        model = IndependentEINetwork(cfg)
        if "tau_di_raw" in checkpoint["model"]:
            model.enable_learnable_tau_di()      # 必须在 .to(device) 之前，否则参数留在 CPU（C-2）
        model.load_state_dict(checkpoint["model"], strict=False)
        # ckpt 的 ref_steps 是按训练 dt 存的（persistent buffer 会被 load_state_dict 覆盖）；
        # 换 dt 必须重算，否则不应期从 2 ms 变成 0.04 ms（dt=0.01 时错 50 倍）。
        model.ref_steps.copy_(torch.cat([
            torch.full((cfg.n_e,), round(cfg.ref_e / cfg.dt)),
            torch.full((cfg.n_i,), round(cfg.ref_i / cfg.dt))]).to(model.ref_steps.dtype))
        model = model.to(self.device).eval()
        self.model, self.cfg = model, cfg
        self.gen = torch.Generator(device=self.device).manual_seed(self.config.seed)
        return model

    # ---- 稳态 ----
    def settle(self):
        if self.model is None:
            self.load_model()
        state, info = self.model.settle(self.config.trials, self.gen, warmup_ms=self.config.warmup_ms)
        return state, info

    # ---- rollout + 记录 ----
    @torch.no_grad()
    def rollout(self, state=None, zero_task_input: bool = True) -> Recording:
        if self.model is None:
            self.load_model()
        model, cfg = self.model, self.cfg
        if state is None:
            state, _ = self.settle()
        couplings = model.couplings()
        n_exc, n_inh = cfg.n_e, cfg.n_i
        micro_per_task = int(model.micro_steps)
        sample_every = max(1, int(round(self.config.trace_interval_ms / cfg.dt)))
        spike_events_exc, spike_events_inh = [], []
        traces = {name: [] for name in TRACE_NAMES}
        micro_step = 0
        n_task_steps = int(round(self.config.duration_ms / cfg.task_dt))
        for _ in range(n_task_steps):
            background = model.background(micro_per_task, self.config.trials, self.gen)  # 零任务输入：只给泊松背景
            for k in range(micro_per_task):
                state = model.step(state, background[k], couplings)
                spikes = state[STATE_SPIKES]
                fired_exc = spikes[:, :n_exc].nonzero(as_tuple=False)
                if fired_exc.numel():
                    spike_events_exc.append(torch.cat(
                        [fired_exc.cpu(), torch.full((fired_exc.shape[0], 1), micro_step, dtype=torch.long)], 1))
                fired_inh = spikes[:, n_exc:].nonzero(as_tuple=False)
                if fired_inh.numel():
                    spike_events_inh.append(torch.cat(
                        [fired_inh.cpu(), torch.full((fired_inh.shape[0], 1), micro_step, dtype=torch.long)], 1))
                if micro_step % sample_every == 0:
                    membrane = state[STATE_MEMBRANE]
                    exc_cond = state[STATE_EXC_CONDUCTANCE][:, :n_exc]
                    inh_cond = state[STATE_INH_CONDUCTANCE][:, :n_exc]
                    exc_v = membrane[:, :n_exc]
                    traces["exc_membrane"].append(float(exc_v.mean()))
                    traces["inh_membrane"].append(float(membrane[:, n_exc:].mean()))
                    traces["exc_conductance"].append(float(exc_cond.mean()))
                    traces["inh_conductance"].append(float(inh_cond.mean()))
                    traces["exc_input"].append(float((-exc_v * exc_cond).mean()))
                    traces["inh_input"].append(float(((cfg.v_rest - exc_v) * inh_cond).mean()))
                    traces["leak"].append(float(((cfg.v_rest - exc_v) / cfg.tau_e).mean()))
                micro_step += 1
        cat = lambda chunks: (torch.cat(chunks, 0).numpy().astype(np.int32)
                              if chunks else np.zeros((0, 3), dtype=np.int32))
        tau_di_raw = getattr(model, "tau_di_raw", None)
        return Recording(
            spike_events_exc=cat(spike_events_exc),
            spike_events_inh=cat(spike_events_inh),
            traces={name: np.asarray(values, dtype=np.float64) for name, values in traces.items()},
            dt=float(cfg.dt), duration_ms=float(self.config.duration_ms), trials=int(self.config.trials),
            micro_steps=micro_step, n_exc=int(n_exc), n_inh=int(n_inh),
            tau_di_ms=float(torch.exp(tau_di_raw)) if tau_di_raw is not None else float(cfg.tau_di),
        )


def avalanche_sizes(spike_events, dt, trials, n_neurons, duration_ms, bin_ms=None):
    """兼容入口：委托给 toolkit.avalanche 的单一实现（每 trial 单独切、再合并）。"""
    from .avalanche import avalanche_sizes_from_events
    return avalanche_sizes_from_events(spike_events, dt, trials, n_neurons, duration_ms, bin_ms)
def measure_per_microstep(model, state, duration_ms, trials, generator):
    """逐微步测量（raster_plot 与旧分析脚本的公共口径）：trial0 脉冲矩阵 + 逐微步率 + E/I/漏电输入。"""
    n_exc = model.cfg.n_e
    spikes_exc, spikes_inh, rates_exc, rates_inh = [], [], [], []
    exc_input, inh_input, leak = [], [], []
    with torch.no_grad():
        for _ in range(int(round(duration_ms / model.cfg.dt))):
            background = model.background(1, trials, generator)
            state = model.step(state, background[0], None)
            spikes = state[STATE_SPIKES]
            spikes_exc.append(spikes[0, :n_exc].cpu().numpy())
            spikes_inh.append(spikes[0, n_exc:].cpu().numpy())
            rates_exc.append(float(spikes[:, :n_exc].mean()))
            rates_inh.append(float(spikes[:, n_exc:].mean()))
            membrane = state[STATE_MEMBRANE][:, :n_exc]
            exc_cond = state[STATE_EXC_CONDUCTANCE][:, :n_exc]
            inh_cond = state[STATE_INH_CONDUCTANCE][:, :n_exc]
            exc_input.append(float((-membrane * exc_cond).mean()))
            inh_input.append(float(((model.cfg.v_rest - membrane) * inh_cond).mean()))
            leak.append(float(((model.cfg.v_rest - membrane) / model.cfg.tau_e).mean()))
    return {
        "spikes_trial0_exc": np.asarray(spikes_exc, dtype=np.float32),   # (n_steps, n_exc)
        "spikes_trial0_inh": np.asarray(spikes_inh, dtype=np.float32),   # (n_steps, n_inh)
        "rates_exc": rates_exc,
        "rates_inh": rates_inh,
        "exc_input": exc_input,
        "inh_input": inh_input,
        "leak": leak,
    }