"""EI_Multitask toolkit：训练/分析的唯一实现入口。"""
# S1 = runtime + avalanche；S2 起收敛 training；旧模块后续以薄壳转发。
from . import avalanche as avalanche_api
from .runtime import (
    ExperimentRuntime,
    Recording,
    RuntimeConfig,
    avalanche_sizes,
    TRACE_NAMES,
)

__all__ = ["avalanche_api", "ExperimentRuntime", "Recording", "RuntimeConfig", "avalanche_sizes", "TRACE_NAMES"]
