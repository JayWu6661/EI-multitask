"""兼容入口（旧路径）：实现已迁到 eprop/ 包。

- 训练入口: python train_eprop_compare.py ...  -> eprop.cli.main
- 兼容旧分析脚本: 重新导出 load_config / training_gradients / online_eprop /
  evaluate / raw_grads / TAGS / METHODS / build_models / make_optimizer 等。
旧实现归档于 legacy/train_eprop_compare_pre_refactor.py。
"""
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT.parents[1]))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from toolkit.training import (  # noqa: E402
    task_hp, generate_trials, tensors, masked_loss, performance, clip_gradients)
from independent_ei_network import IndependentEIConfig, IndependentEINetwork  # noqa: E402

from eprop import ALGORITHM, EPROP, LABELS, METHODS, TAGS  # noqa: E402
from eprop.bptt import bptt_gradients  # noqa: E402
from eprop.cli import main  # noqa: E402
from eprop.hemostasis import FiringRateHomeostasis  # noqa: E402
from eprop.learning import EpropOptions, eprop_gradients  # noqa: E402
from eprop.models import (  # noqa: E402
    EPropEI, EPropIFeedbackEI, build_models, cosine, load_config, make_optimizer,
    raw_grads, rel_err)
from eprop.tasks import evaluate  # noqa: E402


def online_eprop(net, x, y, mask, generator=None, i_feedback=False, **kw):
    """旧签名兼容：把关键字参数/网络属性翻译成 EpropOptions。"""
    reg = float(kw.get('firing_homeo_reg', 0.0) or 0.0)
    grad_w = float(kw.get('fr_grad_weight', 0.0) or 0.0)
    fr = None
    if reg > 0 or grad_w > 0:
        fr = FiringRateHomeostasis(
            net.cfg.n_e, net.cfg.n_i,
            target_e_hz=float(kw.get('firing_homeo_target_e_hz', 15.0)),
            target_i_hz=float(kw.get('firing_homeo_target_i_hz', 20.0)),
            lambda_f=float(kw.get('firing_homeo_lambda', 0.98)),
            only_e=bool(kw.get('firing_homeo_only_e', False)),
            grad_weight=grad_w)
    opts = EpropOptions(
        eprop_gamma=float(kw.get('eprop_gamma', getattr(net, '_eprop_gamma', 0.99))),
        task_loss_weight=float(kw.get('task_loss_weight', getattr(net, '_task_loss_weight', 1.0))),
        i_feedback=bool(i_feedback),
        i_grad_scale=float(getattr(net, '_i_grad_scale', 1.0)),
        fr=fr,
        fr_penalty_weight=reg)
    return eprop_gradients(net, x, y, mask, generator, options=opts,
                           steady_pool=kw.get('steady_pool'))


def training_gradients(net, method, x, y, mask, generator, strategy='triton', trial=None, **kw):
    if method == 'bptt':
        return bptt_gradients(net, x, y, mask, generator)
    return online_eprop(net, x, y, mask, generator,
                        i_feedback=(method == 'eprop_i_feedback'), **kw)


if __name__ == '__main__':
    main()
