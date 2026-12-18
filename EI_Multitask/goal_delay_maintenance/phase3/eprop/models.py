"""模型构建与配置（从旧训练脚本搬迁）。"""
import json
import torch

from independent_ei_network import IndependentEIConfig, IndependentEINetwork
from . import METHODS, TAGS


class EPropEI(IndependentEINetwork):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.triton_eprop = 1


class EPropIFeedbackEI(EPropEI):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.triton_eprop = 2


def load_config(run_dir):
    from pathlib import Path
    cfg_json = json.loads((Path(run_dir) / 'config.json').read_text(encoding='utf-8'))
    return IndependentEIConfig(**cfg_json)


def build_models(cfg, seed, device, sigma=0.2):
    """各 arm 共享同一初始权重：raw_g 加 N(0, sigma^2)，encoder/readout 默认 xavier。"""
    torch.manual_seed(seed)
    base = IndependentEINetwork(cfg).to(device)
    with torch.no_grad():
        for tag in TAGS:
            getattr(base, 'raw_g_' + tag).add_(sigma * torch.randn_like(getattr(base, 'raw_g_' + tag)))
    models = {}
    for method in METHODS:
        net = IndependentEINetwork(cfg).to(device)
        net.load_state_dict(base.state_dict())
        net.triton_eprop = 1 if method in ('eprop',) else (2 if method == 'eprop_i_feedback' else 0)
        models[method] = net
    return models


def make_optimizer(net, lr, g_lr):
    return torch.optim.Adam([
        {'params': [p for n, p in net.named_parameters() if n.startswith('raw_g_')], 'lr': g_lr},
        {'params': [p for n, p in net.named_parameters() if not n.startswith('raw_g_')], 'lr': lr},
    ])


def raw_grads(net):
    return {t: (getattr(net, 'raw_g_' + t).grad.detach().clone()
                if getattr(net, 'raw_g_' + t).grad is not None
                else torch.zeros_like(getattr(net, 'raw_g_' + t))) for t in TAGS}


def cosine(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    if a.norm() == 0 or b.norm() == 0:
        return float('nan')
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def rel_err(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))
