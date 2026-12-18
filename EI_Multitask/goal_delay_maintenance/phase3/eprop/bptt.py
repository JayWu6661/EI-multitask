"""BPTT 参考路径：用同一个可微前向（rate_count 读出）做 autodiff 梯度。

cfg.rate_count=True 时，net(x) 的读出特征是 task-step 计数率 r，与 e-prop 路径
使用的特征完全一致；因此这里直接对 net(x) 的 masked loss 反传即为对齐的 BPTT。
"""
import torch

from toolkit.training import masked_loss


BPTT_STRATEGY = 'triton'      # Triton 自定义 backward；checkpoint 图反传慢 ~40 倍


def bptt_gradients(net, x, y, mask, generator, paired_baseline=False, generator_seed=None):
    if paired_baseline:
        # 配对基线：x=0、同噪声种子，no_grad 求每 task step 的计数率，再在读出前减掉
        assert generator_seed is not None, 'paired_baseline 需要 generator_seed'
        ft = []
        with torch.no_grad():
            net(torch.zeros_like(x),
                generator=torch.Generator(device=x.device).manual_seed(generator_seed),
                strategy=BPTT_STRATEGY, feature_trace=ft, run_readout=False)
        baseline = torch.stack(ft, 0)
        pred = net(x,
                   generator=torch.Generator(device=x.device).manual_seed(generator_seed),
                   strategy=BPTT_STRATEGY, feature_baseline=baseline)
    else:
        pred = net(x, generator=generator, strategy=BPTT_STRATEGY)
    loss = masked_loss(pred, y, mask)
    loss.backward()
    return pred, loss


def task_rate_features(net, x, generator):
    """可微的 task-step 平均计数率特征 [T, b, n_e]（与 eprop count 模式同定义）。"""
    from ei_independent_triton import unroll_history_grad
    c = net.cfg
    b = x.shape[1]
    state = net.initial_state(b, generator)
    gs = net.couplings()
    relu = getattr(c, 'input_rect', 'softplus') == 'relu'
    scale = c.input_hz * c.dt / 1000 * net.external_g
    feats, tail = [], None
    for t in range(len(x)):
        z = net.encoder_preactivation(x[t])
        active = x[t].abs().sum(-1, keepdim=True) > 0
        drive = (z.relu() if relu else torch.nn.functional.softplus(z)) * scale * active + net.tonic
        parts = []
        for start in range(0, net.micro_steps, c.checkpoint_steps):
            count = min(c.checkpoint_steps, net.micro_steps - start)
            bg = net.background(count, b, generator)
            state, _, hist, tail = unroll_history_grad(state, drive.unsqueeze(0) + bg, gs, c, tail)
            parts.append(hist)
        H = torch.cat(parts, 0)
        feats.append(H[:, 5].mean(0)[:, :c.n_e] * (1000.0 / c.dt) / 25.0)
    return torch.stack(feats)
