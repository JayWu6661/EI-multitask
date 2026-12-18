"""Chain-rule check for the couplings, by finite difference.

validate_triton.py compares Triton against the eager autograd, so a mistake shared
by both paths would go unnoticed.  Differentiating the true (hard-threshold)
forward does not help either: its derivative is discontinuous, while the backward
deliberately implements a surrogate.  The correct reference is a finite difference
of a forward whose spike is the smooth surrogate itself; then the two must agree.

Run:  python validate_grad.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pytorch'))
import torch
from ei_network import EIConfig, EINetwork

NAMES = ('g_ee', 'g_ie', 'g_ei', 'g_ii')
EPS = 1e-6


def _soft_spike(cand, cfg):
    # Must mirror ei_network.surrogate_spike: the local Jacobian gain scales the
    # soft term, so both autograd and the finite difference see the shipped slope.
    return cfg.surrogate_gain * torch.sigmoid((cand - cfg.v_th) / cfg.surrogate_width)


def _step_soft(net, state, external, gs, smooth):
    """EINetwork._step_traceable, with the spike value switchable to the surrogate."""
    c = net.cfg
    v, xe, xi, ge, gi, s, ref, rd, rr = state
    gee, gie, gei, gii = gs
    se, si = s[:, :c.n_e], s[:, c.n_e:]
    de = torch.cat([(se * gee).sum(-1, keepdim=True).expand(-1, c.n_e),
                    (se * gie).sum(-1, keepdim=True).expand(-1, c.n_i)], -1)
    di = torch.cat([(si * gei).sum(-1, keepdim=True).expand(-1, c.n_e),
                    (si * gii).sum(-1, keepdim=True).expand(-1, c.n_i)], -1)
    xe = net.a_de * xe + de + external
    xi = net.a_di * xi + di
    ge = net.a_r * ge + (1 - net.a_r) * xe / c.tau_de
    gi = net.a_r * gi + (1 - net.a_r) * xi / c.tau_di
    refractory = ref > 0
    cand = v + c.dt * ((c.v_rest - v) / net.tau_mem - v * ge + (c.v_rest - v) * gi)
    cand = torch.where(refractory, c.v_reset, cand)
    spike = _soft_spike(cand, c) if smooth else (cand >= c.v_th).to(cand.dtype)
    s = spike * (~refractory)
    fired = (cand >= c.v_th) & (~refractory)
    v = torch.where(fired, c.v_reset, cand)
    ref = torch.where(fired, net.ref_steps, (ref - 1).clamp_min(0))
    return (v, xe, xi, ge, gi, s, ref,
            net.a_de * rd + s[:, :c.n_e], net.a_r * rr + s[:, :c.n_e])


def check(n_e=6, n_i=3, steps=4, smooth=True, device='cuda'):
    torch.manual_seed(0)
    cfg = EIConfig(n_e=n_e, n_i=n_i, dt=4.0, task_dt=20.0, n_input=5, n_output=4,
                   ref_e=2.0, ref_i=1.0)
    net = EINetwork(cfg).double().to(device)
    n = n_e + n_i

    def initial():
        z = torch.zeros(1, n, dtype=torch.float64, device=device)
        r = torch.zeros(1, n_e, dtype=torch.float64, device=device)
        s = torch.zeros(1, n, dtype=torch.float64, device=device)
        s[:, :n_e // 2] = 1.0
        s[:, n_e:n_e + n_i // 2] = 1.0
        return (torch.full((1, n), -46.0, dtype=torch.float64, device=device),
                torch.full((1, n), 0.06, dtype=torch.float64, device=device),
                torch.full((1, n), 0.06, dtype=torch.float64, device=device),
                torch.full((1, n), 0.30, dtype=torch.float64, device=device),
                torch.full((1, n), 0.20, dtype=torch.float64, device=device),
                s, z.long(), r.clone(), r.clone())

    ext = torch.full((1, n), 0.01, dtype=torch.float64, device=device)
    W = torch.randn(1, n, dtype=torch.float64, device=device)

    def loss():
        state, acc = initial(), 0
        gs = net.couplings()
        for _ in range(steps):
            state = _step_soft(net, state, ext, gs, smooth)
            acc = acc + (state[0] * W).sum()
        return acc

    params = [getattr(net, 'raw_' + k) for k in NAMES]
    for p in params:
        p.requires_grad_(True)
    reported = []
    grads = torch.autograd.grad(loss(), params)
    for name, p, gr in zip(NAMES, params, grads):
        base = p.detach().clone()
        numeric = torch.zeros_like(p)
        for i in range(p.numel()):
            p.data = base.clone(); p.data.view(-1)[i] += EPS; plus = loss().item()
            p.data = base.clone(); p.data.view(-1)[i] -= EPS; minus = loss().item()
            numeric.view(-1)[i] = (plus - minus) / (2 * EPS)
        p.data = base
        exact = gr.detach().flatten()
        num = numeric.flatten()
        rel = ((exact - num).abs() / num.abs().clamp_min(1e-9)).max().item()
        reported.append((name, exact.abs().max().item(), num.abs().max().item(), rel))
    return reported


if __name__ == '__main__':
    for steps in (1, 2, 4, 8):
        print('=== finite difference vs autograd, %d microsteps, smooth surrogate ===' % steps)
        print('%-6s %16s %16s %10s' % ('param', 'autograd dL/draw', 'central diff', 'max rel err'))
        worst = 0.0
        for name, a, b, rel in check(steps=steps):
            worst = max(worst, rel)
            print('%-6s %16.6e %16.6e %10.2e' % (name, a, b, rel))
        # surrogate_gain=0.01 shrinks the gradient ~100x, so float64 central
        # differences land near 4e-6 rather than 1e-9.  A real chain-rule error is
        # orders of magnitude larger than this bound.
        assert worst < 1e-4, 'chain rule check failed at T=%d (rel %.2e)' % (steps, worst)
        print('  OK (worst relative error %.2e)\n' % worst)
    print('all chain-rule checks passed')
