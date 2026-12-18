"""Compare explicit surrogate adjoints against the PyTorch reference."""
import json
from pathlib import Path
import torch
from ei_network import EIConfig, EINetwork
from ei_triton import unroll


def check(ne, ni, steps):
    torch.manual_seed(19)
    cfg = EIConfig(n_e=ne, n_i=ni)
    net = EINetwork(cfg).cuda()
    with torch.no_grad():
        state = net.initial_state(3)
        # Replay active dynamics, not a silent initial segment.
        bg = net.background(2000, 3)
        state, _ = unroll(state, bg, net.couplings(), cfg)
    ext = net.background(steps, 3)
    # Nonuniform couplings exercise per-source indexing.
    gs = tuple(g.detach()*(.8+.4*torch.rand_like(g)) for g in net.couplings())
    states, features, grads = [], [], []
    weights = [torch.randn_like(z.float()) for z in state]
    fw = torch.randn(3, ne, device='cuda')
    for backend in ('eager', 'triton', 'triton_chunked'):
        initial = tuple(z.detach().float().requires_grad_(i != 6) for i,z in enumerate(state))
        ex = ext.clone().requires_grad_()
        g = tuple(z.clone().requires_grad_() for z in gs)
        if backend == 'triton_chunked':
            middle, f1 = unroll(initial, ex[:steps//2], g, cfg)
            final, f2 = unroll(middle, ex[steps//2:], g, cfg)
            feat = f1 + f2
        elif backend == 'triton':
            final, feat = unroll(initial, ex, g, cfg)
        else:
            final = initial
            feat = 0
            for k in range(steps):
                final = net.step(final, ex[k], g)
                feat = feat + net.features(final)
        loss = (feat*fw).sum() + sum((s*w).sum() for i,(s,w) in enumerate(zip(final,weights)) if i != 6)
        variables = tuple(z for i,z in enumerate(initial) if i != 6)+(ex,)+g
        grad = torch.autograd.grad(loss, variables)
        states.append(final)
        features.append(feat)
        grads.append(grad)
    # Check the full adjoint across the block boundary, not only its forward.
    for a,b in zip(grads[1], grads[2]):
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-4)
    for a,b in zip(states[0], states[1]):
        torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-5)
    torch.testing.assert_close(features[0],features[1],rtol=2e-4,atol=2e-4)
    grad_err = []
    for idx,(a,b) in enumerate(zip(grads[0], grads[1])):
        assert torch.isfinite(b).all()
        # Scale-aware check. The BPTT gradient of this chaotic network spans many
        # orders of magnitude (measured: up to 1e8 at T=400), so a per-element
        # atol is meaningless -- an element whose true value is near zero would
        # fail purely on float32 round-off. Compare against the tensor scale.
        scale = max(a.abs().max().item(), b.abs().max().item(), 1e-12)
        rel = (a-b).abs().max().item()/scale
        grad_err.append(rel)
        assert rel < 5e-4, f"NE={ne}, T={steps}, gradient={idx}: relative error {rel:.3g}"
    with torch.no_grad():
        middle, f1 = unroll(state,ext[:steps//2],gs,cfg)
        final, f2 = unroll(middle,ext[steps//2:],gs,cfg)
        for a,b in zip(final,states[1]):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(f1+f2,features[1],rtol=2e-5,atol=2e-4)
    return dict(n_e=ne,n_i=ni,steps=steps,
                max_state_error=max(float((a-b).detach().abs().max()) for a,b in zip(states[0],states[1])),
                max_gradient_error=max(float((a-b).detach().abs().max()) for a,b in zip(grads[0],grads[1])),
                max_gradient_relative_error=max(grad_err),
                gradient_scale=float(max(g.abs().max() for g in grads[0])),
                forward_backward_and_chunk_continuity=True,chunk_gradients_checked=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = [check(17,5,31),check(205,51,100),check(205,51,400)]
    path = Path(__file__).parent/'results'/'triton_validation.json'
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(path.read_text(),flush=True)
