"""Optional CUDA microstep backend, with an explicit surrogate adjoint.

One program owns a batch element. Reset and refractory decisions are detached,
exactly as in EINetwork.step. First-order float32 gradients only.
"""
import math
import torch
import triton as tr
import triton.language as tl
from torch.autograd.function import once_differentiable


@tr.jit
def _membrane_step(v, ge, gi, tau, REST: tl.constexpr, DT: tl.constexpr):
    # Same frozen-conductance solution and local Jacobian as ei_network.membrane_step.
    leak_i = tl.div_rn(1.0, tau) + gi
    lam = leak_i + ge
    equilibrium = tl.div_rn(REST * leak_i, lam)
    decay = tl.exp(-DT * lam)
    offset = (v - equilibrium) * decay
    gain = tl.div_rn(1.0 - decay, lam)
    d_ge = -equilibrium * gain - DT * offset
    d_gi = (REST - equilibrium) * gain - DT * offset
    return equilibrium + offset, decay, d_ge, d_gi


@tr.jit
def _forward(S, X, G, H, O, F, N: tl.constexpr, E: tl.constexpr,
             B: tl.constexpr, T: tl.constexpr, K: tl.constexpr,
             DT: tl.constexpr, TE: tl.constexpr, TI: tl.constexpr,
             DE: tl.constexpr, DI: tl.constexpr, R: tl.constexpr,
             REST: tl.constexpr, TH: tl.constexpr, RESET: tl.constexpr,
             RE: tl.constexpr, RI: tl.constexpr, SCALE: tl.constexpr,
             SAVE: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, K)
    m = j < N
    e = j < E
    base = b * N + j
    stride = B * N
    v = tl.load(S + base, m, 0)
    xe = tl.load(S + stride + base, m, 0)
    xi = tl.load(S + 2*stride + base, m, 0)
    ge = tl.load(S + 3*stride + base, m, 0)
    gi = tl.load(S + 4*stride + base, m, 0)
    s = tl.load(S + 5*stride + base, m, 0)
    ref = tl.load(S + 6*stride + base, m, 0)
    rd = tl.load(S + 7*stride + base, m, 0)
    rr = tl.load(S + 8*stride + base, m, 0)
    g0 = tl.load(G + j, m, 0)
    g1 = tl.load(G + N + j, m, 0)
    ade: tl.constexpr = math.exp(-DT/DE)
    adi: tl.constexpr = math.exp(-DT/DI)
    ar: tl.constexpr = math.exp(-DT/R)
    feat = tl.full((K,), 0, tl.float32)
    for t in range(T):
        if SAVE:
            p = H + t*9*stride + base
            tl.store(p, v, m)
            tl.store(p+stride, xe, m)
            tl.store(p+2*stride, xi, m)
            tl.store(p+3*stride, ge, m)
            tl.store(p+4*stride, gi, m)
            tl.store(p+5*stride, s, m)
            tl.store(p+6*stride, ref, m)
            tl.store(p+7*stride, rd, m)
            tl.store(p+8*stride, rr, m)
        ee = tl.sum(tl.where(e & m, s*g0, 0), 0)
        ie = tl.sum(tl.where(e & m, s*g1, 0), 0)
        ei = tl.sum(tl.where((~e) & m, s*g0, 0), 0)
        ii = tl.sum(tl.where((~e) & m, s*g1, 0), 0)
        xe = ade*xe + tl.where(e, ee, ie) + tl.load(X+t*stride+base, m, 0)
        xi = adi*xi + tl.where(e, ei, ii)
        ge = ar*ge + (1-ar)*xe/DE
        gi = ar*gi + (1-ar)*xi/DI
        cand, decay, d_ge, d_gi = _membrane_step(v, ge, gi, tl.where(e, TE, TI), REST, DT)
        cand = tl.where(ref > 0, RESET, cand)
        s = ((cand >= TH) & (ref <= 0) & m).to(tl.float32)
        v = tl.where(s > 0, RESET, cand)
        ref = tl.where(s > 0, tl.where(e, RE, RI), tl.maximum(ref-1, 0))
        rd = ade*rd + tl.where(e, s, 0)
        rr = ar*rr + tl.where(e, s, 0)
        feat += (rd-rr)/SCALE
    p = O + base
    tl.store(p, v, m)
    tl.store(p+stride, xe, m)
    tl.store(p+2*stride, xi, m)
    tl.store(p+3*stride, ge, m)
    tl.store(p+4*stride, gi, m)
    tl.store(p+5*stride, s, m)
    tl.store(p+6*stride, ref, m)
    tl.store(p+7*stride, rd, m)
    tl.store(p+8*stride, rr, m)
    tl.store(F+b*E+j, feat, e)


@tr.jit
def _backward(H, X, G, DO, DF, DS, DX, DG,
              N: tl.constexpr, E: tl.constexpr, B: tl.constexpr,
              T: tl.constexpr, K: tl.constexpr,
              DT: tl.constexpr, TE: tl.constexpr, TI: tl.constexpr,
              DE: tl.constexpr, DI: tl.constexpr, R: tl.constexpr,
              REST: tl.constexpr, TH: tl.constexpr, RESET: tl.constexpr,
              WIDTH: tl.constexpr, GAIN: tl.constexpr, SCALE: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, K)
    m = j < N
    e = j < E
    base = b*N+j
    stride = B*N
    lv = tl.load(DO+base, m, 0)
    lxe = tl.load(DO+stride+base, m, 0)
    lxi = tl.load(DO+2*stride+base, m, 0)
    lge = tl.load(DO+3*stride+base, m, 0)
    lgi = tl.load(DO+4*stride+base, m, 0)
    ls = tl.load(DO+5*stride+base, m, 0)
    ld = tl.load(DO+7*stride+base, m, 0)
    lr = tl.load(DO+8*stride+base, m, 0)
    lf = tl.load(DF+b*E+j, e, 0)/SCALE
    g0 = tl.load(G+j, m, 0)
    g1 = tl.load(G+N+j, m, 0)
    dg0 = tl.full((K,), 0, tl.float32)
    dg1 = tl.full((K,), 0, tl.float32)
    ade: tl.constexpr = math.exp(-DT/DE)
    adi: tl.constexpr = math.exp(-DT/DI)
    ar: tl.constexpr = math.exp(-DT/R)
    for reverse in range(T):
        t = T-1-reverse
        p = H+t*9*stride+base
        v = tl.load(p, m, 0)
        xe = tl.load(p+stride, m, 0)
        xi = tl.load(p+2*stride, m, 0)
        ge = tl.load(p+3*stride, m, 0)
        gi = tl.load(p+4*stride, m, 0)
        s = tl.load(p+5*stride, m, 0)
        ref = tl.load(p+6*stride, m, 0)
        ee = tl.sum(tl.where(e & m, s*g0, 0), 0)
        ie = tl.sum(tl.where(e & m, s*g1, 0), 0)
        ei = tl.sum(tl.where((~e) & m, s*g0, 0), 0)
        ii = tl.sum(tl.where((~e) & m, s*g1, 0), 0)
        xe = ade*xe+tl.where(e, ee, ie)+tl.load(X+t*stride+base, m, 0)
        xi = adi*xi+tl.where(e, ei, ii)
        ge = ar*ge+(1-ar)*xe/DE
        gi = ar*gi+(1-ar)*xi/DI
        cand, decay, d_ge, d_gi = _membrane_step(v, ge, gi, tl.where(e, TE, TI), REST, DT)
        cand = tl.where(ref > 0, RESET, cand)
        fired = (cand >= TH) & (ref <= 0)
        ld += lf
        lr -= lf
        ls += tl.where(e, ld+lr, 0)
        # logistic surrogate slope denominator; mirrors ei_network.surrogate_spike
        sg = 1.0/(1.0+tl.exp(-(cand-TH)/WIDTH))
        denom = WIDTH/(sg*(1.0-sg))
        lc = tl.where(ref <= 0, tl.where(fired, 0, lv)+tl.div_rn(ls, denom)*GAIN, 0)
        lv = lc * decay
        lge += lc * d_ge
        lgi += lc * d_gi
        lxe += lge*(1-ar)/DE
        lxi += lgi*(1-ar)/DI
        tl.store(DX+t*stride+base, lxe, m)
        ex = tl.sum(tl.where(e & m, lxe, 0), 0)
        ix = tl.sum(tl.where((~e) & m, lxe, 0), 0)
        ey = tl.sum(tl.where(e & m, lxi, 0), 0)
        iy = tl.sum(tl.where((~e) & m, lxi, 0), 0)
        # Coupling layout (ei_network.py: "g_ie is E->I, g_ei is I->E"):
        #   g0 = (g_ee || g_ei) : E-source spikes with E-target / I-target gain
        #   g1 = (g_ie || g_ii) : E-source spikes with I-target / I-target gain
        #   xe receives E-source drive, xi receives I-source drive.
        # Hence E-source neurons (i in E) use ex/ix (adjoints of xe), and
        # I-source neurons (i in I) use ey/iy (adjoints of xi).
        g0_term = tl.where(e, ex, ey)
        g1_term = tl.where(e, ix, iy)
        dg0 += s*g0_term
        dg1 += s*g1_term
        ls = g0*g0_term + g1*g1_term
        lxe *= ade
        lxi *= adi
        lge *= ar
        lgi *= ar
        ld *= ade
        lr *= ar
    p = DS+base
    tl.store(p, lv, m)
    tl.store(p+stride, lxe, m)
    tl.store(p+2*stride, lxi, m)
    tl.store(p+3*stride, lge, m)
    tl.store(p+4*stride, lgi, m)
    tl.store(p+5*stride, ls, m)
    tl.store(p+6*stride, 0., m)
    tl.store(p+7*stride, ld, m)
    tl.store(p+8*stride, lr, m)
    tl.store(DG+b*2*N+j, dg0, m)
    tl.store(DG+b*2*N+N+j, dg1, m)


class _Unroll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, external, couplings, cfg, save):
        b, n = state.shape[1:]
        t = external.shape[0]
        history = torch.empty((t, *state.shape) if save else (1,), device=state.device)
        final = torch.empty_like(state)
        feature = torch.empty((b, cfg.n_e), device=state.device)
        options = dict(N=n, E=cfg.n_e, B=b, T=t, K=tr.next_power_of_2(n),
                       DT=cfg.dt, TE=cfg.tau_e, TI=cfg.tau_i, DE=cfg.tau_de,
                       DI=cfg.tau_di, R=cfg.tau_r, REST=cfg.v_rest,
                       TH=cfg.v_th, RESET=cfg.v_reset,
                       SCALE=25*(cfg.tau_de-cfg.tau_r)/1000)
        _forward[(b,)](state, external, couplings, history, final, feature,
                      **options, RE=math.ceil(cfg.ref_e/cfg.dt),
                      RI=math.ceil(cfg.ref_i/cfg.dt), SAVE=save,
                      enable_fp_fusion=False)
        ctx.save_for_backward(history, external, couplings)
        ctx.options, ctx.width, ctx.gain = options, cfg.surrogate_width, cfg.surrogate_gain
        return final, feature

    @staticmethod
    @once_differentiable
    def backward(ctx, dstate, dfeature):
        history, external, couplings = ctx.saved_tensors
        opts = ctx.options
        ds = torch.empty_like(history[0])
        dx = torch.empty_like(external)
        dg = torch.empty((opts['B'], *couplings.shape), device=external.device)
        _backward[(opts['B'],)](history, external, couplings,
                               dstate.contiguous(), dfeature.contiguous(), ds, dx, dg,
                               **opts, WIDTH=ctx.width, GAIN=ctx.gain, enable_fp_fusion=False)
        return ds, dx, dg.sum(0), None, None


def unroll(state, external, gs, cfg):
    if cfg.readout != 'filtered':
        raise ValueError('Triton currently supports filtered readout only')
    if external.device.type != 'cuda' or external.dtype != torch.float32:
        raise ValueError('Triton requires CUDA float32')
    padded = list(state[:7]) + [torch.nn.functional.pad(s, (0, cfg.n_i)) for s in state[7:]]
    packed = torch.stack(padded).contiguous()
    gee, gie, gei, gii = gs
    g = torch.stack((torch.cat((gee, gei)), torch.cat((gie, gii)))).contiguous()
    save = torch.is_grad_enabled() and any(z.requires_grad for z in (packed, external, g))
    final, feature = _Unroll.apply(packed, external.contiguous(), g, cfg, save)
    result = tuple(final[i] for i in range(6)) + (final[6].detach(), final[7,:,:cfg.n_e], final[8,:,:cfg.n_e])
    return result, feature
