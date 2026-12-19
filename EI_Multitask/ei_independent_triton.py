"""Independent-matrix conductance CUDA backend, with an explicit surrogate adjoint.

One program owns a batch element. Reset and refractory decisions are detached,
exactly as in EINetwork.step. Optional per-block axonal delays read the saved
spike history; the returned spike tail carries delay state across chunks.
First-order float32 gradients only.
"""
import math
from contextvars import ContextVar
import torch
from ei_network import rate_spike_scale, delay_steps  # 单一常量定义（I-5）
import triton as tr
import triton.language as tl
from ei_triton import _membrane_step
from torch.autograd.function import once_differentiable

# Optional experiment observer; absent in production training. It receives only
# detached emitted binary spikes, so it cannot change the surrogate adjoint.
spike_observer = ContextVar('independent_spike_observer', default=None)

@tr.jit
def _stdp_family(V, GE, GI, REF, OLD, NEW, SRC, TAU,
                 EX, EG, EV, ER, BOX, ES, X, Y, PP, PM, TE, TB, XOUT,
                 B: tl.constexpr, N: tl.constexpr, E: tl.constexpr,
                 K: tl.constexpr, W: tl.constexpr, T: tl.constexpr, F: tl.constexpr,
                 DT: tl.constexpr, REST: tl.constexpr, TH: tl.constexpr,
                 WIDTH: tl.constexpr, GAIN: tl.constexpr, AD: tl.constexpr,
                 AR: tl.constexpr, SCALE: tl.constexpr, RATE: tl.constexpr,
                 RS: tl.constexpr, AP: tl.constexpr, AM: tl.constexpr,
                 RHO: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr, PAIR: tl.constexpr):
    # 一个 program 持有一个目标细胞的所有输入，跨微步保留状态。
    row = tl.program_id(0)
    b, j = row // N, row % N
    i = tl.arange(0, W)
    valid = i < K
    o = row * K + i
    ex = tl.load(EX + o, valid, 0.)
    eg = tl.load(EG + o, valid, 0.)
    ev = tl.load(EV + o, valid, 0.)
    er = tl.load(ER + o, valid, 0.)
    box = tl.full((W,), 0., tl.float32)
    es = tl.full((W,), 0., tl.float32)
    tau = tl.load(TAU + j)
    if F == 2:
        source = tl.load(SRC + o, valid, 0.)
    if F == 0:
        edge = (b * E + j) * E + i
        ee = valid & (j < E)
        x = tl.load(X + b * E + i, valid, 0.)
        y = tl.load(Y + b * E + j, j < E, 0.)
        pp = tl.load(PP + edge, ee, 0.)
        pm = tl.load(PM + edge, ee, 0.)
        if not PAIR:
            te = tl.load(TE + edge, ee, 0.)
            tb = tl.full((W,), 0., tl.float32)
    for s in range(T):
        base = (s * B + b) * N
        r = base + j
        v = tl.load(V + r)
        ge = tl.load(GE + r)
        gi = tl.load(GI + r)
        active = tl.load(REF + r) == 0.
        z = tl.load(NEW + r)
        if F == 0:
            source = tl.load(OLD + base + i, valid, 0.)
        if F == 1:
            source = tl.load(OLD + base + E + i, valid, 0.)
        ex = AD * ex + source
        eg = AR * eg + SCALE * ex
        cand, decay, d_ge, d_gi = _membrane_step(v, ge, gi, tau, REST, DT)
        d_g = d_gi if F == 1 else d_ge
        ev = tl.where(active, decay * ev + d_g * eg, 0.)
        q = tl.sigmoid((cand - TH) / WIDTH)
        e = GAIN / WIDTH * q * (1. - q) * ev
        er = RATE * er + RS * e
        box += e
        if F == 0:
            zi = tl.load(NEW + base + i, valid, 0.)
            x, y = AP * x, AM * y
            # Legacy additive pair updates pass RHO=1; post-Adam gates use decaying counts.
            pp = RHO * pp + z * x
            pm = RHO * pm + y * zi
            if not PAIR:
                # 仅 EE 的任务迹：先做非自连接行内配对比较，再归一化倍率。
                total = pp + pm
                avg = tl.sum(tl.where(valid & (i != j), total, 0.), 0) / (E - 1)
                corr = total / (total + avg + EPS)
                direction = (pp - 1.05 * pm) / (pp + 1.05 * pm + EPS)
                u = tl.exp(BS * corr + BD * direction)
                denom = tl.sum(tl.where(valid & (i != j), u, 0.), 0)
                mod = tl.where(i == j, 1., u * (E - 1) / denom)
                te = RATE * te + RS * (mod * e)
                tb += mod * e
            x, y = x + zi, y + z
        ev = tl.where(z == 0., ev, 0.)
        es += tl.where(z == 0., e, 0.)
    tl.store(EX + o, ex, valid)
    tl.store(EG + o, eg, valid)
    tl.store(EV + o, ev, valid)
    tl.store(ER + o, er, valid)
    tl.store(BOX + o, box, valid)
    tl.store(ES + (b * (N - E) + j - E) * K + i, es, valid & (j >= E))
    if F == 0:
        tl.store(PP + edge, pp, ee)
        tl.store(PM + edge, pm, ee)
        if not PAIR:
            tl.store(TE + edge, te, ee)
            tl.store(TB + edge, tb, ee)
        # X 输入与输出分开，避免不同目标行之间的读写竞争。
        tl.store(Y + b * E + j, y, j < E)
        tl.store(XOUT + b * E + i, x, valid & (j == 0))



@tr.jit
def _dense_mv(G, vector, N: tl.constexpr, K: tl.constexpr,
              OFFSET: tl.constexpr, TRANSPOSE: tl.constexpr):
    j = tl.arange(0, K)
    acc = tl.zeros((K,), tl.float32)
    chunk: tl.constexpr = min(32, K)
    for start in tl.static_range(0, K, chunk):
        cols = start + tl.arange(0, chunk)
        values = tl.gather(vector, cols, 0)
        if TRANSPOSE:
            pointers = G + OFFSET + cols[None, :]*N + j[:, None]
        else:
            pointers = G + OFFSET + j[:, None]*N + cols[None, :]
        weights = tl.load(pointers, (j[:, None] < N) & (cols[None, :] < N), 0)
        acc += tl.sum(weights*values[None, :], 1)
    return acc


@tr.jit
def _delayed_spikes(H, P, current, t, delay: tl.constexpr,
                    stride, PD: tl.constexpr,
                    N: tl.constexpr, K: tl.constexpr, m):
    """Read s[t-delay], with current s for D=0 and zero warm-up history."""
    if delay == 0:
        return current
    # H / P are scalar base pointers in the caller's layout: the per-block
    # address is b * N + j, exactly like the store above.  Adding the block
    # index turns hp/pp into block pointers, which is what the block mask m
    # requires (a block mask with a scalar pointer is a Triton compile error).
    # 优化：把两条地址都 clamp 进各自的合法行范围，于是
    #   * 不再需要 m & (t>=delay) / m & (t<delay) 两个数据相关掩码；
    #   * 两次 load 共用同一个掩码 m（只是防 K>N 的 padding 通道越界）。
    # 无效分支读到的值会被 tl.where 丢弃，而它现在总是越界安全的。
    index = tl.maximum(t - delay, 0)
    pidx = tl.minimum(tl.maximum(PD + t - delay, 0), PD - 1)
    base = tl.program_id(0) * N + tl.arange(0, K)
    hp = H + index * 10 * stride + 5 * stride + base
    pp = P + pidx * stride + base
    from_history = tl.load(hp, m, 0)
    from_tail = tl.load(pp, m, 0)
    return tl.where(t >= delay, from_history, from_tail)


@tr.jit
def _forward(S, X, G, H, P, O, F, N: tl.constexpr, E: tl.constexpr,
             B: tl.constexpr, T: tl.constexpr, K: tl.constexpr,
             DT: tl.constexpr, TE: tl.constexpr, TI: tl.constexpr,
             DE: tl.constexpr, ADI, DI, R: tl.constexpr, DECAY, VECTOR: tl.constexpr,
             REST: tl.constexpr, TH: tl.constexpr, RESET: tl.constexpr,
             RE: tl.constexpr, RI: tl.constexpr,
             ARATE: tl.constexpr, RGAIN: tl.constexpr,
             DEE: tl.constexpr, DIE: tl.constexpr,
             DEI: tl.constexpr, DII: tl.constexpr,
             PD: tl.constexpr,
             TWO_X: tl.constexpr,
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
    rate = tl.load(S + 9*stride + base, m, 0)
    ade: tl.constexpr = math.exp(-DT/DE)
    ar: tl.constexpr = math.exp(-DT/R)
    if VECTOR:
        ae = tl.load(DECAY+j, m, 0.)
        ai = tl.load(DECAY+N+j, m, 0.)
        xo = tl.load(S+10*stride+base, m, 0.)
    feat = tl.full((K,), 0, tl.float32)
    for t in range(T):
        if SAVE:
            p = H + t*(11 if VECTOR else 10)*stride + base
            tl.store(p, v, m)
            tl.store(p+stride, xe, m)
            tl.store(p+2*stride, xi, m)
            tl.store(p+3*stride, ge, m)
            tl.store(p+4*stride, gi, m)
            tl.store(p+5*stride, s, m)
            tl.store(p+6*stride, ref, m)
            tl.store(p+7*stride, rd, m)
            tl.store(p+8*stride, rr, m)
            tl.store(p+9*stride, rate, m)
            if VECTOR:
                tl.store(p+10*stride, xo, m)
        see = _delayed_spikes(H, P, s, t, DEE, stride, PD, N, K, m)
        sie = _delayed_spikes(H, P, s, t, DIE, stride, PD, N, K, m)
        sei = _delayed_spikes(H, P, s, t, DEI, stride, PD, N, K, m)
        sii = _delayed_spikes(H, P, s, t, DII, stride, PD, N, K, m)
        de_ee = _dense_mv(G, see, N, K, 0, False)
        de_ie = _dense_mv(G, sie, N, K, 0, False)
        di_ei = _dense_mv(G, sei, N, K, N*N, False)
        di_ii = _dense_mv(G, sii, N, K, N*N, False)
        de = tl.where(e, de_ee, de_ie)
        di = tl.where(e, di_ei, di_ii)
        if TWO_X:
            xexc = tl.load(X+t*2*stride+b*2*N+j, m, 0)
            xinh = tl.load(X+t*2*stride+b*2*N+N+j, m, 0)
        else:
            xext = tl.load(X+t*stride+base, m, 0)
            xexc = xext
            xinh = 0.
        if VECTOR:
            rec = xe-xo
            xe = ade*xe + (ae-ade)*rec + de + xexc
            xo = ade*xo + xexc
            xi = ai*xi + di
        else:
            xe = ade*xe + de + xexc
            xi = ADI*xi + di + xinh
        ge = ar*ge + (1-ar)*xe/DE
        gi = ar*gi + (1-ar)*xi/DI
        cand, decay, d_ge, d_gi = _membrane_step(v, ge, gi, tl.where(e, TE, TI), REST, DT)
        cand = tl.where(ref > 0, RESET, cand)
        s = ((cand >= TH) & (ref <= 0) & m).to(tl.float32)
        v = tl.where(s > 0, RESET, cand)
        ref = tl.where(s > 0, tl.where(e, RE, RI), tl.maximum(ref-1, 0))
        rd = ade*rd + tl.where(e, s, 0)
        rr = ar*rr + tl.where(e, s, 0)
        rate = ARATE*rate + (1-ARATE)*RGAIN*tl.where(e, s, 0)
        feat += rate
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
    tl.store(p+9*stride, rate, m)
    if VECTOR:
        tl.store(p+10*stride, xo, m)
    tl.store(F+b*E+j, feat, e)


@tr.jit
def _backward(H, P, X, G, DO, DF, DS, DX, DG, LSH, DP, DSC, DRATE,
              N: tl.constexpr, E: tl.constexpr, B: tl.constexpr,
              T: tl.constexpr, K: tl.constexpr,
              DT: tl.constexpr, TE: tl.constexpr, TI: tl.constexpr,
              DE: tl.constexpr, ADI, DI, R: tl.constexpr, DECAY, VECTOR: tl.constexpr,
              REST: tl.constexpr, TH: tl.constexpr, RESET: tl.constexpr,
              WIDTH: tl.constexpr, GAIN: tl.constexpr,
              ARATE: tl.constexpr, RGAIN: tl.constexpr,
              DEE: tl.constexpr, DIE: tl.constexpr,
              DEI: tl.constexpr, DII: tl.constexpr,
             PD: tl.constexpr,
             TWO_X: tl.constexpr,
             EPROP: tl.constexpr,
             HAS_DRATE: tl.constexpr):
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
    # E-prop (EPROP=1): the spike state carries no cross-neuron credit, so the
    # upstream spike adjoint from the next chunk is discarded here.  EPROP=2
    # keeps it: the only cross-neuron path left there is I->E, and that is
    # exactly what the downstream chunk writes into this channel.
    if EPROP == 1:
        ls = tl.zeros((K,), tl.float32)
    else:
        ls = tl.load(DO+5*stride+base, m, 0)
    ld = tl.load(DO+7*stride+base, m, 0)
    lr = tl.load(DO+8*stride+base, m, 0)
    lrate = tl.load(DO+9*stride+base, m, 0)
    lf = tl.load(DF+b*E+j, e, 0)
    ade: tl.constexpr = math.exp(-DT/DE)
    ar: tl.constexpr = math.exp(-DT/R)
    # tau_di 可微: 沿时间累积 d(DI) 的两个来源(衰减 ADI 与增益 1/DI)的伴随和,
    # 循环内只做逐元素累加, 结束时各做一次 reduce + 一次原子加。
    d_adi = tl.zeros((K,), tl.float32)
    d_gain = tl.zeros((K,), tl.float32)
    if VECTOR:
        ae = tl.load(DECAY+j, m, 0.)
        ai = tl.load(DECAY+N+j, m, 0.)
        lxo = tl.load(DO+10*stride+base, m, 0.)
        d_ae = tl.zeros((K,), tl.float32)
    initial_ls = tl.zeros((K,), tl.float32)
    for reverse in range(T):
        t = T-1-reverse
        ls += tl.load(LSH + t*stride + base, m, 0)
        p = H+t*(11 if VECTOR else 10)*stride+base
        v = tl.load(p, m, 0)
        xe = tl.load(p+stride, m, 0)
        xi = tl.load(p+2*stride, m, 0)
        ge = tl.load(p+3*stride, m, 0)
        gi = tl.load(p+4*stride, m, 0)
        s = tl.load(p+5*stride, m, 0)
        ref = tl.load(p+6*stride, m, 0)
        see = _delayed_spikes(H, P, s, t, DEE, stride, PD, N, K, m)
        sie = _delayed_spikes(H, P, s, t, DIE, stride, PD, N, K, m)
        sei = _delayed_spikes(H, P, s, t, DEI, stride, PD, N, K, m)
        sii = _delayed_spikes(H, P, s, t, DII, stride, PD, N, K, m)
        de = tl.where(e, _dense_mv(G, see, N, K, 0, False),
                      _dense_mv(G, sie, N, K, 0, False))
        di = tl.where(e, _dense_mv(G, sei, N, K, N*N, False),
                      _dense_mv(G, sii, N, K, N*N, False))
        xi_in = xi
        if TWO_X:
            xexc = tl.load(X+t*2*stride+b*2*N+j, m, 0)
            xinh = tl.load(X+t*2*stride+b*2*N+N+j, m, 0)
        else:
            xext = tl.load(X+t*stride+base, m, 0)
            xexc = xext
            xinh = 0.
        if VECTOR:
            xo = tl.load(p+10*stride, m, 0.)
            rec = xe-xo
            xe = ade*xe + (ae-ade)*rec + de + xexc
            xo = ade*xo + xexc
            xi = ai*xi + di
        else:
            xe = ade*xe + de + xexc
            xi = ADI*xi + di + xinh
        ge = ar*ge+(1-ar)*xe/DE
        gi = ar*gi+(1-ar)*xi/DI
        cand, decay, d_ge, d_gi = _membrane_step(v, ge, gi, tl.where(e, TE, TI), REST, DT)
        cand = tl.where(ref > 0, RESET, cand)
        fired = (cand >= TH) & (ref <= 0)
        lrate += lf
        if HAS_DRATE:
            lrate += tl.load(DRATE + t*B*E + b*E + j, e, 0)
        ls += tl.where(e, ld+lr+(1-ARATE)*RGAIN*lrate, 0)
        # logistic surrogate slope denominator; mirrors ei_network.surrogate_spike
        sg = 1.0/(1.0+tl.exp(-(cand-TH)/WIDTH))
        denom = WIDTH/(sg*(1.0-sg))
        lc = tl.where(ref <= 0, tl.where(fired, 0, lv)+tl.div_rn(ls, denom)*GAIN, 0)
        lv = lc * decay
        lge += lc * d_ge
        lgi += lc * d_gi
        lxe += lge*(1-ar)/DE
        lxi += lgi*(1-ar)/DI
        # 累计 dL/d(DI): 衰减项用转移前的 xi 与 xi_{t+1} 的总伴随, 增益项用 gi_{t+1} 的总伴随。
        d_adi += lxi*xi_in
        if VECTOR:
            d_ae += lxe*rec
        else:
            d_gain += lgi*xi
        if TWO_X:
            tl.store(DX+t*2*stride+b*2*N+j, lxe, m)
            tl.store(DX+t*2*stride+b*2*N+N+j, lxi, m)
        else:
            # Legacy single-channel input remains excitatory.
            dx = lxe+lxo if VECTOR else lxe
            tl.store(DX+t*stride+base, dx, m)
        # Store target-specific drive adjoints, then accumulate W gradients
        # with GEMM outside the temporal scan. No per-weight atomics.
        tl.store(DG+t*stride+base, lxe, m)
        tl.store(DG+T*stride+t*stride+base, lxi, m)
        if DEE == 0 and DIE == 0 and DEI == 0 and DII == 0:
            # Preserve the original zero-delay adjoint exactly.  This avoids
            # atomics and keeps the established Triton D=0 gradient path.
            # EPROP=1 drops every cross-neuron spike path; EPROP=2 keeps only
            # I->E (E-target rows of the inhibitory-drive adjoint).
            if EPROP == 0:
                ls = _dense_mv(G, lxe, N, K, 0, True) + \
                     _dense_mv(G, lxi, N, K, N*N, True)
            elif EPROP == 2:
                ls = _dense_mv(G, tl.where(e, lxi, 0.), N, K, N*N, True)
            else:
                ls = tl.zeros((K,), tl.float32)
        else:
            # The drive at t contributes to the presynaptic spike at t-D for
            # each coupling block.  Accumulate those contributions into the
            # adjoint history; the entry is read when that earlier time is
            # visited.
            # 注意：这四个量在后面还有其它消费者，不能按"该块延迟是否为 0"来条件定义，
            # 否则未定义的变量会让 Triton 编译失败（已实测 CompilationError）。保持无条件计算。
            ge_e = _dense_mv(G, tl.where(e, lxe, 0), N, K, 0, True)
            ge_i = _dense_mv(G, tl.where(~e, lxe, 0), N, K, 0, True)
            gi_e = _dense_mv(G, tl.where(e, lxi, 0), N, K, N*N, True)
            gi_i = _dense_mv(G, tl.where(~e, lxi, 0), N, K, N*N, True)
            # H[t] is the spike emitted by the preceding transition, so its
            # surrogate is visited at reverse index t-1.  A drive at t using
            # H[t-D] therefore lands at reverse index t-D-1.
            # EPROP=0 keeps every cross-neuron path; EPROP=1 drops them all;
            # EPROP=2 keeps only I->E (gi_e: E targets from I sources).
            if EPROP == 0:
                if DEE > 0 and t > DEE:
                    tl.atomic_add(LSH + (t-DEE-1)*stride + base, ge_e, m)
                if DIE > 0 and t > DIE:
                    tl.atomic_add(LSH + (t-DIE-1)*stride + base, ge_i, m)
                if DEI > 0 and t > DEI:
                    tl.atomic_add(LSH + (t-DEI-1)*stride + base, gi_e, m)
                if DII > 0 and t > DII:
                    tl.atomic_add(LSH + (t-DII-1)*stride + base, gi_i, m)
                if DEE > 0 and t == DEE:
                    initial_ls += ge_e
                if DIE > 0 and t == DIE:
                    initial_ls += ge_i
                if DEI > 0 and t == DEI:
                    initial_ls += gi_e
                if DII > 0 and t == DII:
                    initial_ls += gi_i
                if t < DEE:
                    tl.atomic_add(DP + (PD+t-DEE)*stride + base, ge_e, m)
                if t < DIE:
                    tl.atomic_add(DP + (PD+t-DIE)*stride + base, ge_i, m)
                if t < DEI:
                    tl.atomic_add(DP + (PD+t-DEI)*stride + base, gi_e, m)
                if t < DII:
                    tl.atomic_add(DP + (PD+t-DII)*stride + base, gi_i, m)
            elif EPROP == 2:
                if DEI > 0 and t > DEI:
                    tl.atomic_add(LSH + (t-DEI-1)*stride + base, gi_e, m)
                if DEI > 0 and t == DEI:
                    initial_ls += gi_e
                if t < DEI:
                    tl.atomic_add(DP + (PD+t-DEI)*stride + base, gi_e, m)
            # Replace the consumed spike adjoint with ONLY zero-delay block
            # contributions.  Delayed blocks are already queued in LSH;
            # carrying the old ls would repeatedly count future adjoints.
            if EPROP == 0:
                ls = tl.zeros((K,), tl.float32) + \
                     (ge_e if DEE == 0 else 0.) + (ge_i if DIE == 0 else 0.) + \
                     (gi_e if DEI == 0 else 0.) + (gi_i if DII == 0 else 0.)
            elif EPROP == 2:
                ls = (gi_e if DEI == 0 else tl.zeros((K,), tl.float32))
            else:
                ls = tl.zeros((K,), tl.float32)
        if VECTOR:
            lxo = ade*lxo - (ae-ade)*lxe
            lxe *= ae
            lxi *= ai
        else:
            lxe *= ade
            lxi *= ADI
        lge *= ar
        lgi *= ar
        ld *= ade
        lr *= ar
        lrate *= ARATE
    if VECTOR:
        # Per-target decay adjoints; PyTorch differentiates exp(-dt/tau).
        tl.atomic_add(DSC+j, d_ae, m)
        tl.atomic_add(DSC+N+j, d_adi, m)
        tl.store(DS+10*stride+base, lxo, m)
    else:
        tl.atomic_add(DSC, tl.sum(d_adi)*(ADI*DT/(DI*DI)) - tl.sum(d_gain)*(1-ar)/(DI*DI))
    p = DS+base
    tl.store(p, lv, m)
    tl.store(p+stride, lxe, m)
    tl.store(p+2*stride, lxi, m)
    tl.store(p+3*stride, lge, m)
    tl.store(p+4*stride, lgi, m)
    tl.store(p+5*stride, ls + initial_ls, m)
    tl.store(p+6*stride, 0., m)
    tl.store(p+7*stride, ld, m)
    tl.store(p+8*stride, lr, m)
    tl.store(p+9*stride, lrate, m)


class _Unroll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, external, couplings, tail, tau_di, cfg, save, eprop, ret_hist):
        b, n = state.shape[1:]
        t = external.shape[0]
        vector = tau_di is not None and tau_di.ndim == 2
        tau = cfg.tau_di if vector or tau_di is None else float(tau_di)
        decay = tau_di if vector else None
        # Delayed coupling needs spike history even during inference.  The
        # full state history is retained when autograd is active for backward.
        need_history = save or ret_hist or any(getattr(cfg, 'delay_' + k, 0.0) > 0
                                               for k in ('ee', 'ie', 'ei', 'ii'))
        history = torch.empty((t, *state.shape) if need_history else (1,), device=state.device)
        final = torch.empty_like(state)
        feature = torch.empty((b, cfg.n_e), device=state.device)
        options = dict(VECTOR=vector, N=n, E=cfg.n_e, B=b, T=t, K=tr.next_power_of_2(n),
                       TWO_X=external.shape[-1] == 2*n,
                       DT=cfg.dt, TE=cfg.tau_e, TI=cfg.tau_i, DE=cfg.tau_de,
                       ADI=math.exp(-cfg.dt/tau), DI=tau, R=cfg.tau_r, REST=cfg.v_rest,
                       TH=cfg.v_th, RESET=cfg.v_reset,
                       ARATE=math.exp(-cfg.dt/cfg.tau_rate), RGAIN=rate_spike_scale(cfg.dt))
        options.update({('D' + k.upper()): steps for k, steps in delay_steps(cfg).items()})
        options['PD'] = max(options['DEE'], options['DIE'],
                            options['DEI'], options['DII'])
        _forward[(b,)](state, external, couplings, history, tail, final, feature,
                      DECAY=decay, **options, RE=math.ceil(cfg.ref_e/cfg.dt),
                      RI=math.ceil(cfg.ref_i/cfg.dt), SAVE=need_history,
                      enable_fp_fusion=False)
        observer = spike_observer.get()
        if observer is not None:
            if not save:
                raise ValueError('Spike observer requires saved training history')
            emitted = torch.cat((history[1:, 5], final[5].unsqueeze(0)), 0)
            observer(emitted.detach())
        ctx.save_for_backward(history, tail, external, couplings, decay)
        ctx.options, ctx.width, ctx.gain = options, cfg.surrogate_width, cfg.surrogate_gain
        ctx.eprop = int(eprop)
        keep = options['PD']
        if keep:
            # The Python reference appends the current state spike at the
            # beginning of the next transition.  Therefore the last history
            # entry (s_{T-1}), rather than final state's s_T, is the newest
            # spike that must be carried across a chunk boundary.
            all_spikes = torch.cat((tail, history[:, 5]), 0)
            next_tail = all_spikes[-keep:].contiguous()
        else:
            next_tail = tail[:0]
        return final, feature, next_tail, (history if ret_hist else tail[:0])

    @staticmethod
    @once_differentiable
    def backward(ctx, dstate, dfeature, dnext_tail, dhist=None):
        history, tail, external, couplings, decay = ctx.saved_tensors
        has_drate = dhist is not None and dhist.numel() > 0
        if has_drate:
            # 逐微步读出：history 第 9 行是 rate 状态，取 E 列的伴随
            drate = dhist[:, 9, :, :ctx.options['E']].contiguous()
        else:
            drate = torch.zeros((ctx.options['T'], ctx.options['B'], ctx.options['E']),
                                device=external.device, dtype=external.dtype)
        opts = ctx.options
        ds = torch.empty_like(history[0])
        dx = torch.empty_like(external)
        drive_grad = torch.empty((2, opts['T'], opts['B'], opts['N']), device=external.device)
        dsc = torch.zeros((2, opts["N"]) if opts["VECTOR"] else (), device=external.device, dtype=torch.float32)
        spike_adj = torch.zeros((opts['T'], opts['B'], opts['N']),
                                device=external.device, dtype=external.dtype)
        # next_tail is the last `PD` spikes of [old_tail, history].
        # Feed gradients for current history spikes into the corresponding
        # surrogate transition, and return gradients for old_tail so adjacent
        # Triton chunks remain differentiable.
        dtail = torch.zeros_like(tail)
        initial_tail_grad = torch.zeros_like(history[0, 5])
        if dnext_tail is not None and opts['PD']:
            pd, t = opts['PD'], opts['T']
            start = t
            for r in range(pd):
                g = start + r
                if g < 0:
                    continue
                if g < pd:
                    dtail[g] = dnext_tail[r]
                elif g < pd + t:
                    k = g - pd
                    if k > 0:
                        spike_adj[k - 1] += dnext_tail[r]
                    else:
                        initial_tail_grad += dnext_tail[r]
        if has_drate:
            # 逐微步脉冲（history 第 5 行）的伴随：作为 spike_adj 注入 surrogate
            spike_adj += dhist[:, 5, :, :].contiguous()
        if dstate is None:
            dstate = torch.zeros_like(history[0])
        _backward[(opts['B'],)](history, tail, external, couplings,
                               dstate.contiguous(), dfeature.contiguous(), ds, dx, drive_grad,
                               spike_adj, dtail, dsc, drate,
                               DECAY=decay, **opts, WIDTH=ctx.width, GAIN=ctx.gain,
                               EPROP=ctx.eprop, HAS_DRATE=bool(has_drate),
                               enable_fp_fusion=False)
        ds[5] += initial_tail_grad
        if not ctx.needs_input_grad[2]:
            return ds, dx, None, dtail, (dsc if ctx.needs_input_grad[4] else None), None, None, None, None
        spikes = history[:, 5].reshape(-1, opts['N'])
        # Avoid TF32 rounding in the weight-adjoint accumulation.
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            adj_e = drive_grad[0].reshape(-1, opts['N'])
            adj_i = drive_grad[1].reshape(-1, opts['N'])
            sp_e = spikes[:, :opts['E']]
            sp_i = spikes[:, opts['E']:]
            tail_flat = tail.reshape(-1, opts['N'])
            tail_e = tail_flat[:, :opts['E']]
            tail_i = tail_flat[:, opts['E']:]
            def shifted(delay, source, old):
                if delay == 0:
                    return source
                joined = torch.cat((old, source), 0)
                start = (opts['PD'] - delay) * opts['B']
                return joined[start:start + opts['T'] * opts['B']]
            gee = adj_e[:, :opts['E']].t() @ shifted(opts['DEE'], sp_e, tail_e)
            gie = adj_e[:, opts['E']:].t() @ shifted(opts['DIE'], sp_e, tail_e)
            gei = adj_i[:, :opts['E']].t() @ shifted(opts['DEI'], sp_i, tail_i)
            gii = adj_i[:, opts['E']:].t() @ shifted(opts['DII'], sp_i, tail_i)
            # g is [2, K, K]: g[0] = [[gee, 0], [gie, 0]], g[1] = [[0, gei], [0, gii]]
            # (see unroll()).  The four block gradients therefore have to be
            # placed back into that layout; cat((gee, gie), 0) and
            # cat((gei, gii), 0) have different widths (E vs I) and cannot be
            # stacked.  The structurally-zero blocks need no gradient.
            K, E = opts['N'], opts['E']
            dg0 = torch.zeros((K, K), device=spikes.device, dtype=spikes.dtype)
            dg1 = torch.zeros_like(dg0)
            dg0[:E, :E] = gee
            dg0[E:, :E] = gie
            dg1[:E, E:] = gei
            dg1[E:, E:] = gii
            dg = torch.stack((dg0, dg1))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        return ds, dx, dg, dtail, (dsc if ctx.needs_input_grad[4] else None), None, None, None, None


def unroll_history_grad(state, external, gs, cfg, tail=None, tau_di=None):
    """Like unroll_history but keeps autograd: history output is differentiable and
    its gradient (row 9 = rate state) is injected as a per-microstep adjoint."""
    if cfg.readout not in ('rate_state', 'timecode', 'ring_softmax'):
        raise ValueError('Independent Triton requires the rate_state / timecode / ring_softmax readout')
    if external.device.type != 'cuda' or external.dtype != torch.float32:
        raise ValueError('Triton requires CUDA float32')
    n = cfg.n_e + cfg.n_i
    if external.ndim != 3 or external.shape[1] != state[0].shape[0] or external.shape[2] not in (n, 2*n):
        raise ValueError('External must be [time, batch, N] or [time, batch, 2*N] (E then I)')
    padded = list(state[:7]) + [torch.nn.functional.pad(s, (0, cfg.n_i)) for s in state[7:10]]
    packed = torch.stack(padded).contiguous()
    gee, gie, gei, gii = gs
    e_drive = torch.cat((gee, gie), 0)
    i_drive = torch.cat((gei, gii), 0)
    g = torch.stack((torch.cat((e_drive, torch.zeros_like(i_drive)), 1),
                     torch.cat((torch.zeros_like(e_drive), i_drive), 1))).contiguous()
    max_delay = max(int(round(getattr(cfg, 'delay_' + k, 0.0) / cfg.dt)) for k in ('ee', 'ie', 'ei', 'ii'))
    if tail is None:
        tail = torch.zeros((max_delay, packed.shape[1], packed.shape[2]),
                           device=packed.device, dtype=packed.dtype)
    tail = tail.contiguous()
    final, feature, next_tail, history = _Unroll.apply(packed, external.contiguous(), g, tail,
                                                       tau_di, cfg, True, 0, True)
    result = tuple(final[i] for i in range(6)) + (final[6].detach(), final[7,:,:cfg.n_e],
                                                  final[8,:,:cfg.n_e], final[9,:,:cfg.n_e])
    return result, feature, history, next_tail


def unroll(state, external, gs, cfg, tail=None, return_tail=False, tau_di=None, eprop=0, decay=None):
    """Advance a chunk; tail stores spikes preceding state[5], oldest first.

    Carry the returned tail with the returned state for delayed continuation.
    Detach both at a TBPTT boundary; ordinary chunk boundaries keep both graphs.
    `tau_di` (0-dim tensor) makes the inhibitory decay a differentiable input;
    omit it to use cfg.tau_di with the historical compile-time kernel value.
    `eprop` = 0: full BPTT; 1: symmetric e-prop (all cross-neuron spike paths
    dropped in backward); 2: e-prop + I->E feedback (only that path kept).
    """
    if cfg.readout not in ('rate_state', 'timecode', 'ring_softmax'):
        raise ValueError('Independent Triton requires the rate_state / timecode / ring_softmax readout')
    if external.device.type != 'cuda' or external.dtype != torch.float32:
        raise ValueError('Triton requires CUDA float32')
    n = cfg.n_e + cfg.n_i
    if external.ndim != 3 or external.shape[1] != state[0].shape[0] or external.shape[2] not in (n, 2*n):
        raise ValueError('External drive must be [time, batch, N] or [time, batch, 2*N] (E then I)')
    padded = list(state[:7]) + [torch.nn.functional.pad(s, (0, cfg.n_i)) for s in state[7:10]]
    if decay is not None:
        if (tau_di is not None or eprop or decay.shape != (2, n) or len(state) != 11
                or external.shape[-1] != n or any(delay_steps(cfg).values())):
            raise ValueError('Invalid vector decay state, inputs or delays')
        padded.append(state[10])
        tau_di = decay.contiguous()
    packed = torch.stack(padded).contiguous()
    gee, gie, gei, gii = gs
    expected = ((cfg.n_e, cfg.n_e), (cfg.n_i, cfg.n_e),
                (cfg.n_e, cfg.n_i), (cfg.n_i, cfg.n_i))
    if tuple(tuple(w.shape) for w in gs) != expected:
        raise ValueError('Independent Triton requires four [target, source] matrices')
    e_drive = torch.cat((gee, gie), 0)
    i_drive = torch.cat((gei, gii), 0)
    g = torch.stack((torch.cat((e_drive, torch.zeros_like(i_drive)), 1),
                     torch.cat((torch.zeros_like(e_drive), i_drive), 1))).contiguous()
    max_delay = max(int(round(getattr(cfg, 'delay_' + k, 0.0) / cfg.dt))
                    for k in ('ee', 'ie', 'ei', 'ii'))
    if tail is None:
        tail = torch.zeros((max_delay, packed.shape[1], packed.shape[2]),
                           device=packed.device, dtype=packed.dtype)
    elif (tail.shape != (max_delay, packed.shape[1], packed.shape[2]) or
          tail.device != packed.device or tail.dtype != packed.dtype):
        raise ValueError('delay tail has incompatible shape, device or dtype')
    tail = tail.contiguous()
    save = spike_observer.get() is not None or (torch.is_grad_enabled() and
                                                any(z.requires_grad for z in (packed, external, g, tail)) or
                                                (tau_di is not None and tau_di.requires_grad))
    final, feature, next_tail, _ = _Unroll.apply(packed, external.contiguous(), g, tail, tau_di, cfg, save,
                                                 int(eprop), False)
    result = tuple(final[i] for i in range(6)) + (final[6].detach(), final[7,:,:cfg.n_e], final[8,:,:cfg.n_e], final[9,:,:cfg.n_e])
    if decay is not None:
        result += (final[10],)
    return (result, feature, next_tail) if return_tail else (result, feature)


def unroll_history(state, external, gs, cfg, tail=None, tau_di=None):
    """Advance one chunk under no_grad while returning the per-microstep state history.

    History is [time, 10, batch, n_e+n_i] packed exactly as in _Unroll.forward
    (rows 0..6 are v, xe, xi, ge, gi, s, ref; rows 7..9 are the padded readout
    states).  Used by the explicit online e-prop reference: the Triton kernel
    replaces the Python microstep loop, and traces are computed from history.
    """
    if cfg.readout not in ('rate_state', 'timecode', 'ring_softmax'):
        raise ValueError('Independent Triton requires the rate_state / timecode / ring_softmax readout')
    if external.device.type != 'cuda' or external.dtype != torch.float32:
        raise ValueError('Triton requires CUDA float32')
    n = cfg.n_e + cfg.n_i
    if external.ndim != 3 or external.shape[1] != state[0].shape[0] or external.shape[2] not in (n, 2*n):
        raise ValueError('External drive must be [time, batch, N] or [time, batch, 2*N] (E then I)')
    padded = list(state[:7]) + [torch.nn.functional.pad(s, (0, cfg.n_i)) for s in state[7:10]]
    packed = torch.stack(padded).contiguous()
    gee, gie, gei, gii = gs
    e_drive = torch.cat((gee, gie), 0)
    i_drive = torch.cat((gei, gii), 0)
    g = torch.stack((torch.cat((e_drive, torch.zeros_like(i_drive)), 1),
                     torch.cat((torch.zeros_like(e_drive), i_drive), 1))).contiguous()
    max_delay = max(int(round(getattr(cfg, 'delay_' + k, 0.0) / cfg.dt))
                    for k in ('ee', 'ie', 'ei', 'ii'))
    if tail is None:
        tail = torch.zeros((max_delay, packed.shape[1], packed.shape[2]),
                           device=packed.device, dtype=packed.dtype)
    tail = tail.contiguous()
    with torch.no_grad():
        final, feature, next_tail, history = _Unroll.apply(packed, external.contiguous(), g, tail,
                                                           tau_di, cfg, True, 0, True)
    result = tuple(final[i] for i in range(6)) + (final[6].detach(), final[7,:,:cfg.n_e],
                                                  final[8,:,:cfg.n_e], final[9,:,:cfg.n_e])
    return result, feature, history, next_tail
