"""资格迹：epsilon_x -> epsilon_g -> epsilon_v -> e_trace（对齐官方 e-prop 方程）。

官方 e_trace 形式（无适应项时）：
    eps_v(t) = alpha * eps_v(t-1) + z_pre(t)
    e_ij(t)  = psi_i(t) * eps_v_ij(t)
本模型在此基础上保留电导突触的两段滤波（tau_de/tau_di、tau_r）与 E/I 符号，
并把 e 分成两种用途：
- EMA 版（er，a_rate 滤波）：tag 匹配旧训练口径；
- 箱型版（box，task-step 内 sum(psi*ev)/micro）：task-step 计数率 r 的 d r / d W。
"""
import math
from dataclasses import dataclass

import torch

from .spikes import spike_psi

_COMPILE = True
_COMPILED = {}
_PLAIN = {}


def _f(v):
    return float(v.reshape(-1)[0]) if torch.is_tensor(v) else float(v)


@dataclass(frozen=True)
class Stdp:
    beta_s: float = .8
    beta_d: float = .2
    plus_ms: float = 20.
    minus_ms: float = 20.
    history_ms: float = 500.
    kappa: float = 1.  # 仅兼容旧 pair 配置，不用于倍率
    pair_lr: float = 0.
    post_adam: bool = False

    def __post_init__(self):
        if not all(math.isfinite(t) and t > 0 for t in
                   (self.plus_ms, self.minus_ms, self.history_ms, self.kappa)):
            raise ValueError('STDP 时间常数与 kappa 必须为有限正数')
        if not abs(self.beta_s) + abs(self.beta_d) <= 30:
            raise ValueError('STDP 调制系数过大')

    def initial(self, ref, batch, n):
        # 每个 trial 独立的 x, y, P+, P-，倍率模式另存任务 EMA。
        if self.pair_lr or self.post_adam:
            return [ref.new_zeros(batch, n) for _ in range(2)] + [
                ref.new_zeros(batch, n, n) for _ in range(2)]
        if not (self.beta_s or self.beta_d) or n < 2:
            return None
        return [ref.new_zeros(batch, n) for _ in range(2)] + [
            ref.new_zeros(batch, n, n) for _ in range(3)]

    def correlation(self, plus, minus):
        """[batch, post, pre]，两次行归一化均排除自连接。"""
        n = plus.shape[-1]
        diag = torch.eye(n, dtype=torch.bool, device=plus.device)
        total = plus + minus
        row = total.masked_fill(diag, 0.).sum(-1, keepdim=True) / (n - 1)
        return total / (total + row + 1e-8)

    def factors(self, plus, minus):
        n = plus.shape[-1]
        diag = torch.eye(n, dtype=torch.bool, device=plus.device)
        corr = self.correlation(plus, minus)
        direction = (plus - 1.05 * minus) / (plus + 1.05 * minus + 1e-8)
        u = (self.beta_s * corr + self.beta_d * direction).exp().masked_fill(diag, 0.)
        return (u * (n - 1) / u.sum(-1, keepdim=True)).masked_fill(diag, 1.)

    def multiplier(self, z, state, dt):
        x, y, plus, minus = state[:4]
        rho = math.exp(-dt / self.history_ms)
        x.mul_(math.exp(-dt / self.plus_ms))
        y.mul_(math.exp(-dt / self.minus_ms))
        plus.mul_(rho).addcmul_(z[:, :, None], x[:, None, :])
        minus.mul_(rho).addcmul_(y[:, :, None], z[:, None, :])
        x.add_(z)
        y.add_(z)
        return self.factors(plus, minus)


def make_trace_fn(net, compile_trace=True, stdp=None):
    """把 40 个微步 x 3 个突触源族的资格迹更新编成一个融合图（旧 _trace_fn 的搬迁）。"""
    c = net.cfg
    key = (c.dt, c.n_e, c.n_i, c.n_input, _f(net.a_de), _f(net.a_di),
           _f(net.a_r), _f(net.a_rate), _f(net.rate_spike_scale),
           float(c.v_rest), float(c.v_th), float(c.surrogate_width),
           float(c.surrogate_gain), float(_f(net.tau_mem)), stdp, c.tau_de, c.tau_di)
    cache = _COMPILED if compile_trace else _PLAIN
    if key in cache:
        return cache[key]
    dt, v_rest, v_th = c.dt, c.v_rest, c.v_th
    width, gain = c.surrogate_width, c.surrogate_gain
    a_de, a_di, a_r = _f(net.a_de), _f(net.a_di), _f(net.a_r)
    a_rate = _f(net.a_rate)
    rss, tau_de, tau_di = _f(net.rate_spike_scale), c.tau_de, c.tau_di
    n_e = c.n_e

    def fn(v, ge, gi, ref, old_spikes, nxt_spike, src_dd, tau_m,
           exE, egE, evE, erE, exI, egI, evI, erI, exIn, egIn, evIn, erIn,
           timing=None):
        task_box = torch.zeros_like(evE[:, :n_e]) if timing is not None else None
        esE = torch.zeros_like(evE[:, n_e:, :])
        esI = torch.zeros_like(evI[:, n_e:, :])
        esIn = torch.zeros_like(evIn[:, n_e:, :])
        bxE = torch.zeros_like(evE)
        bxI = torch.zeros_like(evI)
        bxIn = torch.zeros_like(evIn)
        T = v.shape[0]
        for s in range(T):
            vs = v[s]
            act = (ref[s] == 0).to(vs.dtype)
            actv = act[:, :, None]
            jacv = (1 - dt * (1 / tau_m + ge[s] + gi[s]))[:, :, None]
            cand = vs + dt * ((v_rest - vs) / tau_m - vs * ge[s] + (v_rest - vs) * gi[s])
            q = ((cand - v_th) / width).sigmoid()
            psiv = (gain / width * q * (1 - q) * act)[:, :, None]
            revE = (-vs)[:, :, None]
            revI = (v_rest - vs)[:, :, None]
            maskv = (nxt_spike[s] == 0).to(vs.dtype)[:, :, None]
            exIn.mul_(a_de).add_(src_dd)
            egIn.mul_(a_r).add_(exIn, alpha=(1 - a_r) / tau_de)
            evIn.mul_(jacv).add_(dt * revE * egIn)
            evIn.mul_(actv)
            erIn.mul_(a_rate).add_(psiv * evIn, alpha=(1 - a_rate) * rss)
            bxIn.add_(psiv * evIn)
            evIn.mul_(maskv)
            exE.mul_(a_de).add_(old_spikes[s][:, :n_e][:, None, :])
            egE.mul_(a_r).add_(exE, alpha=(1 - a_r) / tau_de)
            evE.mul_(jacv).add_(dt * revE * egE)
            evE.mul_(actv)
            erE.mul_(a_rate).add_(psiv * evE, alpha=(1 - a_rate) * rss)
            bxE.add_(psiv * evE)
            if timing is not None and (stdp.pair_lr or stdp.post_adam):
                # 先读衰减历史，再写当前脉冲；trial 内事件各计一次。
                x, y, pp, pm = timing
                z = nxt_spike[s, :, :n_e]
                x.mul_(math.exp(-dt / stdp.plus_ms))
                y.mul_(math.exp(-dt / stdp.minus_ms))
                if stdp.post_adam:
                    rho = math.exp(-dt / stdp.history_ms)
                    pp.mul_(rho)
                    pm.mul_(rho)
                pp.addcmul_(z[:, :, None], x[:, None, :])
                pm.addcmul_(y[:, :, None], z[:, None, :])
                x.add_(z)
                y.add_(z)
            elif timing is not None:
                m = stdp.multiplier(nxt_spike[s, :, :n_e], timing, dt)
                # 只改任务 EE，在复位前调制。原 erE 和 bxE 留给 FR。
                task_e = m * (psiv[:, :n_e] * evE[:, :n_e])
                timing[4].mul_(a_rate).add_(task_e, alpha=(1 - a_rate) * rss)
                task_box.add_(task_e)
            evE.mul_(maskv)
            esE.add_(psiv[:, n_e:, :] * evE[:, n_e:, :])
            exI.mul_(a_di).add_(old_spikes[s][:, n_e:][:, None, :])
            egI.mul_(a_r).add_(exI, alpha=(1 - a_r) / tau_di)
            evI.mul_(jacv).add_(dt * revI * egI)
            evI.mul_(actv)
            erI.mul_(a_rate).add_(psiv * evI, alpha=(1 - a_rate) * rss)
            bxI.add_(psiv * evI)
            evI.mul_(maskv)
            esI.add_(psiv[:, n_e:, :] * evI[:, n_e:, :])
            esIn.add_(psiv[:, n_e:, :] * evIn[:, n_e:, :])
        return (exE, egE, evE, erE, exI, egI, evI, erI, exIn, egIn, evIn, erIn,
                esE, esI, esIn, bxE, bxI, bxIn, task_box)

    _PLAIN[key] = fn
    fn_out = torch.compile(fn, dynamic=False) if compile_trace else fn
    cache[key] = fn_out
    return fn_out


def _fused(net, H, post, src, traces, timing, cfg):
    from ei_independent_triton import _stdp_family
    c = net.cfg
    t, _, b, n = H.shape
    e = c.n_e
    xs = [v.contiguous() for v in (H[:, 0], post[:, 3], post[:, 4], H[:, 6], H[:, 5], post[:, 5])]
    tau = torch.as_tensor(net.tau_mem, device=H.device).expand(b, n)[0].contiguous()
    xout = torch.empty_like(timing[0])
    pair = bool(cfg.pair_lr or cfg.post_adam)
    tb = timing[2] if pair else torch.empty_like(timing[4])
    states = timing + [timing[2]] if pair else timing
    box, es = [], []
    for f, trace in enumerate(traces):
        k = trace[0].shape[-1]
        box.append(torch.empty_like(trace[0]))
        es.append(H.new_empty(b, n - e, k))
        ar = _f(net.a_r)
        rate = _f(net.a_rate)
        _stdp_family[(b*n,)](*xs, src, tau, *trace, box[-1], es[-1],
            *states, tb, xout, b, n, e, k, 1 << (k-1).bit_length(), t, f,
            c.dt, c.v_rest, c.v_th, c.surrogate_width, c.surrogate_gain,
            _f(net.a_di if f == 1 else net.a_de), ar,
            (1-ar)/(c.tau_di if f == 1 else c.tau_de), rate, (1-rate)*_f(net.rate_spike_scale),
            math.exp(-c.dt/cfg.plus_ms), math.exp(-c.dt/cfg.minus_ms),
            1. if cfg.pair_lr else math.exp(-c.dt/cfg.history_ms), cfg.beta_s, cfg.beta_d, 1e-8,
            PAIR=pair, num_warps=4, enable_fp_fusion=False)
    timing[0] = xout
    box.append(tb)
    return traces, es, box


def trace_step(net, H, post, src_dd, ddrive, traces, box, src_input,
               use_compiled=True, compile_trace=True, stdp=None, timing=None):
    """执行一个 task step（micro_steps 个微步）的资格迹更新。

    H:    [micro, 10, b, N] 逐微步状态历史（unroll_history 输出）
    post: [micro, 10, b, N] 下一步状态
    返回 (new_traces, esums, box)，其中
    - new_traces: [[ex,eg,ev,er], ...] 3 族
    - esums: [b, n_i, k]（I 目标行的 sum psi*ev，供 I 相关正则）
    - box:   [b, N, k] 3 族，task-step 内 psi*ev 的箱型累加（/micro = 计数率资格迹）
    """
    c = net.cfg
    n = c.n_e + c.n_i
    b = H.shape[2]
    if use_compiled and timing is not None and H.is_cuda:
        return _fused(net, H, post, src_dd, traces, timing, stdp)
    if use_compiled or timing is not None:
        fn = make_trace_fn(net, compile_trace=compile_trace and use_compiled, stdp=stdp)
        out = fn(H[:, 0], post[:, 3], post[:, 4], H[:, 6], H[:, 5], post[:, 5], src_dd,
                 torch.as_tensor(net.tau_mem, device=H.device).flatten().float(),
                 *traces[0], *traces[1], *traces[2], timing)
        new_traces = [[t.clone() for t in out[0:4]], [t.clone() for t in out[4:8]],
                      [t.clone() for t in out[8:12]]]
        esums = [out[12], out[13], out[14]]
        box_new = [out[15], out[16], out[17]]
        if timing is not None:
            box_new.append(out[18])
        return new_traces, esums, box_new
    esums = [H.new_zeros(b, c.n_i, c.n_e), H.new_zeros(b, c.n_i, c.n_i),
             H.new_zeros(b, c.n_i, c.n_input + 1)]
    box_new = [H.new_zeros(b, n, c.n_e), H.new_zeros(b, n, c.n_i),
               H.new_zeros(b, n, c.n_input + 1)]
    for s in range(net.micro_steps):
        v, old_spikes, ref = H[s, 0], H[s, 5], H[s, 6]
        ge, gi, nxt_spike = post[s, 3], post[s, 4], post[s, 5]
        candidate = v + c.dt * ((c.v_rest - v) / net.tau_mem - v * ge + (c.v_rest - v) * gi)
        active_v = (ref == 0).to(v.dtype)
        psi = spike_psi(candidate, c.v_th, c.surrogate_width, c.surrogate_gain, active_v)
        jac_v = 1 - c.dt * (1 / net.tau_mem + ge + gi)
        sources = (old_spikes[:, :c.n_e], old_spikes[:, c.n_e:], src_input)
        for k, (trace, source) in enumerate(zip(traces, sources)):
            ex, eg, ev, er = trace
            inhibitory = k == 1
            a = net.a_di if inhibitory else net.a_de
            tau = c.tau_di if inhibitory else c.tau_de
            direct = source[:, None, :]
            if k == 2:
                direct = direct * ddrive[:, :, None]
            ex.mul_(a).add_(direct)
            eg.mul_(net.a_r).add_(ex, alpha=(1 - net.a_r) / tau)
            reversal = c.v_rest - v if inhibitory else -v
            ev.mul_(jac_v[:, :, None]).add_(c.dt * reversal[:, :, None] * eg)
            ev.mul_(active_v[:, :, None])
            er.mul_(net.a_rate).add_(psi[:, :, None] * ev,
                                     alpha=(1 - net.a_rate) * net.rate_spike_scale)
            box_new[k].add_(psi[:, :, None] * ev)
            ev.mul_((nxt_spike == 0).to(ev.dtype)[:, :, None])
            # 与 compiled 版同序：mask 之后再累加 esums（I 目标行）
            esums[k].add_(psi[:, c.n_e:, None] * ev[:, c.n_e:, :])
    return traces, esums, box_new


def make_traces(net, batch):
    """新建 3 族 x 4 个 [b, N, k] 零迹。"""
    c = net.cfg
    n = c.n_e + c.n_i
    ks = (c.n_e, c.n_i, c.n_input + 1)
    return [[torch.zeros(batch, n, k, device=net.raw_g_ee.device) for _ in range(4)]
            for k in ks]
