"""Differentiable conductance EI network. Time in ms, conductance in 1/ms.

Coupling names follow ei_batch.py: g_ie is E->I, g_ei is I->E.
Batch elements share parameters and connectivity, but have independent noise.
"""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class EIConfig:
    n_e: int = 205
    n_i: int = 51
    n_input: int = 85
    n_output: int = 33
    # dt max feasible, measured: 0.20 ms is the ceiling.  At 0.25 the branching ratio
    # sigma collapses 0.84 -> 0.61 and the avalanche statistics stop being critical;
    # at 0.40 the network saturates (sigma 0.000, rate 31 Hz).  At 0.20 the dynamics
    # hold (sigma 0.835 vs 0.836 at 0.05) and the saved microstep history shrinks 4x,
    # lifting the memory-capped batch from 16 to 64 for 4.5x the throughput.
    dt: float = 0.20
    task_dt: float = 20.0
    tau_e: float = 20.0
    tau_i: float = 10.0
    tau_de: float = 2.0
    tau_di: float = 9.0
    tau_r: float = 0.5
    v_rest: float = -70.0
    v_th: float = -50.0
    v_reset: float = -60.0
    ref_e: float = 2.0
    ref_i: float = 1.0
    g_ee: float = 0.006
    g_ie: float = 0.012
    g_ei: float = 0.090
    g_ii: float = 0.155
    g_eo: float = 0.022
    g_io: float = 0.040
    pool_size: int = 800
    channels: int = 160
    poisson_hz: float = 25.0
    input_hz: float = 4000.0
    # Task input gain relative to the fixed Poisson background.
    encoder_gain: float = 10.0
    # Document 2.6 reads out the filtered E spike trace r directly:
    #   r_i(t) = (F * S_i)(t),  V_k(t) = sum_i W_ki r_i(t) + b_k,  y = sigmoid(V)
    # with F the normalised double-exponential kernel.  x_fast below is exactly
    # that trace.  slow_readout additionally feeds a leaky integral of it, which
    # the document does not have; set False to test the document's form alone.
    slow_readout: bool = True
    # True: 读出/率正则统一用 task-step 计数率 r = (40 微步脉冲数)/40；False: 旧的双指数滤波 r。
    rate_count: bool = False
    tau_slow: float = 2000.0
    surrogate_width: float = 2.0
    # Scale the local spike Jacobian, not the loss or the forward spikes.
    # Full-trial adjoints at gain=1 overflow before the optimizer is called.
    surrogate_gain: float = 0.01
    seed: int = 1
    checkpoint_steps: int = 100
    tbptt_tasks: int = 5
    readout: str = 'filtered'

    def __post_init__(self):
        if not math.isfinite(self.surrogate_gain) or self.surrogate_gain <= 0:
            raise ValueError('surrogate_gain must be finite and positive')
        if min(self.n_e, self.n_i, self.dt, self.task_dt) <= 0:
            raise ValueError('Positive population sizes and time steps required')
        if not math.isclose(self.task_dt / self.dt, round(self.task_dt / self.dt)):
            raise ValueError('task_dt must be an integer multiple of dt')
        if not 0 < self.channels <= self.pool_size:
            raise ValueError('Invalid background channel count')
        if self.readout not in ('filtered', 'spike_count', 'conductance'):
            raise ValueError('Unknown readout mode')


def surrogate_spike(voltage, threshold, width, gain):
    """Traceable straight-through spike with the logistic surrogate slope."""
    soft = gain * torch.sigmoid((voltage - threshold) / width)
    hard = (voltage >= threshold).to(voltage.dtype)
    return hard + (soft - soft.detach())


class _MicroUnroll(nn.Module):
    """Fixed-length differentiable microstep graph used by the fast path."""
    def __init__(self, parent, steps):
        super().__init__()
        self.parent = parent
        self.steps = int(steps)

    def forward(self, state, external, gs):
        feature_dim = (2 * (self.parent.cfg.n_e + self.parent.cfg.n_i)
                       if self.parent.cfg.readout == 'conductance'
                       else self.parent.cfg.n_e)
        feature_sum = torch.zeros(state[0].shape[0], feature_dim,
                                  device=state[0].device, dtype=state[0].dtype)
        for k in range(self.steps):
            state = self.parent.step(state, external[k], gs)
            feature_sum = feature_sum + self.parent.features(state)
        return state, feature_sum



def membrane_step(v, ge, gi, tau, rest, dt, jacobian=False):
    """Exact voltage for conductances held fixed over one microstep, before reset."""
    leak_i = 1.0 / tau + gi
    lam = leak_i + ge
    equilibrium = rest * leak_i / lam
    decay = torch.exp(-dt * lam)
    offset = (v - equilibrium) * decay
    candidate = equilibrium + offset
    if not jacobian:
        return candidate
    # Both conductances change the equilibrium AND the decay factor.
    gain = (1.0 - decay) / lam
    d_ge = -equilibrium * gain - dt * offset
    d_gi = (rest - equilibrium) * gain - dt * offset
    return candidate, decay, d_ge, d_gi


class EINetwork(nn.Module):
    """State = v, xe, xi, ge, gi, spike, refractory, read_decay, read_rise.

    The two readout traces filter emitted E spikes, not incoming conductance.
    Their difference implements the official Tempotron kernel.
    """
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or EIConfig()
        c = self.cfg
        n = c.n_e + c.n_i
        self.micro_steps = round(c.task_dt / c.dt)
        # A coupling scale is attached to the presynaptic source neuron.
        # g_ee/g_ie are E-source blocks; g_ei/g_ii are I-source blocks.
        for name, size in [('g_ee', c.n_e), ('g_ie', c.n_e),
                           ('g_ei', c.n_i), ('g_ii', c.n_i)]:
            initial = torch.full((size,), getattr(c, name))
            self.register_parameter('raw_' + name, nn.Parameter(torch.log(torch.expm1(initial))))
        self.encoder = nn.Linear(c.n_input, n)
        nn.init.xavier_uniform_(self.encoder.weight, gain=c.encoder_gain)
        nn.init.zeros_(self.encoder.bias)
        if c.readout == 'conductance':
            feature_dim = 2 * n
        else:
            feature_dim = 2 * c.n_e if c.slow_readout else c.n_e
        self.readout = nn.Linear(feature_dim, c.n_output)
        nn.init.xavier_uniform_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        if getattr(c, 'readout_nonneg', False):
            # 非负读出：raw 存逆 softplus，使初始有效权重 = |xavier|
            with torch.no_grad():
                _w0 = self.readout.weight.data.abs().clamp_min(1e-4)
                self.readout.weight.data.copy_(torch.log(torch.expm1(_w0)))
            if getattr(c, 'readout_inh_pool', False):
                # 独立的非负抑制读出通路（初始近似 0）
                self.readout_i = nn.Parameter(torch.full((c.n_output, feature_dim), -6.0))
        self.register_buffer('tau_mem', torch.cat([torch.full((c.n_e,), c.tau_e), torch.full((c.n_i,), c.tau_i)]))
        self.register_buffer('ref_steps', torch.cat([torch.full((c.n_e,), math.ceil(c.ref_e/c.dt)), torch.full((c.n_i,), math.ceil(c.ref_i/c.dt))]))
        self.register_buffer('external_g', torch.cat([torch.full((c.n_e,), c.g_eo), torch.full((c.n_i,), c.g_io)]))
        generator = torch.Generator().manual_seed(c.seed + 777)
        selection = torch.zeros(c.pool_size, n)
        for j in range(n):
            selection[torch.randperm(c.pool_size, generator=generator)[:c.channels], j] = 1
        self.register_buffer('selection', selection)
        # 恒常 tonic 偏置（每个神经元每微步的电导增量）；用于把静息态抬到目标率
        self.register_buffer('tonic', torch.zeros(c.n_e + c.n_i))
        self.a_de = math.exp(-c.dt/c.tau_de)
        self.a_di = math.exp(-c.dt/c.tau_di)
        self.a_r = math.exp(-c.dt/c.tau_r)
        self.a_slow = math.exp(-c.task_dt/c.tau_slow)
        self._micro_graphs = {}
        self._compiled_micro_graphs = {}

    def couplings(self):
        if getattr(self.cfg, 'g_normalized', False):
            # 归一化模式：θ = softplus(raw_g) 是训练量（初值 1.0），块尺度 g_ref 放外面
            c = self.cfg
            ref = {'g_ee': c.g_ref_ee, 'g_ie': c.g_ref_ie, 'g_ei': c.g_ref_ei, 'g_ii': c.g_ref_ii}
            out = tuple(F.softplus(getattr(self, 'raw_' + k)) * ref[k]
                        for k in ('g_ee', 'g_ie', 'g_ei', 'g_ii'))
        else:
            out = tuple(F.softplus(getattr(self, 'raw_' + k)) for k in ('g_ee', 'g_ie', 'g_ei', 'g_ii'))
        if getattr(self, '_no_autapse', False):
            # 自突触消融（--no_autapse）：乘 0/1 掩码 ⇒ 对角不参与动力学，且对角参数梯度为 0
            ee, ie, ei, ii = out
            out = (ee * (1.0 - torch.eye(ee.shape[0], device=ee.device, dtype=ee.dtype)), ie, ei,
                   ii * (1.0 - torch.eye(ii.shape[0], device=ii.device, dtype=ii.dtype)))
        return out

    def initial_state(self, batch, generator=None, reference=False):
        c = self.cfg
        if not reference:
            z = torch.zeros(batch, c.n_e+c.n_i, device=self.tau_mem.device)
            r = torch.zeros(batch, c.n_e, device=z.device)
            return (torch.full_like(z, c.v_rest), z.clone(), z.clone(), z.clone(),
                    z.clone(), z.clone(), z.long(), r, r.clone(), r.clone())
        def rand():
            return torch.rand(batch, c.n_e+c.n_i, device=self.tau_mem.device, generator=generator)
        v = c.v_reset + rand() * (c.v_th-c.v_reset)
        ge, gi, xe, xi = 200*rand(), 200*rand(), .4*rand(), .4*rand()
        # Match EIBatch's initial distribution literally (including its 200 scale).
        z = torch.zeros_like(v)
        r = torch.zeros(batch, c.n_e, device=v.device)
        return v, xe, xi, ge, gi, z, z.long(), r, r.clone(), r.clone()

    def background(self, steps, batch, generator=None):
        c = self.cfg
        rate = torch.full((steps, batch, c.pool_size), c.poisson_hz*c.dt/1000,
                          device=self.tau_mem.device)
        events = torch.poisson(rate, generator=generator)
        return (events @ self.selection) * self.external_g

    @staticmethod
    def _couple(src, gain):
        """gain 为每源向量 (n,) 或 (target, source) 矩阵；两种都支持。"""
        if gain.dim() == 2:
            return src @ gain.t()
        return (src * gain).sum(-1, keepdim=True)

    def drive_from_spikes(self, spikes, couplings):
        """脉冲 -> E/I 驱动；子类覆盖以支持延迟/可学习 tau。"""
        c = self.cfg
        gee, gie, gei, gii = self.couplings() if couplings is None else couplings
        se, si = spikes[:, :c.n_e], spikes[:, c.n_e:]
        de = torch.cat([self._couple(se, gee).expand(-1, c.n_e),
                        self._couple(se, gie).expand(-1, c.n_i)], -1)
        di = torch.cat([self._couple(si, gei).expand(-1, c.n_e),
                        self._couple(si, gii).expand(-1, c.n_i)], -1)
        return de, di


    def rate_state(self, state, spikes):
        """state[9:] 的更新；默认透传（不维护率态）。"""
        return tuple(state[9:])

    def inhibitory_tau(self):
        return self.cfg.tau_di, self.a_di

    def step(self, state, external, gs=None):
        c = self.cfg
        v, xe, xi, ge, gi, s, ref, rd, rr = state[:9]
        de, di = self.drive_from_spikes(s, gs)
        tau_di, a_di = self.inhibitory_tau()
        # Packed external channels are [excitatory targets, inhibitory targets].
        if external.shape[-1] == 2 * v.shape[-1]:
            external_e, external_i = external.chunk(2, dim=-1)
        else:
            external_e, external_i = external, 0.0
        extra = ()
        if getattr(c, 'tau_only', False):
            ae, ai = self.recurrent_decay()
            # Store total xe and the fixed-filter external component separately.
            # The correction is exactly zero at the original decay.
            xo = state[10]
            extra = (self.a_de*xo + external_e,)
            xe = self.a_de*xe + (ae-self.a_de)*(xe-xo) + de + external_e
            xi = ai*xi + di
        else:
            xe = self.a_de*xe + de + external_e
            xi = a_di*xi + di + external_i
        ge = self.a_r*ge + (1-self.a_r)*xe/c.tau_de
        gi = self.a_r*gi + (1-self.a_r)*xi/tau_di
        refractory = ref > 0
        candidate = membrane_step(v, ge, gi, self.tau_mem, c.v_rest, c.dt)
        candidate = torch.where(refractory, c.v_reset, candidate)
        s = surrogate_spike(candidate, c.v_th, c.surrogate_width, c.surrogate_gain) * (~refractory)
        fired = s.detach().bool()
        v = torch.where(fired, c.v_reset, candidate)
        ref = torch.where(fired, self.ref_steps, (ref-1).clamp_min(0))
        rd, rr = self.a_de*rd+s[:,:c.n_e], self.a_r*rr+s[:,:c.n_e]
        return (v, xe, xi, ge, gi, s, ref, rd, rr) + self.rate_state(state, s) + extra

    def _get_micro_graph(self, steps, state, external, gs):
        key = (int(steps), state[0].device.type, state[0].device.index)
        graph = self._micro_graphs.get(key)
        if graph is None:
            graph = torch.jit.trace(_MicroUnroll(self, steps),
                                    (state, external, gs), strict=False,
                                    check_trace=False)
            self._micro_graphs[key] = graph
        return graph

    def _get_compiled_micro_graph(self, steps):
        if not hasattr(torch, 'compile'):
            raise RuntimeError('This PyTorch build has no torch.compile')
        graph = self._compiled_micro_graphs.get(int(steps))
        if graph is None:
            graph = torch.compile(_MicroUnroll(self, steps), backend='inductor',
                                  mode='reduce-overhead')
            self._compiled_micro_graphs[int(steps)] = graph
        return graph

    def readout_forward(self, x):
        """读出：默认线性；非负模式用 softplus 参数化，可选独立抑制池。"""
        c = self.cfg
        if not getattr(c, 'readout_nonneg', False):
            return self.readout(x)
        w = torch.nn.functional.softplus(self.readout.weight)
        if getattr(c, 'readout_inh_pool', False) and hasattr(self, 'readout_i'):
            w = w - torch.nn.functional.softplus(self.readout_i)
        return torch.nn.functional.linear(x, w, self.readout.bias)

    def features(self, state):
        if self.cfg.readout == 'spike_count' or getattr(self.cfg, 'rate_count', False):
            # task-step 计数率：每微步 脉冲数 * 1000/dt，再经 forward 的 40 微步平均
            # → r = (40 微步脉冲数)/40 的放电率（25 Hz 单位）
            return state[5][:,:self.cfg.n_e] * (1000.0/self.cfg.dt) / 25.0
        if self.cfg.readout == 'conductance':
            return torch.cat([state[3], state[4]], -1) * 10
        return (state[7]-state[8]) / (25*(self.cfg.tau_de-self.cfg.tau_r)/1000)

    def block(self, state, task_drive, bg, gs):
        features = []
        for b in bg.unbind(0):
            state = self.step(state, task_drive+b, gs)
            features.append(self.features(state))
        return state, torch.stack(features).sum(0)

    def forward(self, x, state=None, generator=None, strategy='checkpoint', return_state=False):
        if strategy not in ('eager', 'checkpoint', 'tbptt', 'fused', 'compiled', 'triton'):
            raise ValueError('Unknown strategy')
        if x.ndim != 3 or x.shape[-1] != self.cfg.n_input:
            raise ValueError('Expected [time, batch, n_input]')
        c = self.cfg
        state = self.initial_state(x.shape[1], generator) if state is None else state
        # state[9] is the slow readout trace: a leaky integral of the per-task-step
        # feature, and the only variable whose backward reaches across a delay
        # without passing through the recurrent Jacobian.
        state, slow = state[:9], state[9]
        # Zero task vector adds exactly zero drive during baseline validation.
        drive = F.softplus(self.encoder(x))*c.input_hz*c.dt/1000*self.external_g
        drive = drive * (x.abs().sum(-1,keepdim=True)>0) + self.tonic
        gs = self.couplings()
        outputs = []
        for t in range(len(x)):
            feature_sum = 0
            for start in range(0, self.micro_steps, c.checkpoint_steps):
                count = min(c.checkpoint_steps, self.micro_steps-start)
                bg = self.background(count, x.shape[1], generator)
                if strategy == 'triton':
                    from ei_triton import unroll
                    state, feat = unroll(state, drive[t] + bg, gs, c)
                elif strategy == 'compiled':
                    state, feat = self._get_compiled_micro_graph(count)(
                        state, drive[t] + bg, gs)
                elif strategy == 'fused':
                    state, feat = self._get_micro_graph(count, state, drive[t]+bg, gs)(
                        state, drive[t]+bg, gs)
                elif strategy == 'checkpoint' and torch.is_grad_enabled():
                    state, feat = checkpoint(self.block, state, drive[t], bg, gs, use_reentrant=False)
                else:
                    state, feat = self.block(state, drive[t], bg, gs)
                feature_sum = feature_sum + feat
            step_feature = feature_sum/self.micro_steps
            if c.slow_readout:
                slow = self.a_slow*slow + step_feature
                # (1 - a_slow) normalises the trace to the mean feature, so both
                # readout channels have the same scale.
                read_input = torch.cat([step_feature, slow*(1 - self.a_slow)], -1)
            else:
                read_input = step_feature
            outputs.append(torch.sigmoid(self.readout_forward(read_input)))
            if strategy == 'tbptt' and (t + 1) % self.cfg.tbptt_tasks == 0:
                state = tuple(z.detach() for z in state)
        y = torch.stack(outputs)
        state = state[:9] + (slow,)
        return (y, state) if return_state else y

    def config_dict(self):
        return asdict(self.cfg)


def rate_spike_scale(dt):
    """r = 1 对应 25 Hz：把率态换算成脉冲率（消除 dt 依赖）。"""
    return 1000.0 / (25.0 * dt)


def delay_steps(cfg):
    """每个延迟块的微步数（ee/ie/ei/ii），0 表示无延迟。"""
    return {k: int(round(getattr(cfg, 'delay_' + k, 0.0) / cfg.dt)) for k in ('ee', 'ie', 'ei', 'ii')}
