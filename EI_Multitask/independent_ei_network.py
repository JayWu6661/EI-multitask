"""Independent conductance per directed synapse; separate from vector EINetwork.

Rows index postsynaptic targets, columns presynaptic sources. Four positive
matrices are plastic, with Dale signs supplied by the conductance equation.
The encoder, synaptic physics and refractory policy match EINetwork.
Readout uses one exponentially integrated E-spike state r.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .ei_network import EIConfig, EINetwork, surrogate_spike, rate_spike_scale, delay_steps
except ImportError:
    from ei_network import EIConfig, EINetwork, surrogate_spike, rate_spike_scale, delay_steps


@dataclass
class IndependentEIConfig(EIConfig):
    coupling_mode: str = 'independent_matrix'
    tau_only: bool = False  # fixed gain, log decay ratios [source type, target]
    readout: str = 'rate_state'
    slow_readout: bool = False
    tau_rate: float = 100.0
    # Number of task-boundary rate states pooled for the output.  A short
    # window makes the decoder robust to the rate-trace lag in fast synapses.
    readout_window: int = 5
    # Background-only settling time used to draw a steady initial state.
    # Zero preserves the historical zero-conductance initialization.
    initial_warmup_ms: float = 0.0
    # Axonal (conduction + synaptic transmission) delays per coupling block, in ms.
    # 0.0 reproduces the original zero-delay model exactly.  Names follow the
    # block convention: ee = E->E, ie = E->I, ei = I->E, ii = I->I.
    # Triton implements delayed forward and adjoint with differentiable tails.
    # checkpoint/fused/compiled use the eager reference when delays are active.
    delay_ee: float = 0.0
    delay_ie: float = 0.0
    delay_ei: float = 0.0
    delay_ii: float = 0.0
    # 归一化耦合：raw_g 存 θ（初值 1.0），物理 g = g_ref·softplus(θ)，块尺度放外面。
    # 置 False 时保持历史语义 g = softplus(raw_g)（旧 ckpt 必须用 False）。
    g_normalized: bool = False
    g_ref_ee: float = 0.006
    g_ref_ie: float = 0.012
    g_ref_ei: float = 0.090
    g_ref_ii: float = 0.155
    # ── timecode 读出：0-360 度映射为时间，群体发放的时间重心 = 方向 ──
    # 窗长 / 相位槽数 / 目标调谐波宽度（与任务 y 的 σ=π/8 一致）
    tc_window_ms: float = 300.0
    tc_slots: int = 15
    tc_sigma_rad: float = math.pi / 8
    # 速率辅助头（bootstrap）辅助期步数与初始混合权重
    tc_aux_steps: int = 6000
    tc_aux_lambda0: float = 0.5
    # 首脉冲加权：>0 时槽权重 = exp(-k/tc_tau_slots)，让窗内最早的脉冲占主导
    # （等价于"只读首脉冲"，但保持可微；0 = 均匀加权，即窗口时间重心）
    tc_tau_slots: float = 0.0
    # ── ring_softmax 读出：输出 = 0.05 + 0.8·softmax(ring_logits / T) ──
    # gate 仍用独立 sigmoid；T 可学习（控制调谐波宽度），初值对应 σ≈π/8
    ring_T_init: float = 0.1
    # ── 输入层：n_input+1 个 LIF 输入神经元（每维一个 + 1 个偏置），
    #    脉冲经 input_w (n_e, n_input+1) 投到 E 群体（替代原来的 encoder 电流）──
    input_layer: bool = False
    # True: 脉冲经 W((n_e+n_i)×n_input) 同时驱动 E 和 I；False: 只驱动 E
    input_all: bool = False
    # 输入权重的行和倍数（相对 external_g）：决定输入驱动的绝对强度
    input_w_mult: float = 2.0
    # True: 输入权重参数化为 softplus(raw)，恒非负（保证电导 ≥0、λ>0）
    input_w_nonneg: bool = False
    # True: 输入层加逐神经元恒常偏置（对应 encoder 的 softplus(b) 地板）
    input_bias: bool = False
    input_bias0: float = 0.02
    # True: 读出权重非负（softplus 参数化）；readout_inh_pool 再加一条独立的非负抑制读出通路
    readout_nonneg: bool = False
    readout_inh_pool: bool = False
    input_F_hz: float = 1000.0
    input_ref_steps: int = 4
    # 输入整流：'softplus'（原行为，softplus(0)=0.693 带来常数地板）或 'relu'（无地板）
    input_rect: str = 'softplus'
    input_shift: float = 0.0
    # 输入 LIF（电流 → 脉冲）：膜时间常数与阈值
    input_tau_v_ms: float = 20.0
    input_vth: float = 1.0
    # 85 脉冲经 W(205×85) 投到 E 后的统一增益（补偿有符号权重的正负相消）
    input_gain: float = 40.0
    # 输入层权重：每列的范数（单脉冲效力）。列归一化后各维等权。
    # 0.5 时驱动约 encoder 通路的 3%，初始网络 E 率 13.3 → 26 Hz，无沉默、无饱和。
    input_w_scale: float = 0.5
    # 读出 r 作为循环输入：I = W_in x + W_rec r（rate-based recurrence）
    rate_recurrent: bool = False
    rate_rec_init: float = 0.02
    rate_rec_scale: float = 1.0

    def __post_init__(self):
        # Validate the common physics without changing the shared config's API.
        base = {name: getattr(self, name) for name in EIConfig.__dataclass_fields__}
        base['readout'] = 'filtered'
        EIConfig(**base)
        if self.coupling_mode != 'independent_matrix':
            raise ValueError('IndependentEIConfig requires independent_matrix couplings')
        if self.readout not in ('rate_state', 'timecode', 'ring_softmax') or self.slow_readout:
            raise ValueError('Independent model requires rate_state/timecode/ring_softmax readout, '
                             'without slow concatenation')
        if self.readout == 'ring_softmax' and not (math.isfinite(self.ring_T_init) and self.ring_T_init > 0):
            raise ValueError('ring_T_init must be finite and positive')
        if self.readout == 'timecode':
            if int(self.tc_slots) != self.tc_slots or self.tc_slots < 2:
                raise ValueError('tc_slots must be an integer >= 2')
            if not math.isfinite(self.tc_window_ms) or self.tc_window_ms <= 0:
                raise ValueError('tc_window_ms must be finite and positive')
            if not (0.0 < self.tc_aux_lambda0 <= 1.0):
                raise ValueError('tc_aux_lambda0 must be in (0, 1]')
        if not math.isfinite(self.tau_rate) or self.tau_rate <= 0:
            raise ValueError('tau_rate must be finite and positive')
        if int(self.readout_window) != self.readout_window or self.readout_window < 1:
            raise ValueError('readout_window must be a positive integer')
        if not math.isfinite(self.initial_warmup_ms) or self.initial_warmup_ms < 0:
            raise ValueError('initial_warmup_ms must be finite and non-negative')
        if not math.isclose(self.initial_warmup_ms / self.dt,
                            round(self.initial_warmup_ms / self.dt), rel_tol=0, abs_tol=1e-7):
            raise ValueError('initial_warmup_ms must be an integer multiple of dt')
        for name in ('delay_ee', 'delay_ie', 'delay_ei', 'delay_ii'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError('%s must be finite and non-negative' % name)


class IndependentEINetwork(EINetwork):
    """N² independent raw_g entries, with g_ji = softplus(raw_g_ji).

    No tied rows, low-rank factors, residuals, masks or shared trainable base.
    Uniform initialization matches the old vector network, but each matrix
    entry has separate storage and receives its own target/source gradient.
    """

    def __init__(self, cfg=None):
        cfg = cfg or IndependentEIConfig()
        if not isinstance(cfg, IndependentEIConfig):
            values = asdict(cfg)
            values.update(readout='rate_state', slow_readout=False)
            cfg = IndependentEIConfig(**values)
        super().__init__(cfg)
        c = self.cfg
        if c.tau_only:
            if (c.input_layer or c.rate_count or c.rate_recurrent or c.readout != 'rate_state' or
                    any(delay_steps(c).values()) or not (5 <= c.tau_de <= 200 and 5 <= c.tau_di <= 200)):
                raise ValueError('tau_only requires DC input, rate_state, zero delays and 5..200 ms reference')
            self.log_tau_ratio = nn.Parameter(torch.zeros(2, c.n_e+c.n_i))
            self.register_buffer('tau_ref', torch.tensor([[c.tau_de], [c.tau_di]],
                                                        dtype=torch.float32), persistent=False)
        self.a_rate = math.exp(-c.dt/c.tau_rate)
        # Triton 反传模式：0=完整 BPTT；1=对称 e-prop（截断全部跨神经元 spike 梯度）；
        # 2=e-prop + I→E 反馈（只保留 I→E 的跨神经元 spike 梯度）。只影响 triton 策略。
        self.triton_eprop = 0
        if getattr(self.cfg, 'rate_recurrent', False):
            self.w_rec = torch.nn.Parameter(
                torch.randn(self.cfg.n_e, self.cfg.n_e)
                * float(self.cfg.rate_rec_init) / (self.cfg.n_e ** 0.5))
        self._rec_r = None
        # 输入层：85 个 LIF（每维一个，电流无 W），脉冲经 W(205×85, 可训练) 投到 205 E。
        # 行和归一化：每行权重和 = g0（external_g），于是 drive_i = (加权平均脉冲率)·g0，
        # 与"有多少维同时活跃"无关（否则 32 个刺激维同时放电会放大十几倍 → 发散）。
        if getattr(c, 'input_layer', False):
            torch.manual_seed(int(c.seed))
            g0 = float(torch.as_tensor(self.external_g).flatten()[0])
            n_out = (c.n_e + c.n_i) if getattr(c, 'input_all', False) else c.n_e
            w = torch.rand(n_out, c.n_input)
            w = w / w.sum(1, keepdim=True) * (g0 * float(getattr(c, 'input_w_mult', 2.0)))
            if getattr(c, 'input_w_nonneg', False):
                # 非负约束：存 raw，前向用 softplus(raw) ⇒ 有效权重恒 >0，电导不会被压成负值
                self.input_w = nn.Parameter(torch.log(torch.expm1(w.clamp_min(1e-6))))
            else:
                self.input_w = nn.Parameter(w)
            if getattr(c, 'input_bias', False):
                b0 = float(getattr(c, 'input_bias0', 0.02))
                self.input_b = nn.Parameter(torch.full((n_out,), float(torch.log(torch.expm1(torch.tensor(b0))))))
        # Keep the established rate units: r=1 represents 25 Hz. This fixed
        # conversion removes dt dependence from the readout feature magnitude.
        self.rate_spike_scale = rate_spike_scale(c.dt)          # 单一常量定义（I-5）
        for tag, target in (('ee', c.n_e), ('ie', c.n_i),
                            ('ei', c.n_e), ('ii', c.n_i)):
            name = 'raw_g_' + tag
            vector = getattr(self, name).detach()
            # clone materializes all target rows; expand alone would tie them.
            setattr(self, name, nn.Parameter(vector[None, :].expand(target, -1).clone()))
        if getattr(c, 'g_normalized', False):
            # 归一化模式：raw_g 存 θ，初值 1.0（物理 g = g_ref·softplus(θ)，块尺度在外面）
            theta0 = math.log(math.expm1(1.0))
            for tag in ('ee', 'ie', 'ei', 'ii'):
                getattr(self, 'raw_g_' + tag).data.fill_(theta0)
        # Per-block axonal delay in microsteps; 0 keeps the original code path.
        self._delay_steps = delay_steps(c)                      # 单一常量定义（I-5）
        self._max_delay = max(self._delay_steps.values())
        self._spike_hist = None
        self._delay_zeros = None
        self._triton_tail = None
        self._readout_history = None
        # ── timecode 状态（只在 readout='timecode' 时使用）──
        self._tc_buf = None          # 最近 tc_slots 个 task step 的脉冲计数（列表）
        self._tc_prev_r = None       # 上一个 task step 的 rate state，用于反解计数
        self._tc_done = 0            # 已训练步数（辅助头退火用）
        self.last_tc_R = None        # 诊断：相位集中度 R
        self.last_tc_pen = None      # 雪崩约束：每单元每周期超出 1 个脉冲的量（loss 用）
        if c.readout == 'ring_softmax':
            # 可学习温度：ring 输出 = 0.05 + 0.8·softmax(logits / T)
            self.log_T = nn.Parameter(torch.tensor(math.log(max(float(c.ring_T_init), 1e-3))))
        if c.readout == 'timecode':
            # 相位表（32 个 preferred direction，与任务 y 的 ring 对齐）
            pref = torch.arange(c.n_output - 1, dtype=torch.float64) * 2 * math.pi / (c.n_output - 1)
            self.register_buffer('tc_pref', pref.to(torch.float32))

    @classmethod
    def from_shared(cls, shared):
        """Copy a shared network into independent matrices without changing it.

        Copies recurrent weights, encoder and buffers. The new r decoder is
        initialized separately because its feature semantics have changed.
        Start a new optimizer; vector Adam moments do not match matrix shapes.
        """
        if isinstance(shared, cls):
            raise ValueError('Expected the shared vector EINetwork')
        ref = next(shared.parameters())
        model = cls(shared.cfg).to(device=ref.device, dtype=ref.dtype)
        source = shared.state_dict()
        converted = {}
        for name, value in model.state_dict().items():
            if name.startswith('readout.'):
                converted[name] = value
                continue
            old = source[name]
            if name.startswith('raw_g_'):
                old = old[None, :].expand_as(value).clone()
            converted[name] = old
        model.load_state_dict(converted, strict=True)
        model.train(shared.training)
        return model

    # ================= 稳态初始化 (theory-seeded + background-settled) =================
    def rate_guess(self, rate_guess_hz=None):
        """粗略估计 E/I 群体率 (Hz), 用于理论播种。"""
        c = self.cfg
        if rate_guess_hz is not None:
            rates = np.array([rate_guess_hz['e'], rate_guess_hz['i']], dtype=float)
            method = 'user-supplied rate guess'
        else:
            ee, ie, ei, ii = [g.detach().cpu().numpy() for g in self.couplings()]
            e_strength = np.array([ee.sum(1).mean(), ie.sum(1).mean()])
            i_strength = np.array([ei.sum(1).mean(), ii.sum(1).mean()])
            fe = c.dt/((1-self.a_de)*c.tau_de)
            fi = c.dt/((1-self.a_di)*c.tau_di)
            beta = (c.v_rest-c.v_th)/c.v_th
            background = np.array([c.g_eo, c.g_io])*c.channels*c.poisson_hz/1000
            matrix = np.column_stack([fe*e_strength/1000, -beta*fi*i_strength/1000])
            rhs = beta/np.array([c.tau_e, c.tau_i])-fe*background
            rates = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
            method = 'near-threshold population balance (rough seed)'
            if (rates < 0).any():
                method += '; negative rates clipped: closure is not self-consistent'
        rates = np.clip(rates, 0, 1000/(np.array([c.ref_e, c.ref_i])+c.dt))
        return np.concatenate([np.full(c.n_e, rates[0]), np.full(c.n_i, rates[1])]), method

    def synaptic_moments(self, rates_hz):
        """按源放电率算每步输入与滤波状态的稳态矩 (均值/标准差)。"""
        c = self.cfg
        ee, ie, ei, ii = [g.detach().cpu().numpy() for g in self.couplings()]
        we, wi = np.concatenate([ee, ie]), np.concatenate([ei, ii])
        selected, external = self.selection.cpu().numpy().sum(0), self.external_g.cpu().numpy()
        mean_e = c.dt/1000*(we@rates_hz[:c.n_e] + external*selected*c.poisson_hz)
        mean_i = c.dt/1000*(wi@rates_hz[c.n_e:])
        var_e = c.dt/1000*((we**2)@rates_hz[:c.n_e] + external**2*selected*c.poisson_hz)
        var_i = c.dt/1000*((wi**2)@rates_hz[c.n_e:])
        out = {}
        for tag, mu, variance, a, tau in (('e', mean_e, var_e, self.a_de, c.tau_de),
                                          ('i', mean_i, var_i, self.a_di, c.tau_di)):
            b, factor = self.a_r, (1-self.a_r)/tau
            mx, vx = mu/(1-a), variance/(1-a*a)
            vg = factor**2*vx*(1+a*b)/((1-a*b)*(1-b*b))
            out['x_'+tag+'_mean'], out['x_'+tag+'_sd'] = mx, np.sqrt(vx)
            out['g_'+tag+'_mean'], out['g_'+tag+'_sd'] = mx/tau, np.sqrt(vg)
        return out

    def recurrent_tau(self):
        return self.tau_ref * self.log_tau_ratio.exp()

    def recurrent_decay(self):
        # Compute once per Triton rollout. Keep gains at the checkpoint values.
        return torch.exp(-self.cfg.dt / self.recurrent_tau().double()).float()

    @torch.no_grad()
    def project_tau(self):
        self.log_tau_ratio.clamp_((5 / self.tau_ref).log(), (200 / self.tau_ref).log())

    def enable_learnable_tau_di(self):
        """把 tau_di 变成可学习参数 (log 参数化, 保证为正)。"""
        if getattr(self,'tau_di_raw',None) is None:
            self.tau_di_raw = nn.Parameter(torch.tensor(math.log(self.cfg.tau_di), dtype=torch.float32))
        return self.tau_di_raw

    def learnable_tau_di(self):
        """可学习时返回 tau_di 的可微 0 维张量, 否则 None (triton 路径用它作为内核输入)。"""
        raw = getattr(self,'tau_di_raw',None)
        return None if raw is None else torch.exp(raw)

    def default_warmup_ms(self):
        """预热时长: >=20 倍最慢有效时间常数, 且不小于 3000 ms, 按 task_dt 向上取整。"""
        c = self.cfg
        slowest = max(c.tau_de, c.tau_di, c.tau_r, c.tau_rate, c.tau_e, c.tau_i)
        if c.tau_only:
            slowest = max(slowest, float(self.recurrent_tau().max()))
        requested = max(c.initial_warmup_ms, 3000.0, 20.0*slowest + max(c.delay_ee, c.delay_ie, c.delay_ei, c.delay_ii))
        return math.ceil(requested/c.task_dt)*c.task_dt

    @torch.no_grad()
    def theoretical_state(self, batch, generator=None, seed=17):
        """按稳态矩采样联合状态 (batch 份独立实现), 返回 (state, rates, method)。"""
        c = self.cfg
        rates, method = self.rate_guess()
        rng = np.random.default_rng(seed)

        def source_pair(source_rates, a, tau):
            p = np.asarray(source_rates)*c.dt/1000
            mx, vx = p/(1-a), p/(1-a*a)
            b, factor = self.a_r, (1-self.a_r)/tau
            vg = factor**2*vx*(1+a*b)/((1-a*b)*(1-b*b))
            cov = factor*vx/(1-a*b)
            sd_x = np.sqrt(vx)
            coefficient = np.divide(cov, sd_x, out=np.zeros_like(cov), where=sd_x > 0)
            z1 = rng.standard_normal((batch, len(p)))
            z2 = rng.standard_normal((batch, len(p)))
            return mx+sd_x*z1, mx/tau+coefficient*z1+np.sqrt(np.maximum(vg-coefficient**2, 0))*z2

        sx_e, sg_e = source_pair(rates[:c.n_e], self.a_de, c.tau_de)
        sx_i, sg_i = source_pair(rates[c.n_e:], self.a_di, c.tau_di)
        sx_bg, sg_bg = source_pair(np.full(c.pool_size, c.poisson_hz), self.a_de, c.tau_de)
        ee, ie, ei, ii = [g.detach().cpu().numpy() for g in self.couplings()]
        we, wi = np.concatenate([ee, ie]), np.concatenate([ei, ii])
        selection, external = self.selection.cpu().numpy(), self.external_g.cpu().numpy()
        # 每个源只抽一份实现, 连到它的所有目标共享 (保持共享来源相关)
        xe = np.maximum(sx_e@we.T + (sx_bg@selection)*external, 0)
        ge = np.maximum(sg_e@we.T + (sg_bg@selection)*external, 0)
        xi = np.maximum(sx_i@wi.T, 0)
        gi = np.maximum(sg_i@wi.T, 0)
        tau_mem = self.tau_mem.cpu().numpy()
        lam = 1/tau_mem+ge+gi
        vinf = c.v_rest*(1/tau_mem+gi)/lam
        active = vinf > c.v_th
        q = np.clip(1-c.dt*lam, 1e-6, 1-1e-6)
        steps = np.ones_like(vinf, dtype=int)
        ratio = (vinf[active]-c.v_th)/(vinf[active]-c.v_reset)
        steps[active] = np.maximum(1, np.ceil(np.log(ratio)/np.log(q[active])).astype(int))
        nref = self.ref_steps.cpu().numpy().astype(int)[None, :].repeat(batch, 0)
        phase = np.floor(rng.random(vinf.shape)*(nref+steps)).astype(int)
        ref = np.where(active, np.maximum(nref-phase, 0), 0)
        voltage = np.clip(vinf, c.v_rest, c.v_th-1e-4)
        voltage[active] = c.v_reset
        running = active & (phase > nref)
        voltage[running] = vinf[running]+(c.v_reset-vinf[running])*q[running]**(phase[running]-nref[running])
        spike = (active & (phase == 0)).astype(float)
        rd = rates[:c.n_e]*c.dt/1000/(1-self.a_de)
        rr = rates[:c.n_e]*c.dt/1000/(1-self.a_r)
        rate_state = np.broadcast_to(rates[:c.n_e]/25.0, (batch, c.n_e)).copy()
        values = (voltage, xe, xi, ge, gi, spike, ref, np.broadcast_to(rd, (batch, c.n_e)).copy(),
                  np.broadcast_to(rr, (batch, c.n_e)).copy(), rate_state)
        if c.tau_only:
            values += ((sx_bg @ selection) * external,)
        sample = self.initial_state(batch)
        dev = sample[0].device
        state = tuple(torch.as_tensor(np.ascontiguousarray(v), dtype=t.dtype, device=dev) for v, t in zip(values, sample))
        return state, rates, method

    def _timecode_readout(self, r):
        """timecode 读出：0-360° 映射成时间，群体发放的时间重心 = 方向。

        1) 从 rate state 反解每个 task step 的脉冲计数（数字化一阶滤波的逆）；
        2) 最近 tc_slots 个槽构成相位直方图；每个神经元一票（1/n_i 归一，去除速率偏置）；
        3) 方向 = arg z；R = |z|/活跃神经元数（集中度，作诊断/校准）；
        4) 渲染成 n_output-1 维 ring 调谐波（σ 与任务 y 一致），gate 由速率头给出；
        5) 训练前期用速率头 bootstrap（λ 从 tc_aux_lambda0 线性退火到 0）。
        """
        c = self.cfg
        ms = max(1, int(round(c.task_dt / c.dt)))
        a, scale = self.a_rate, self.rate_spike_scale
        wbar = sum(a ** k for k in range(ms)) / ms
        if self._tc_prev_r is None:
            count = torch.zeros_like(r)
        else:
            count = (r - (a ** ms) * self._tc_prev_r) / ((1.0 - a) * scale * wbar + 1e-12)
            count = torch.clamp(count, min=0.0)
        self._tc_prev_r = r if torch.is_grad_enabled() else r.detach()
        K = int(c.tc_slots)
        if self._tc_buf is None or len(self._tc_buf) != K:
            self._tc_buf = [torch.zeros_like(count) for _ in range(K)]
            self._tc_slot = 0
        slot = int(self._tc_slot) % K
        if slot == 0:                                   # 新周期：清空旧槽
            self._tc_buf = [torch.zeros_like(count) for _ in range(K)]
        self._tc_buf[slot] = count                      # 周期锚定：槽位 = trial 内时间
        self._tc_slot = slot + 1
        W = torch.stack(self._tc_buf, 0)                        # (K, B, n_e)
        # 雪崩约束：每单元在当前周期内超出 1 个脉冲的部分
        n_raw = W.sum(0)                                        # (B, n_e)
        self.last_tc_pen = torch.relu(n_raw - 1.0).mean()
        k = torch.arange(K, device=r.device, dtype=r.dtype)
        tau = float(getattr(c, 'tc_tau_slots', 0.0))
        slot_w = torch.exp(-k / tau) if tau > 0 else torch.ones_like(k)
        phase = k * (2.0 * math.pi / K)
        phasor = torch.complex(torch.cos(phase), torch.sin(phase))   # (K,)
        Ww = W * slot_w[:, None, None]                          # 首脉冲加权
        zc = (Ww * phasor[:, None, None]).sum(0)                # (B, n_e) 复数
        n_i = Ww.sum(0)                                         # (B, n_e)
        vote = zc / torch.clamp(n_i, min=1e-6)
        active = torch.clamp((n_i > 0).sum(-1).to(r.dtype), min=1.0)
        z = vote.sum(-1)                                        # (B,)
        phi = torch.atan2(z.imag, z.real)                       # (B,)
        R = z.abs() / active
        pref = self.tc_pref.to(device=r.device, dtype=r.dtype)
        delta = torch.remainder(pref[None, :] - phi[:, None] + math.pi, 2.0 * math.pi) - math.pi
        bump = 0.8 * torch.exp(-(delta ** 2) / (2.0 * c.tc_sigma_rad ** 2))
        rate_out = torch.sigmoid(self.readout_forward(r))               # (B, n_output) 速率辅助头
        gate = rate_out[:, :1]
        tc_out = torch.cat([gate, gate * bump + (1.0 - gate) * 0.05], dim=-1)
        lam = c.tc_aux_lambda0 * max(0.0, 1.0 - self._tc_done / max(1, int(c.tc_aux_steps)))
        self.last_tc_R = float(R.mean().detach())
        self.last_tc_lambda = lam
        return (1.0 - lam) * tc_out + lam * rate_out

    @torch.no_grad()
    def advance_background(self, state, steps, generator, strategy):
        """Advance a detached pool slice in microsteps, independent of task_dt."""
        c = self.cfg
        if self._max_delay or c.input_layer or c.rate_recurrent or c.readout != 'rate_state':
            raise ValueError('Rolling pool requires zero delays, DC input and rate_state')
        gs = self.couplings()
        if strategy == 'triton':
            try:
                from .ei_independent_triton import unroll
            except ImportError:
                from ei_independent_triton import unroll
            decay = self.recurrent_decay() if c.tau_only else None
        for start in range(0, steps, c.checkpoint_steps):
            count = min(c.checkpoint_steps, steps - start)
            drive = self.background(count, state[0].shape[0], generator) + self.tonic
            if strategy == 'triton':
                state, _ = unroll(state, drive, gs, c, tau_di=self.learnable_tau_di(), decay=decay)
            else:
                for ext in drive.unbind():
                    state = self.step(state, ext, gs)
        return state

    @torch.no_grad()
    def settle(self, batch, generator=None, warmup_ms=None, seed=17):
        """理论播种 -> 纯背景预热 -> 返回已 settled 的完整联合状态 (含延迟历史)。"""
        c = self.cfg
        warmup_ms = self.default_warmup_ms() if warmup_ms is None else float(warmup_ms)
        state, rates, method = self.theoretical_state(batch, generator, seed)
        x = torch.zeros(round(warmup_ms/c.task_dt), batch, c.n_input, device=next(self.parameters()).device)
        _, state = self(x, state=state, strategy=('triton' if c.tau_only and x.is_cuda else 'eager'),
                        generator=generator, return_state=True,
                        run_readout=False)      # 只要状态，跳过 readout（S4d）
        return state, dict(method=method, warmup_ms=warmup_ms, seed_rates_hz=rates)

    @torch.no_grad()
    def steady_pool(self, size, generator=None, warmup_ms=None, seed=17, chunk=16):
        """生成 size 份 settled 联合状态 (分块预热, 防止显存爆)。"""
        parts = None
        done = 0
        while done < size:
            n = min(chunk, size-done)
            state, info = self.settle(n, generator, warmup_ms, seed+done)
            parts = state if parts is None else tuple(torch.cat([a, b], 0) for a, b in zip(parts, state))
            done += n
        return parts, info
    def encoder_preactivation(self, x):
        """训练、评估共用的整流前电位。保留零输入关闭外部驱动的逻辑。"""
        return self.encoder(x) - self.cfg.input_shift

    def features(self, state):
        """E 群率特征（rate/25-Hz 单位）。

        rate_count=True 时返回该微步的脉冲计数率（80·z，80=1000/(25·dt)），
        由 block 对 40 个微步求平均得到 task-step 计数率；
        否则返回 EMA 率状态 state[9]（旧口径）。
        """
        if getattr(self.cfg, 'rate_count', False):
            return state[5][:, :self.cfg.n_e] * (1000.0 / self.cfg.dt) / 25.0
        return state[9]

    def initial_state(self, batch, generator=None, reference=False):
        # A fresh trial starts with an empty delay buffer.
        if self._max_delay > 0:
            # Keep this as a Python ring of tensors: assigning a spike tensor to
            # an in-place device buffer would detach it and break BPTT through
            # the delayed synapse.  The zero tensor is reused for the warm-up
            # part of every trial, where no spike has arrived yet.
            self._spike_hist = []
            self._delay_zeros = None
        else:
            self._spike_hist = None
            self._delay_zeros = None
        self._triton_tail = None
        self._readout_history = None
        state = super().initial_state(batch, generator, reference)
        return state + (torch.zeros_like(state[1]),) if self.cfg.tau_only else state

    def _prepare_delay_history(self, state):
        """Ensure the private history matches a caller-supplied state.

        ``forward(state=...)`` is part of the public streaming API.  A state
        created by another model (or a different batch/device) must not reuse
        stale delayed spikes from a previous trial.
        """
        if self._max_delay <= 0:
            return
        batch, device, dtype = state[0].shape[0], state[0].device, state[0].dtype
        valid = self._spike_hist is not None
        if valid and self._spike_hist:
            head = self._spike_hist[-1]
            valid = (head.shape == (batch, self.cfg.n_e + self.cfg.n_i)
                     and head.device == device and head.dtype == dtype)
        if not valid:
            self._spike_hist = []
            self._delay_zeros = None
        elif not state[0].requires_grad and any(s.requires_grad for s in self._spike_hist):
            # TBPTT callers detach the returned state between windows.  Apply
            # the same boundary to delayed spikes or the next window would
            # retain (and later revisit) the previous autograd graph.
            self._spike_hist = [s.detach() for s in self._spike_hist]

    def _delayed_drive(self, spikes, gs=None):
        """recurrent_drive() but each block reads its own delayed spike vector."""
        c = self.cfg
        ee, ie, ei, ii = self.couplings() if gs is None else gs
        n = len(self._spike_hist)
        if self._delay_zeros is None or self._delay_zeros.shape != spikes.shape \
                or self._delay_zeros.device != spikes.device \
                or self._delay_zeros.dtype != spikes.dtype:
            self._delay_zeros = torch.zeros_like(spikes)

        def source(i):
            k = n - 1 - i
            return self._spike_hist[k] if k >= 0 else self._delay_zeros

        def se(i):
            t = source(i)
            return t[:, :c.n_e]

        def si(i):
            t = source(i)
            return t[:, c.n_e:]

        d = self._delay_steps
        de = torch.cat((se(d['ee']) @ ee.t(), se(d['ie']) @ ie.t()), -1)
        di = torch.cat((si(d['ei']) @ ei.t(), si(d['ii']) @ ii.t()), -1)
        return de, di

    def recurrent_drive(self, spikes, gs=None):
        """Positive E-source and I-source drives, before the physical kernels."""
        c = self.cfg
        ee, ie, ei, ii = self.couplings() if gs is None else gs
        se, si = spikes[:, :c.n_e], spikes[:, c.n_e:]
        de = torch.cat((se @ ee.t(), se @ ie.t()), -1)
        di = torch.cat((si @ ei.t(), si @ ii.t()), -1)
        return de, di

    def signed_weight_matrix(self):
        """Dale-signed matrix view; conductance dynamics use positive magnitudes."""
        ee, ie, ei, ii = self.couplings()
        return torch.cat((torch.cat((ee, -ei), 1),
                          torch.cat((ie, -ii), 1)), 0)

    def drive_from_spikes(self, spikes, couplings):
        if self._max_delay > 0:
            self._spike_hist.append(spikes)
            keep = self._max_delay + 1        # 只留还能被将来微步读到的历史
            if len(self._spike_hist) > keep:
                del self._spike_hist[:-keep]
            return self._delayed_drive(spikes, couplings)
        return super().drive_from_spikes(spikes, couplings)

    def inhibitory_tau(self):
        raw = getattr(self, 'tau_di_raw', None)
        if raw is None:
            return self.cfg.tau_di, self.a_di
        tau_di = torch.exp(raw)               # 可学习 tau_di：实时算衰减与增益
        return tau_di, torch.exp(-self.cfg.dt/tau_di)

    def rate_state(self, state, spikes):
        c = self.cfg
        return (self.a_rate*state[9] + (1-self.a_rate)*self.rate_spike_scale*spikes[:, :c.n_e],)

    @torch.no_grad()
    def _input_spike_train(self, current, tau_v_ms=None):
        """输入 LIF：把 encoder 整流输出当**电流**积分，过阈值发放（解析式，快）。

        current: (T, B, n_tot) 每微步输入电流（与 DC 通路同一单位/量级）。
        一个 task 步内：v ← v + current·steps（无泄漏积分器），k = floor(v/vth)，
        v ← v - k·vth；再把 k 个脉冲均匀放到该步的 steps 个微步上。
        无泄漏时 E[脉冲数/微步] = current/vth，均值与 DC 电流精确匹配。
        返回 (T, micro_steps, B, n_tot)；脉冲本身即驱动（已含电流单位）。
        """
        c = self.cfg
        T, B, n = current.shape
        steps = int(round(c.task_dt / c.dt))
        vth = float(c.input_vth)
        j = torch.arange(steps + 1, device=current.device, dtype=current.dtype)[None, None, :]
        v = torch.zeros(B, n, device=current.device, dtype=current.dtype)
        out = current.new_zeros(T, steps, B, n)
        for t in range(T):
            acc = v + current[t] * (steps / vth)          # 一个 task 步累积的"阈值单位"
            k = torch.floor(acc)
            v = acc - k
            # 精确分配 k·vth 个脉冲到 steps 个微步：允许同一微步多个脉冲
            kv = (k / vth).unsqueeze(-1)                                       # (B,n,1) 总脉冲数
            vals = torch.floor(j * (kv / steps))                               # (B,n,steps+1)
            counts = (vals[..., 1:] - vals[..., :-1]) * vth                    # (B,n,steps)
            out[t] = counts.permute(2, 0, 1)                                    # (steps,B,n)
        return out

    @torch.no_grad()
    def calibrate_input_w(self, xs):
        """按各维实际发放率等化输入驱动：w_j ← w_j / count_j，再列归一化。

        xs: 单个 (T, B, n_input) 张量，或若干这样的张量（多任务）组成的列表。
        使每个输入维对 E 的平均驱动相同，避免"rule 维 500 Hz 恒定"独占驱动。
        """
        c = self.cfg
        xs = list(xs) if isinstance(xs, (list, tuple)) else [xs]
        counts = torch.zeros(c.n_input, device=self.input_w.device, dtype=self.input_w.dtype)
        for x in xs:
            sp = self._input_spike_train(x)               # (T, steps, B, n_in)
            counts = counts + sp.sum(dim=(0, 1, 2)) / max(x.shape[0], 1)
        cnt = (counts / max(len(xs), 1)).clamp(min=1e-3)
        w = self.input_w / cnt[None, :]
        w = w / w.norm(dim=0, keepdim=True).clamp(min=1e-6) * c.input_w_scale
        self.input_w.copy_(w)

    def forward(self, x, state=None, generator=None, strategy='checkpoint', return_state=False,
                rate_trace=None, run_readout=True, feature_baseline=None, feature_trace=None,
                i_rate_trace=None):
        if strategy not in ('eager', 'checkpoint', 'tbptt', 'fused', 'compiled', 'triton'):
            raise ValueError('Unknown strategy')
        if self._max_delay > 0:
            # Delay history is a differentiable Python-side ring.  Reentrant
            # graph capture would replay its mutations during backward and
            # produce wrong gradients, so use the correct eager microstep loop.
            if strategy in ('checkpoint', 'fused', 'compiled'):
                strategy = 'eager'
        if strategy == 'triton':
            try:
                from .ei_independent_triton import unroll, unroll_history, unroll_history_grad
            except ImportError:
                from ei_independent_triton import unroll, unroll_history, unroll_history_grad
        if x.ndim != 3 or x.shape[-1] != self.cfg.n_input:
            raise ValueError('Expected [time, batch, n_input]')
        c = self.cfg
        new_trial = state is None
        if new_trial and getattr(self, 'steady_state_override', None) is not None:
            state = self.steady_state_override
        fresh_state = state is None
        state = self.initial_state(x.shape[1], generator) if fresh_state else state
        if new_trial:
            # A new trial must not see the previous trial's rate-state history.
            # (window=0 training reuses a settled override instead of calling
            # initial_state, so the pooled window would otherwise span trials and
            # drag an already-freed autograd graph into the next backward.)
            self._readout_history = None
            self._tc_buf = None
            self._tc_prev_r = None
            self._rec_r = None
        self._prepare_delay_history(state)
        # 输入层模式：85 维电流各进一个 LIF（每维一个神经元），脉冲**直接**作为对应
        # 网络神经元的外部驱动（恒等映射，无权重矩阵）；其余神经元只受背景驱动。
        # drive 变成 (T, micro_steps, B, n_tot)；否则沿用编码器电流 (T, B, n_tot)。
        if getattr(c, 'input_layer', False):
            # 纯 85 维输入层：x_j 直接作为第 j 个 LIF 的电流 → 脉冲 s_j → W → 目标群体。
            # input_all=True 时 W 为 ((n_e+n_i)×85)，同时驱动 E 与 I；否则只驱动 E。
            scale = c.input_hz * c.dt / 1000.0
            cur = torch.clamp(x, min=0.0) * scale                             # (T,B,n_input)
            spk = self._input_spike_train(cur)                                # (T,steps,B,n_input)
            _w = (torch.nn.functional.softplus(self.input_w)
                  if getattr(c, 'input_w_nonneg', False) else self.input_w)
            # Split each synapse before summing: simultaneous excitation and
            # inhibition must not cancel each other (or background) beforehand.
            d_e = torch.einsum('tmbj,ij->tmbi', spk, _w.relu())
            if getattr(c, 'input_bias', False):
                d_e = d_e + torch.nn.functional.softplus(self.input_b).view(1, 1, 1, -1)
            d_i = torch.einsum('tmbj,ij->tmbi', spk, (-_w).relu())
            if d_e.shape[-1] == c.n_e:
                d_e = F.pad(d_e, (0, c.n_i))
                d_i = F.pad(d_i, (0, c.n_i))
            drive = torch.cat((d_e, d_i), dim=-1)
        else:
            drive = self.encoder_preactivation(x)
            rect = F.relu(drive) if getattr(c, 'input_rect', 'softplus') == 'relu' else F.softplus(drive)
            drive = rect*c.input_hz*c.dt/1000*self.external_g
            drive = drive*(x.abs().sum(-1, keepdim=True)>0) + self.tonic
        drive_is_micro = drive.dim() == 4
        gs = self.couplings()
        if c.tau_only and (strategy not in ('eager', 'checkpoint', 'triton') or self.triton_eprop):
            raise ValueError('tau_only requires full BPTT')
        decay = self.recurrent_decay() if c.tau_only and strategy == 'triton' else None
        tau_di = self.learnable_tau_di() if strategy == 'triton' else None
        triton_tail = self._triton_tail
        if strategy == 'triton' and triton_tail is not None and not state[0].requires_grad:
            triton_tail = triton_tail.detach()
        if strategy == 'triton' and (triton_tail is None or
                triton_tail.shape[1:] != (x.shape[1], c.n_e + c.n_i) or
                triton_tail.device != x.device or triton_tail.dtype != x.dtype):
            triton_tail = x.new_zeros((self._max_delay, x.shape[1], c.n_e + c.n_i))

        # Settle a fresh trial under background drive only.  This changes the
        # initial condition, not the task dynamics: the settled state is
        # detached and all task steps below remain fully trainable.
        warmup_steps = round(c.initial_warmup_ms / c.dt) if fresh_state else 0
        if warmup_steps:
            with torch.no_grad():
                for start in range(0, warmup_steps, c.checkpoint_steps):
                    count = min(c.checkpoint_steps, warmup_steps - start)
                    bg = self.background(count, x.shape[1], generator)
                    if strategy == 'triton':
                        state, _, triton_tail = unroll(
                            state, bg, gs, c, tail=triton_tail, return_tail=True, tau_di=tau_di,
                            eprop=self.triton_eprop, decay=decay)
                    elif strategy == 'fused':
                        state, _ = self._get_micro_graph(count, state, bg, gs)(state, bg, gs)
                    elif strategy == 'compiled':
                        state, _ = self._get_compiled_micro_graph(count)(state, bg, gs)
                    else:
                        task_zero = bg.new_zeros((x.shape[1], c.n_e + c.n_i))
                        state, _ = self.block(state, task_zero, bg, gs)
                state = tuple(z.detach() for z in state)
        outputs = []
        if run_readout and c.readout == 'timecode':
            self._tc_done += 1          # 每个 trial 记一次（辅助头退火按训练 trial 计）
        for t in range(len(x)):
            rec_ext = None
            if getattr(c, 'rate_recurrent', False):
                rprev = self._rec_r
                if rprev is None:
                    rprev = x.new_zeros((x.shape[1], c.n_e))
                rec = rprev @ self.w_rec.t() * float(c.rate_rec_scale)
                rec_ext = F.pad(rec, (0, c.n_i)) if c.n_i > 0 else rec
            rate_acc = None            # rate_count 模式：40 微步脉冲率的累加（r 单位）
            i_rate_acc = None          # i_rate_trace：同一 task step 的 I 群计数率累加
            for start in range(0, self.micro_steps, c.checkpoint_steps):
                count = min(c.checkpoint_steps, self.micro_steps-start)
                bg = self.background(count, x.shape[1], generator)
                ext = drive[t, start:start+count] if drive_is_micro else drive[t]
                if rec_ext is not None:
                    ext = ext + rec_ext
                if ext.shape[-1] == 2 * (c.n_e + c.n_i):
                    # Background remains excitatory and never cancels inhibition.
                    bg = F.pad(bg, (0, c.n_e + c.n_i))
                _feat = None               # 非 triton 分支的逐微步特征之和（rate_count 用）
                if strategy == 'triton':
                    if getattr(c, 'rate_count', False) or i_rate_trace is not None:
                        if torch.is_grad_enabled():
                            # 可微 Triton 路径：历史脉冲回传走 _Unroll.backward（BPTT 用）
                            state, _, _hist, triton_tail = unroll_history_grad(
                                state, ext+bg, gs, c, tail=triton_tail, tau_di=tau_di)
                        else:
                            state, _, _hist, triton_tail = unroll_history(
                                state, ext+bg, gs, c, tail=triton_tail, tau_di=tau_di)
                        _final = torch.stack([state[i] for i in range(7)]
                                             + [torch.zeros_like(state[0])] * 3)
                        _post = torch.cat((_hist[1:], _final.unsqueeze(0)), 0)
                        _sum = _post[:, 5].sum(0)
                        if getattr(c, 'rate_count', False):
                            _r = _sum[:, :c.n_e] * (1000.0 / c.dt) / 25.0
                            rate_acc = _r if rate_acc is None else rate_acc + _r
                        if i_rate_trace is not None:
                            _ri = _sum[:, c.n_e:] * (1000.0 / c.dt) / 25.0
                            i_rate_acc = _ri if i_rate_acc is None else i_rate_acc + _ri
                    else:
                        state, _, triton_tail = unroll(
                            state, ext+bg, gs, c, tail=triton_tail, return_tail=True, tau_di=tau_di,
                            eprop=self.triton_eprop, decay=decay)
                elif strategy == 'fused':
                    state, _feat = self._get_micro_graph(count, state, ext+bg, gs)(state, ext+bg, gs)
                elif strategy == 'compiled':
                    state, _feat = self._get_compiled_micro_graph(count)(state, ext+bg, gs)
                elif drive_is_micro:
                    # 逐微步驱动：eager 参考实现（checkpoint 重入不安全）
                    for k in range(count):
                        if strategy == 'checkpoint' and torch.is_grad_enabled():
                            from torch.utils.checkpoint import checkpoint
                            state, _f = checkpoint(self.block, state, ext[k], bg[k:k+1], gs,
                                                   use_reentrant=False)
                        else:
                            state, _f = self.block(state, ext[k], bg[k:k+1], gs)
                        if _f is not None:
                            _feat = _f if _feat is None else _feat + _f
                elif strategy == 'checkpoint' and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    state, _feat = checkpoint(self.block, state, drive[t], bg, gs, use_reentrant=False)
                else:
                    state, _feat = self.block(state, ext, bg, gs)
                if (getattr(c, 'rate_count', False) and strategy != 'triton'
                        and _feat is not None):
                    rate_acc = _feat if rate_acc is None else rate_acc + _feat
            # Pool recent task-boundary rate states.  The history is deliberately
            # kept outside the recurrent state so old checkpoints remain loadable;
            # detach it at TBPTT boundaries just like the EI state below.
            if i_rate_trace is not None and i_rate_acc is not None:
                i_rate_trace.append(i_rate_acc / float(self.micro_steps))
            if getattr(c, 'rate_count', False) and rate_acc is not None:
                # 内部率状态 r 直接等于本 task step 的平均脉冲计数率（不用 EMA）
                feature = rate_acc / float(self.micro_steps)
                _st = list(state)
                _st[9] = feature[:, :c.n_e]
                state = tuple(_st)
            else:
                feature = self.features(state)
            if feature_trace is not None:
                feature_trace.append(feature)
            if feature_baseline is not None:
                _b = feature_baseline[t] if (torch.is_tensor(feature_baseline)
                                             and feature_baseline.dim() == 3) else feature_baseline
                feature = feature - _b
            if getattr(c, 'rate_recurrent', False):
                self._rec_r = feature.detach()
            if run_readout:                        # settle 等只求状态的调用跳过 readout（S4d）
                if c.readout == 'timecode':
                    outputs.append(self._timecode_readout(feature))
                else:
                    if self._readout_history is None:
                        self._readout_history = []
                    self._readout_history.append(feature)
                    if len(self._readout_history) > self.cfg.readout_window:
                        del self._readout_history[:-self.cfg.readout_window]
                    readout_feature = torch.stack(self._readout_history, dim=0).mean(0)
                    if c.readout == 'ring_softmax':
                        out = self.readout_forward(readout_feature)              # (B, 33)
                        T = torch.clamp(torch.exp(self.log_T), min=1e-3)
                        ring = 0.05 + 0.8 * torch.softmax(out[:, 1:] / T, dim=-1)
                        self.last_ring_T = float(T.detach())
                        outputs.append(torch.cat([torch.sigmoid(out[:, :1]), ring], dim=-1))
                    else:
                        outputs.append(torch.sigmoid(self.readout_forward(readout_feature)))
            if rate_trace is not None:
                # Optional per-task-step E rate state (r = 1 <=> 25 Hz) for the
                # firing-rate regularizer. Keeps its graph; default off.
                rate_trace.append(self.features(state))
            if strategy == 'tbptt' and (t+1) % c.tbptt_tasks == 0:
                state = tuple(z.detach() for z in state)
                if self._readout_history is not None:
                    self._readout_history = [z.detach() for z in self._readout_history]
                if self._tc_buf is not None:
                    self._tc_buf = [z.detach() for z in self._tc_buf]
                if self._tc_prev_r is not None:
                    self._tc_prev_r = self._tc_prev_r.detach()
                if strategy == 'triton':
                    triton_tail = triton_tail.detach()
        if strategy == 'triton':
            self._triton_tail = triton_tail
        y = torch.stack(outputs) if outputs else None
        return (y, state) if return_state else y
