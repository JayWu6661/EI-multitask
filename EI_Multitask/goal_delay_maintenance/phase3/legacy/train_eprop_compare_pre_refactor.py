"""Explicit online conductance-LIF e-prop versus BPTT.

The e-prop arms use forward eligibility recurrences and current output errors.
BPTT alone uses Triton temporal backward. EPropEI and legacy_kernel_selfcheck
are independent autodiff/legacy test references, not the e-prop training path.
The third arm uses custom instantaneous inhibitory feedback, not a backward bridge.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('TASK_SET', 'short')
import numpy as np
import torch

ROOT = Path('E:/multitask')
sys.path.insert(0, str(ROOT / 'EI_Multitask'))
sys.path.insert(0, str(ROOT / 'pytorch'))
from independent_ei_network import IndependentEIConfig, IndependentEINetwork  # noqa: E402
from toolkit.training import (  # noqa: E402
    task_hp, generate_trials, tensors, masked_loss, performance, clip_gradients,
)

TAGS = ('ee', 'ie', 'ei', 'ii')
LABELS = dict(ee='E->E', ie='E->I', ei='I->E', ii='I->I')
METHODS = ('bptt', 'eprop', 'eprop_i_feedback')
EPROP = dict(bptt=0, eprop=1, eprop_i_feedback=2)
ALGORITHM = 'explicit_online_eligibility_v1'
MICRO_READOUT = False      # True: y=σ(W_out·r) 每个微步都算（BPTT 专用）
DEFAULT_RUN_DIR = ROOT / 'EI_Multitask/goal_delay_maintenance/phase3/runs/P3_scratch_couplingGauss_budget_delay_icap_100k'
DEFAULT_OUT = ROOT / 'EI_Multitask/goal_delay_maintenance/phase3/runs/P3_eprop_compare_seed7'


# ---------------------------------------------------------------- eager 参考实现
class EPropEI(IndependentEINetwork):
    """notebook 的 symmetric e-prop：反向截断全部跨神经元 spike 梯度。"""

    def drive_from_spikes(self, spikes, couplings):
        return super().drive_from_spikes(spikes.detach(), couplings)


class EPropIFeedbackEI(EPropEI):
    """notebook 的第三组：只恢复 I->E 的跨神经元 spike 梯度。"""

    def drive_from_spikes(self, spikes, couplings):
        gs = self.couplings() if couplings is None else couplings
        de, di = super().drive_from_spikes(spikes, gs)
        si = spikes[:, self.cfg.n_e:]
        bridge = (si - si.detach()) @ gs[2].detach().t()
        di = di + torch.cat((bridge, torch.zeros_like(si)), dim=-1)
        return de, di


# ---------------------------------------------------------------- 通用小工具
# ---------------------------------------------------------------- 编译的资格迹更新
_COMPILE_TRACE = True          # selfcheck 会临时关闭，用纯 Python 版本验证数学
_TRACE_FNS = {}
_TRACE_PLAIN = {}


def _trace_fn(net):
    """把 40 个微步 x 3 个突触源族的资格迹更新编译成一个融合图。

    生产配置下纯 Python 循环约 56 ms/task-step，编译后 ~0.4 ms（~140x）。
    形状固定 (T=40, B=8, N=256, K=86)，torch.compile(dynamic=False) 一次编译后复用。
    """
    c = net.cfg
    def _f(v):
        return float(v.reshape(-1)[0]) if torch.is_tensor(v) else float(v)
    key = (c.dt, c.n_e, c.n_i, c.n_input, _f(net.a_de), _f(net.a_di),
           _f(net.a_r), _f(net.a_rate), _f(net.rate_spike_scale))
    if key in _TRACE_FNS:
        return _TRACE_FNS[key]
    dt, v_rest, v_th = c.dt, c.v_rest, c.v_th
    width, gain = c.surrogate_width, c.surrogate_gain
    a_de, a_di, a_r = _f(net.a_de), _f(net.a_di), _f(net.a_r)
    a_rate = _f(net.a_rate)   # 读出率态的衰减（tau_rate），不是 tau_r
    rss, tau_de, tau_di = _f(net.rate_spike_scale), c.tau_de, c.tau_di

    def fn(v, ge, gi, ref, old_spikes, nxt_spike, src_dd, tau_m,
           exE, egE, evE, erE, exI, egI, evI, erI, exIn, egIn, evIn, erIn):
        esE = torch.zeros_like(evE[:, c.n_e:, :])
        esI = torch.zeros_like(evI[:, c.n_e:, :])
        esIn = torch.zeros_like(evIn[:, c.n_e:, :])
        # 每 task step（40 微步）内 psi*ev 的箱型累加：task-step 计数率 r 的精确资格迹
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
            exE.mul_(a_de).add_(old_spikes[s][:, :c.n_e][:, None, :])
            egE.mul_(a_r).add_(exE, alpha=(1 - a_r) / tau_de)
            evE.mul_(jacv).add_(dt * revE * egE)
            evE.mul_(actv)
            erE.mul_(a_rate).add_(psiv * evE, alpha=(1 - a_rate) * rss)
            bxE.add_(psiv * evE)
            evE.mul_(maskv)
            esE.add_(psiv[:, c.n_e:, :] * evE[:, c.n_e:, :])
            exI.mul_(a_di).add_(old_spikes[s][:, c.n_e:][:, None, :])
            egI.mul_(a_r).add_(exI, alpha=(1 - a_r) / tau_di)
            evI.mul_(jacv).add_(dt * revI * egI)
            evI.mul_(actv)
            erI.mul_(a_rate).add_(psiv * evI, alpha=(1 - a_rate) * rss)
            bxI.add_(psiv * evI)
            evI.mul_(maskv)
            esI.add_(psiv[:, c.n_e:, :] * evI[:, c.n_e:, :])
            esIn.add_(psiv[:, c.n_e:, :] * evIn[:, c.n_e:, :])
        return (exE, egE, evE, erE, exI, egI, evI, erI, exIn, egIn, evIn, erIn,
                esE, esI, esIn, bxE, bxI, bxIn)

    _TRACE_PLAIN[key] = fn
    fn_c = torch.compile(fn, dynamic=False)
    _TRACE_FNS[key] = fn_c
    return fn_c


@torch.no_grad()
def online_eprop(net, x, y, mask, generator=None, i_feedback=False,
                 rate_reg=0.0, rate_caps=None, phase_labels=None,
                 i_rate_reg=0.0, i_rate_cap_hz=30.0,
                 min_rate_reg=0.0, min_rate_hz=5.0, steady_pool=None,
                 mean_rate_reg=0.0, mean_rate_hz=25.0, homeo_gain=0.0,
                 homeo_hi_hz=10.0, homeo_cap=0.08, homeo_target_hz=3.0,
                 eprop_gamma=1.0, task_loss_weight=1.0,
                 firing_homeo_reg=0.0, firing_homeo_target_e_hz=15.0, firing_homeo_target_i_hz=20.0,
                 firing_homeo_lambda=0.98, firing_homeo_gain=0.0, firing_homeo_gain_i=None,
                 firing_homeo_only_e=False, fr_grad_weight=0.0):
    """Explicit forward eligibility propagation; writes parameter .grad, no backward.

    For each synapse j<-i keep derivatives (epsilon_x, epsilon_g, epsilon_v)
    of the postsynaptic local state, treating presynaptic spikes as observations.
    e_ji = psi_j * epsilon_candidate_ji. Filter e with the actual rate decoder
    and its finite pooling window, then sum L_j(t)*filtered_e_ji(t) over B,t.
    The surrogate, detached hard reset and refractory convention match step().
    Memory is O(B*N*(N+input)*readout_window), independent of trial duration
    (apart from caller-owned data and returned predictions). No temporal graph.

    Standard symmetric feedback is Wout for E and zero for I. The optional
    third arm uses a *custom*, instantaneous -G_IE.T @ Wout.T feedback for I;
    it is neither BPTT through I->E nor a second-order loss, nor paper e-prop 1.
    """
    c = net.cfg
    if (c.input_layer or c.readout != 'rate_state' or c.readout_nonneg
            or net._max_delay or getattr(net, 'tau_di_raw', None) is not None
            or getattr(net, 'steady_state_override', None) is not None):
        raise ValueError('Online demo supports the current fixed-tau, zero-delay, '
                         'current-encoder, signed rate-readout configuration only')
    allowed = {'raw_g_'+t for t in TAGS} | {
        'encoder.weight', 'encoder.bias', 'readout.weight', 'readout.bias'}
    if any(p.requires_grad and n not in allowed for n,p in net.named_parameters()):
        raise ValueError('Unsupported trainable parameter in explicit eligibility path')
    net.zero_grad(set_to_none=True)
    for p in net.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    b, n = x.shape[1], c.n_e+c.n_i
    if steady_pool is not None:
        idx = torch.randint(0, steady_pool[0].shape[0], (b,), device=x.device, generator=generator)
        state = tuple(z.detach().index_select(0, idx).to(x.device) for z in steady_pool)
    else:
        state = net.initial_state(b, generator)
    gs = net.couplings()
    # 每 trial 前背景稳态预热：用 triton forward 一次算完（比逐微步 Python 循环快得多）
    n_warm = int(round(c.initial_warmup_ms/c.task_dt))
    if n_warm > 0:
        x0 = x.new_zeros(n_warm, b, c.n_input)
        with torch.no_grad():
            _, state = net(x0, generator=generator, strategy="triton",
                           return_state=True, run_readout=False)
        state = tuple(z.detach() for z in state)
    # 资格迹是逐突触、逐样本的状态导数；不是每个神经元仅一条标量迹。
    # Three families: E-source synapses, I-source synapses, encoder+bias.
    # Target rows remain separate; E and I conductance effects never get merged.
    traces = [[x.new_zeros(b,n,k) for _ in range(4)]
              for k in (c.n_e, c.n_i, c.n_input+1)]
    sums = [x.new_zeros(n,k) for k in (c.n_e,c.n_i,c.n_input+1)]
    history, features, predictions = [], [], []
    fr_sums = None
    Ebar = None
    if fr_grad_weight > 0:
        fr_sums = [x.new_zeros(n,k) for k in (c.n_e,c.n_i,c.n_input+1)]
        Ebar = [None, None, None]
    min_rate_sum = x.new_zeros(c.n_e)
    min_rate_step_pen = 0.0
    fr_bar = None
    fr_bar_i = None
    r_i_bar = None
    r_i_state = None
    firing_homeo_pen = 0.0
    learning_i_fr = None
    n_ph = 0
    i_pen_on = bool(i_rate_reg and phase_labels is not None)
    if rate_reg and rate_caps is not None and phase_labels is not None:
        n_ph = len(rate_caps)
        phase_elig = [[x.new_zeros(n, k) for k in (c.n_e, c.n_i, c.n_input+1)]
                      for _ in range(n_ph)]
        phase_rate = [0.0]*n_ph
        phase_count = [0]*n_ph
    if i_pen_on:
        i_ph_count = 4
        i_phase_rate = [0.0]*i_ph_count
        i_phase_cnt = [0]*i_ph_count
        i_phase_esum = [[x.new_zeros(c.n_i, k) for k in (c.n_e, c.n_i, c.n_input+1)]
                        for _ in range(i_ph_count)]
    mask = mask.reshape_as(y)
    from ei_independent_triton import unroll_history
    for t in range(len(x)):
        z = net.encoder(x[t])
        relu = getattr(c, 'input_rect', 'softplus') == 'relu'
        scale = c.input_hz*c.dt/1000*net.external_g
        active = x[t].abs().sum(-1,keepdim=True)>0
        drive = (z.relu() if relu else torch.nn.functional.softplus(z))*scale*active + net.tonic
        ddrive = ((z>0).to(z.dtype) if relu else z.sigmoid())*scale*active
        source_input = torch.cat((x[t],x.new_ones(b,1)),dim=-1)
        # 用 Triton 前向内核一次推进 40 个微步并取逐微步状态历史，替代 Python 的
        # net.step 循环（数值一致到 ~1e-6，速度约快 90 倍）。资格迹的递推不变。
        parts = []
        for start in range(0, net.micro_steps, c.checkpoint_steps):
            count = min(c.checkpoint_steps, net.micro_steps-start)
            bg = net.background(count, b, generator)
            state, _, hist, _ = unroll_history(state, drive.unsqueeze(0)+bg, gs, c)
            parts.append(hist)
        H = torch.cat(parts, 0)                       # [micro, 10, b, N]
        final_row = torch.stack([state[i] for i in range(7)]
                                + [torch.zeros_like(state[0])]*3)   # [10, b, N]
        post = torch.cat((H[1:], final_row.unsqueeze(0)), 0)        # 下一步状态
        src_dd = ddrive[:, :, None] * source_input[:, None, :]
        if _COMPILE_TRACE:
            fn = _trace_fn(net)
            out = fn(H[:, 0], post[:, 3], post[:, 4], H[:, 6], H[:, 5], post[:, 5], src_dd,
                     torch.as_tensor(net.tau_mem, device=H.device).flatten().float(),
                     *traces[0], *traces[1], *traces[2])
            traces = [[t.clone() for t in out[0:4]], [t.clone() for t in out[4:8]],
                      [t.clone() for t in out[8:12]]]
            esums = [out[12], out[13], out[14]]
            box = [out[15], out[16], out[17]]      # task-step 箱型资格迹（计数率的 ∂r/∂W）
        else:
            esums = [x.new_zeros(b, c.n_i, c.n_e), x.new_zeros(b, c.n_i, c.n_i),
                     x.new_zeros(b, c.n_i, c.n_input+1)]
            box = [x.new_zeros(b, n, c.n_e), x.new_zeros(b, n, c.n_i),
                   x.new_zeros(b, n, c.n_input+1)]
            for s in range(net.micro_steps):
                v, old_spikes, ref = H[s, 0], H[s, 5], H[s, 6]
                ge, gi, nxt_spike = post[s, 3], post[s, 4], post[s, 5]
                candidate = v+c.dt*((c.v_rest-v)/net.tau_mem-v*ge+(c.v_rest-v)*gi)
                active_v = (ref==0).to(v.dtype)
                q = ((candidate-c.v_th)/c.surrogate_width).sigmoid()
                psi = c.surrogate_gain/c.surrogate_width*q*(1-q)*active_v
                jac_v = 1-c.dt*(1/net.tau_mem+ge+gi)
                sources = (old_spikes[:,:c.n_e],old_spikes[:,c.n_e:],source_input)
                for k,(trace,source) in enumerate(zip(traces,sources)):
                    ex,eg,ev,er = trace
                    inhibitory = k==1
                    a = net.a_di if inhibitory else net.a_de
                    tau = c.tau_di if inhibitory else c.tau_de
                    direct = source[:,None,:]
                    if k==2:
                        direct = direct*ddrive[:,:,None]
                    ex.mul_(a).add_(direct)
                    eg.mul_(net.a_r).add_(ex,alpha=(1-net.a_r)/tau)
                    reversal = c.v_rest-v if inhibitory else -v
                    ev.mul_(jac_v[:,:,None]).add_(c.dt*reversal[:,:,None]*eg)
                    ev.mul_(active_v[:,:,None])
                    er.mul_(net.a_rate).add_(psi[:,:,None]*ev,
                        alpha=(1-net.a_rate)*net.rate_spike_scale)
                    box[k].add_(psi[:,:,None]*ev)      # 箱型累加（每微步 psi*ev）
                    esums[k].add_(psi[:, c.n_e:, None]*ev[:, c.n_e:, :])
                    ev.mul_((nxt_spike == 0).to(ev.dtype)[:,:,None])
        # task-step 计数率 r = (40 微步脉冲数)/40 → r 单位（1=25Hz）：mean_s * 1000/dt / 25
        step_rate = H[:, 5].mean(0) * (1000.0 / c.dt) / 25.0        # [b, N]
        features.append(step_rate[:, :c.n_e].clone())
        if min_rate_reg > 0:
            min_rate_sum = min_rate_sum + state[9].mean(0)
        history.append([trace[3].clone() for trace in traces])
        p_lab = int(phase_labels[t].reshape(-1)[0]) if phase_labels is not None else 0
        if n_ph:
            p = p_lab
            phase_rate[p] += float(state[9].mean())
            phase_count[p] += 1
            for k in range(3):
                phase_elig[p][k].add_(traces[k][3].sum(0))
        if i_pen_on:
            i_phase_rate[p_lab] += float(H[:, 5][..., c.n_e:].mean()) * 1000.0 / c.dt
            i_phase_cnt[p_lab] += 1
            for k in range(3):
                i_phase_esum[p_lab][k].add_(esums[k].sum(0))
        if len(history)>c.readout_window:
            history.pop(0); features.pop(0)
        feature = torch.stack(features).mean(0)
        pred = net.readout(feature).sigmoid()
        predictions.append(pred)
        # masked_loss squares mask; divide by the FULL trial element count once.
        error = 2*(pred-y[t])*mask[t].square()/y.numel()
        delta = error*pred*(1-pred)*float(getattr(net,'_task_loss_weight',1.0))
        net.readout.weight.grad.add_(delta.t()@feature)
        net.readout.bias.grad.add_(delta.sum(0))
        # e-prop 学习信号只用当前误差，不读取未来误差、不反传神经元历史。
        learning_e = delta@net.readout.weight
        learning_e_task = learning_e
        if mean_rate_reg > 0 and len(x) > 0:
            # 与 600k 生产同式：pen = λ·(mean_E_rate/25Hz − 1)^2
            r_bar = float(min_rate_sum.mean() / (len(x)))     # 当前时刻的因果均值（r 单位）
            coef = 2.0 * mean_rate_reg * (r_bar - mean_rate_hz/25.0) / (len(x) * b * c.n_e)
            learning_e = learning_e - coef
        if firing_homeo_reg > 0:
            tgt_e = firing_homeo_target_e_hz/25.0
            tgt_i = firing_homeo_target_i_hz/25.0
            # task-step 计数率（与读出同一个 r）：r = 40 微步脉冲数/40
            r_e_now = step_rate[:, :c.n_e].mean(0)            # [n_e]，r 单位（1=25Hz）
            r_i_now = step_rate[:, c.n_e:].mean(0)            # [n_i]
            if fr_bar is None:
                fr_bar = torch.full_like(r_e_now, tgt_e)
                fr_bar_i = torch.full_like(r_i_now, tgt_i)
            else:
                fr_bar = firing_homeo_lambda*fr_bar + (1.0-firing_homeo_lambda)*r_e_now.detach()
                fr_bar_i = firing_homeo_lambda*fr_bar_i + (1.0-firing_homeo_lambda)*r_i_now.detach()
            dev_e = (fr_bar - tgt_e).clamp(-2.0, 2.0)
            dev_i = (fr_bar_i - tgt_i).clamp(-2.0, 2.0)
            if firing_homeo_only_e:
                firing_homeo_pen = firing_homeo_pen + float(dev_e.square().mean())
            else:
                firing_homeo_pen = firing_homeo_pen + float(dev_e.square().mean() + dev_i.square().mean())
            if fr_grad_weight > 0:
                dev_vec = x.new_zeros(b, c.n_e+c.n_i)
                dev_vec[:, :c.n_e] = dev_e.unsqueeze(0)
                if not firing_homeo_only_e:
                    dev_vec[:, c.n_e:] = dev_i.unsqueeze(0)
                lam = firing_homeo_lambda
                for k in range(3):
                    # 计数率 r 的资格迹 = 该 task step 内 psi*ev 的箱型平均（/40）
                    tk = (box[k] / float(net.micro_steps)).detach()
                    Ebar[k] = ((1.0-lam)*tk if Ebar[k] is None
                               else lam*Ebar[k] + (1.0-lam)*tk)
                    fr_sums[k].add_(torch.einsum('bj,bji->ji', dev_vec, Ebar[k]))
            if firing_homeo_gain > 0:
                learning_e = learning_e + firing_homeo_gain*dev_e.unsqueeze(0)
                if not firing_homeo_only_e:
                    g_i = firing_homeo_gain if firing_homeo_gain_i is None else firing_homeo_gain_i
                    learning_i_fr = g_i*dev_i.unsqueeze(0)
        if min_rate_reg > 0:
            # 任何任务、任何阶段都不沉默：逐 task 步罚 relu(rmin - r_j(t))^2
            r_now = state[9]
            deficit = torch.relu(min_rate_hz/25. - r_now)          # [b, n_e]
            if float(deficit.sum()) > 0:
                learning_e = learning_e - (2.0*min_rate_reg/(c.n_e*len(x)*b)) * deficit
            min_rate_step_pen = min_rate_step_pen + deficit.square().mean()
            if homeo_gain > 0:
                # 纯单向累积（慢泄漏、不因高率回撤），目标由 homeo_target_hz 控制：
                # 仅把接近静默的神经元抬到该下限，避免把整群推爆。
                with torch.no_grad():
                    dm = torch.relu(homeo_target_hz/25. - r_now).mean(0)
                    net.tonic[:c.n_e] = torch.clamp(
                        net.tonic[:c.n_e]*(1.0 - 1e-5) + homeo_gain*dm,
                        min=0.0, max=homeo_cap)
        learning_i_task = (-(learning_e_task@gs[2]) if i_feedback
                      else x.new_zeros(b,c.n_i))
        learning_i = learning_i_task + (learning_i_fr if learning_i_fr is not None else 0.0)
        learning = torch.cat((learning_e,learning_i),dim=-1)
        learning_task = torch.cat((learning_e_task,learning_i_task),dim=-1)
        gamma_m = float(getattr(net,'_eprop_gamma',1.0))
        for k in range(3):
            eligibility = torch.stack([h[k] for h in history]).mean(0)
            learning_k = learning if k in (0, 1) else learning_task
            # 同一样本内 L*e 再对 batch 求和，不能先分别平均 L 和 e。
            prod = torch.einsum('bj,bji->ji',learning_k,eligibility)
            sums[k].mul_(gamma_m).add_(prod)
    # 任务发放率预算（与生产 trainer 的分阶段 caps 同式）：penalty 直接作用于
    # 各 task 步的率态 state[9]；其梯度用逐阶段累加过的资格迹解析给出。
    if fr_grad_weight > 0:
        T_eff = max(len(x), 1)
        for k in range(3):
            sums[k].add_(fr_grad_weight / T_eff * fr_sums[k])
    rate_pen = 0.0
    net._last_rate_budget = 0.0
    if n_ph:
        num_ph = sum(1 for p in range(n_ph) if phase_count[p] > 0)
        over = [0.0]*n_ph
        for p in range(n_ph):
            if phase_count[p] == 0:
                continue
            m = phase_rate[p] / phase_count[p]
            over[p] = max(0.0, m - float(rate_caps[p]) / 25.0)
            rate_pen = rate_pen + over[p] ** 2
        rate_pen = rate_pen / max(num_ph, 1)
        net._last_rate_budget = float(rate_pen)
        if rate_reg and rate_pen > 0:
            for p in range(n_ph):
                if over[p] <= 0:
                    continue
                coef = rate_reg / max(num_ph, 1) * 2.0 * over[p] / (phase_count[p]*b*c.n_e)
                S = phase_elig[p]
                sw = gs[2].sum(0)                               # [n_i]
                for k in range(3):
                    sums[k][:c.n_e, :].add_(coef * S[k][:c.n_e, :])
                    if i_feedback:
                        sums[k][c.n_e:, :].add_(-coef * (sw[:, None] * S[k][c.n_e:, :]))
    i_rate_pen = 0.0
    net._last_i_rate_budget = 0.0
    if i_pen_on:
        num = sum(1 for p in range(4) if i_phase_cnt[p] > 0)
        overs = [0.0]*4
        for p in range(4):
            if i_phase_cnt[p] == 0:
                continue
            m_hz = i_phase_rate[p] / i_phase_cnt[p]
            overs[p] = max(0.0, m_hz / 25.0 - float(i_rate_cap_hz) / 25.0)
            i_rate_pen += overs[p] ** 2
        i_rate_pen = i_rate_pen / max(num, 1)
        net._last_i_rate_budget = float(i_rate_pen)
        net._i_phase_rates_hz = [i_phase_rate[p]/i_phase_cnt[p] if i_phase_cnt[p] else float('nan')
                                 for p in range(4)]
        if i_rate_reg and i_rate_pen > 0:
            micro = net.micro_steps
            for p in range(4):
                if overs[p] <= 0:
                    continue
                coef = (i_rate_reg / max(num, 1) * 2.0 * overs[p] / 25.0
                        * 1000.0 / (c.dt * micro * b * c.n_i * i_phase_cnt[p]))
                S = i_phase_esum[p]
                for k in range(3):
                    sums[k][c.n_e:, :].add_(coef * S[k])
    # Traces above are w.r.t. physical g: apply softplus and physical-unit scale.
    i_scale = float(getattr(net, '_i_grad_scale', 1.0))
    for tag,grad in zip(TAGS,(sums[0][:c.n_e],sums[0][c.n_e:],
                              sums[1][:c.n_e],sums[1][c.n_e:])):
        raw = getattr(net,'raw_g_'+tag)
        factor = getattr(c,'g_ref_'+tag) if c.g_normalized else 1.
        scale = i_scale if tag in ('ie', 'ii') else 1.0
        raw.grad.copy_(scale*grad*raw.sigmoid()*factor)
        if getattr(net,'_no_autapse',False) and tag in ('ee','ii'):
            raw.grad.fill_diagonal_(0)
    net.encoder.weight.grad.copy_(sums[2][:,:-1])
    net.encoder.bias.grad.copy_(sums[2][:,-1])
    prediction = torch.stack(predictions)
    mean_rate_pen = 0.0
    if mean_rate_reg > 0:
        r_bar_hz = float(min_rate_sum.mean() / len(x)) * 25.0
        mean_rate_pen = mean_rate_reg * (r_bar_hz/25.0 - 1.0) ** 2
    min_rate_pen = 0.0
    if min_rate_reg > 0:
        min_rate_pen = float(min_rate_step_pen / max(len(x), 1))
    firing_homeo_loss = (0.5*firing_homeo_reg*firing_homeo_pen/max(len(x),1)) if firing_homeo_reg > 0 else 0.0
    loss = (masked_loss(prediction,y,mask) + firing_homeo_loss + mean_rate_pen + min_rate_reg * min_rate_pen
            + (rate_reg * rate_pen if n_ph else 0.0)
            + (i_rate_reg * i_rate_pen if i_pen_on else 0.0))
    return prediction, loss


def _micro_forward(net, x, y, mask, generator, grad=False):
    """每个微步算 y=σ(W_out·r) 的 BPTT 前向（grad=True 时保留 autograd 图）。"""
    from ei_independent_triton import unroll_history, unroll_history_grad
    c = net.cfg
    b = x.shape[1]
    state = net.initial_state(b, generator)
    gs = net.couplings()
    relu = getattr(c, 'input_rect', 'softplus') == 'relu'
    scale = c.input_hz*c.dt/1000*net.external_g
    for start in range(0, round(c.initial_warmup_ms/c.dt), c.checkpoint_steps):
        count = min(c.checkpoint_steps, round(c.initial_warmup_ms/c.dt)-start)
        bg = net.background(count, b, generator)
        for external in bg:
            state = net.step(state, external, gs)
    unroll = unroll_history_grad if grad else unroll_history
    parts = []
    tail = None
    for t in range(len(x)):
        z = net.encoder(x[t])
        active = x[t].abs().sum(-1, keepdim=True) > 0
        drive = (z.relu() if relu else torch.nn.functional.softplus(z))*scale*active
        for start in range(0, net.micro_steps, c.checkpoint_steps):
            count = min(c.checkpoint_steps, net.micro_steps-start)
            bg = net.background(count, b, generator)
            state, _, hist, tail = unroll(state, drive.unsqueeze(0)+bg, gs, c, tail)
            parts.append(hist)
    H = torch.cat(parts, 0)                     # [K, 10, b, N]
    rate = H[:, 9, :, :c.n_e]                   # 逐微步 rate 状态
    pred = torch.sigmoid(net.readout(rate.reshape(-1, c.n_e))).reshape(len(x)*net.micro_steps, b, -1)
    micro = net.micro_steps
    y_rep = y.repeat_interleave(micro, dim=0)
    m_rep = mask.reshape_as(y).repeat_interleave(micro, dim=0)
    return pred, masked_loss(pred, y_rep, m_rep)


def training_gradients(net, method, x, y, mask, generator, strategy='triton', trial=None,
                       rate_reg=0.0, rate_caps=None, i_rate_reg=0.0, i_rate_cap_hz=30.0,
                       steady_pool=None):
    if method != 'bptt':
        phases = None
        if rate_reg and rate_caps is not None and trial is not None:
            from train_independent_ei import task_phase_labels
            phases = task_phase_labels(trial, x.device)
        return online_eprop(net, x, y, mask, generator,
                            i_feedback=method=='eprop_i_feedback',
                            rate_reg=rate_reg, rate_caps=rate_caps, phase_labels=phases,
                            i_rate_reg=i_rate_reg, i_rate_cap_hz=i_rate_cap_hz,
                            min_rate_reg=float(getattr(net, '_min_rate_reg', 0.0)),
                            min_rate_hz=float(getattr(net, '_min_rate_hz', 5.0)),
                            steady_pool=steady_pool,
                            mean_rate_reg=float(getattr(net, '_mean_rate_reg', 0.0)),
                            mean_rate_hz=float(getattr(net, '_mean_rate_hz', 25.0)),
                            homeo_gain=float(getattr(net, '_homeo_gain', 0.0)),
                            homeo_hi_hz=float(getattr(net, '_homeo_hi_hz', 10.0)),
                            homeo_cap=float(getattr(net, '_homeo_cap', 0.08)),
                            homeo_target_hz=float(getattr(net, '_homeo_target_hz', 3.0)),
                            eprop_gamma=float(getattr(net, '_eprop_gamma', 1.0)),
                            task_loss_weight=float(getattr(net, '_task_loss_weight', 1.0)),
                            firing_homeo_reg=float(getattr(net, '_firing_homeo_reg', 0.0)),
                            firing_homeo_target_e_hz=float(getattr(net, '_firing_homeo_target_e_hz', 15.0)),
                            firing_homeo_target_i_hz=float(getattr(net, '_firing_homeo_target_i_hz', 20.0)),
                            firing_homeo_gain_i=float(getattr(net, '_firing_homeo_gain_i', 0.0)),
                            firing_homeo_only_e=bool(getattr(net, '_firing_homeo_only_e', False)),
                            fr_grad_weight=float(getattr(net, '_fr_grad_weight', 0.0)),
                            firing_homeo_lambda=float(getattr(net, '_firing_homeo_lambda', 0.98)),
                            firing_homeo_gain=float(getattr(net, '_firing_homeo_gain', 0.0)))
    if MICRO_READOUT:
        pred, loss = _micro_forward(net, x, y, mask, generator, grad=True)
        loss.backward()
        return pred, loss
    pred = net(x,generator=generator,strategy=strategy)
    loss = masked_loss(pred,y,mask)
    loss.backward()
    return pred,loss


def cosine(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    if a.norm() == 0 or b.norm() == 0:
        return float('nan')
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def rel_err(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def raw_grads(net):
    return {t: (getattr(net, 'raw_g_' + t).grad.detach().clone()
                if getattr(net, 'raw_g_' + t).grad is not None
                else torch.zeros_like(getattr(net, 'raw_g_' + t))) for t in TAGS}


def load_config(run_dir):
    cfg_json = json.loads((Path(run_dir) / 'config.json').read_text(encoding='utf-8'))
    return IndependentEIConfig(**cfg_json)


def build_models(cfg, seed, device, sigma=0.2):
    """三组共享同一初始权重：Gaussian 耦合初始化 (σ=0.2)，encoder/readout 默认 xavier。"""
    torch.manual_seed(seed)
    base = IndependentEINetwork(cfg).to(device)
    with torch.no_grad():
        for tag in TAGS:
            getattr(base, 'raw_g_' + tag).add_(sigma * torch.randn_like(getattr(base, 'raw_g_' + tag)))
    models = {}
    for method in METHODS:
        net = IndependentEINetwork(cfg).to(device)
        net.load_state_dict(base.state_dict())
        net.triton_eprop = EPROP[method]
        models[method] = net
    return models


def make_optimizer(net, lr, g_lr):
    return torch.optim.Adam([
        {'params': [p for n, p in net.named_parameters() if n.startswith('raw_g_')], 'lr': g_lr},
        {'params': [p for n, p in net.named_parameters() if not n.startswith('raw_g_')], 'lr': lr},
    ])


# ---------------------------------------------------------------- 验证 / 审计
def evaluate(models, delays, seed, trials, device, rules=None, warmup_ms=0.0,
             task_default_delays=False, no_input_noise=False):
    """Held-out 评估。

    task_default_delays=True 时，delay 由任务自带抽样决定（每个 batch 抽一次），
    因此对每个任务用 n_rep=4 个不同随机种子各生成一个 batch 再取平均，
    避免单一 delay 抽样主导评估（600k 原协议即 8 batch 平均）。
    """
    rows = []
    n_rep = 4 if task_default_delays else 1
    for rule in (rules or ['delaydm1']):
      conds = [None] if task_default_delays else list(delays)
      for delay in conds:
        for method, net in models.items():
            net.eval()
            perfs = []
            with torch.no_grad():
                for _rep in range(n_rep):
                    _seed = seed + 1000 * _rep
                    _hp = task_hp(_seed)
                    _hp['rng'] = np.random.RandomState(_seed)
                    if delay is not None:
                        _hp['memory_delay_ms'] = [float(delay), float(delay)]
                    _trial = generate_trials(rule, _hp, 'random', batch_size=trials, noise_on=not no_input_noise)
                    _x, _y, _m = tensors(_trial, device)
                    _gen = torch.Generator(device=device).manual_seed(_seed + 7)
                    st = None
                    if warmup_ms > 0:
                        T0 = max(1, int(round(warmup_ms / net.cfg.task_dt)))
                        x0 = torch.zeros(T0, _x.shape[1], net.cfg.n_input, device=_x.device)
                        _, st = net(x0, generator=_gen, strategy='triton',
                                    return_state=True, run_readout=False)
                        st = tuple(z.detach() for z in st)
                    _pred = net(_x, state=st, generator=_gen, strategy='triton') if st is not None \
                        else net(_x, generator=_gen, strategy='triton')
                    perfs.append(float(performance(_pred, _trial.y_loc)))
            net.train()
            rows.append(dict(method=method, rule=rule,
                             delay_ms=(float(delay) if delay is not None else -1.0),
                             trials=int(trials * n_rep),
                             perf=float(np.mean(perfs)), loss=float('nan')))
    return rows


def audit(arm, net, cfg, x, y, mask, seed, device, step):
    """在该 arm 的同一份权重/同一 trial/noise 下重算三种反向规则，记录范数与一致性。"""
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    ref = {}
    for method in METHODS:
        probe = IndependentEINetwork(cfg).to(device)
        probe.load_state_dict(state)
        probe.triton_eprop = EPROP[method]
        probe.zero_grad(set_to_none=True)
        gen = torch.Generator(device=device).manual_seed(seed)
        training_gradients(probe,method,x,y,mask,gen)
        ref[method] = raw_grads(probe)
    rows = []
    for method in ('eprop', 'eprop_i_feedback'):
        for tag in TAGS:
            a, b = ref[method][tag], ref['bptt'][tag]
            rows.append(dict(step=step, weights_from=arm, method=method, block=LABELS[tag],
                             method_norm=float(a.norm()), bptt_norm=float(b.norm()),
                             cosine=cosine(a, b), relative_error=rel_err(a, b),
                             ratio=float(a.norm() / b.norm().clamp_min(1e-30))))
    return rows


# ---------------------------------------------------------------- 自检（内核 vs eager）
def legacy_kernel_selfcheck(device):
    eager_classes = dict(bptt=IndependentEINetwork, eprop=EPropEI,
                         eprop_i_feedback=EPropIFeedbackEI)
    results = []

    def one(cfg, x, y, mask, tag):
        torch.manual_seed(3)
        base = IndependentEINetwork(cfg).to(device)
        for method in METHODS:
            ref = eager_classes[method](cfg).to(device)
            ref.load_state_dict(base.state_dict())
            ref.zero_grad(set_to_none=True)
            pred = ref(x, generator=torch.Generator(device=device).manual_seed(7), strategy='eager')
            masked_loss(pred, y, mask).backward()
            r = raw_grads(ref)
            got = IndependentEINetwork(cfg).to(device)
            got.load_state_dict(base.state_dict())
            got.triton_eprop = EPROP[method]
            got.zero_grad(set_to_none=True)
            pred2 = got(x, generator=torch.Generator(device=device).manual_seed(7), strategy='triton')
            masked_loss(pred2, y, mask).backward()
            t = raw_grads(got)
            results.append(dict(tag=tag, method=method,
                                max_rel=max(rel_err(t[k], r[k]) for k in TAGS)))

    small = IndependentEIConfig(n_e=6, n_i=3, n_input=3, n_output=2, dt=1.0,
                                tau_de=100., tau_di=120., tau_r=5., readout_window=2, g_normalized=True)
    torch.manual_seed(12)
    xs = torch.rand(2, 2, 3, device=device)
    with torch.no_grad():
        ps = IndependentEINetwork(small).to(device)(
            xs, generator=torch.Generator(device=device).manual_seed(9), strategy='eager')
    ys = torch.rand_like(ps.detach())
    one(small, xs, ys, torch.ones_like(ys), 'small')

    big = load_config(DEFAULT_RUN_DIR)
    hp = task_hp(7)
    hp['rng'] = np.random.RandomState(2024)
    hp['memory_delay_ms'] = [200., 600., 1000., 1400.]
    trial = generate_trials('delaydm1', hp, 'random', batch_size=4)
    xr, yr, mr = tensors(trial, device)
    one(big, xr, yr, mr, 'full-size')

    worst = max(r['max_rel'] for r in results)
    for r in results:
        print('[selfcheck] %-10s %-16s max_rel %.2e' % (r['tag'], r['method'], r['max_rel']))
    print('[selfcheck] worst %.2e -> %s' % (worst, 'PASS' if worst < 1e-4 else 'FAIL'))
    return worst < 1e-4


# ---------------------------------------------------------------- main
def selfcheck(device):
    """Explicit forward traces vs independent stop-spike autodiff, all parameters.

    Also test I feedback against a synthetic local-rate objective with fixed
    learning signals. This objective is a test oracle only, not training code.
    """
    global _COMPILE_TRACE
    _COMPILE_TRACE = False
    from unittest.mock import patch
    worst = 0.
    for normalized,window,rect in ((True,3,'softplus'),(False,1,'relu')):
        c = IndependentEIConfig(n_e=4,n_i=3,n_input=3,n_output=2,
            pool_size=16,channels=4,dt=1.,task_dt=10.,readout_window=window,
            g_normalized=normalized,input_rect=rect,initial_warmup_ms=7.,
            checkpoint_steps=4,input_hz=4000.)
        torch.manual_seed(31)
        ref = EPropEI(c).to(device)
        net = IndependentEINetwork(c).to(device)
        net.load_state_dict(ref.state_dict())
        x = torch.rand(12,2,3,device=device)
        x[3] = 0
        y = torch.rand(12,2,2,device=device)
        mask = torch.rand_like(y)
        gen = lambda: torch.Generator(device=device).manual_seed(19)
        pred = ref(x,generator=gen(),strategy='eager')
        masked_loss(pred,y,mask).backward()
        # Assert that the actual training path cannot call autograd backward/grad.
        with patch('torch.autograd.backward',side_effect=AssertionError('backward called')), \
             patch('torch.autograd.grad',side_effect=AssertionError('autograd.grad called')):
            got,_ = online_eprop(net,x,y,mask,gen())
        torch.testing.assert_close(got,pred.detach(),rtol=1e-5,atol=1e-6)
        for (name,p),(name2,q) in zip(ref.named_parameters(),net.named_parameters()):
            expected = p.grad if p.grad is not None else torch.zeros_like(p)
            torch.testing.assert_close(q.grad,expected,rtol=2e-4,atol=1e-9)
            worst = max(worst,rel_err(q.grad,expected))
        assert not got.requires_grad
        # Independent oracle: retain local I rate in eager forward and attach
        # detached L_I at each task boundary. This tests the third arm's sign,
        # time filtering, pooling, and encoder/I-synapse credit together.
        class AllRateReference(EPropEI):
            def rate_state(self,state,spikes):
                self.i_rate = (self.a_rate*self.i_rate +
                    (1-self.a_rate)*self.rate_spike_scale*spikes[:,self.cfg.n_e:])
                return super().rate_state(state,spikes)

            def features(self,state):
                self.i_boundaries.append(self.i_rate)
                return super().features(state)
        oracle = AllRateReference(c).to(device)
        oracle.load_state_dict(net.state_dict())
        # Warm-up must be detached for the oracle, as in forward().
        original_step = oracle.step
        def step(*args,**kwargs):
            result = original_step(*args,**kwargs)
            if not torch.is_grad_enabled():
                oracle.i_rate = oracle.i_rate.detach()
            return result
        oracle.step = step
        oracle.i_rate = x.new_zeros(2,c.n_i)
        oracle.i_boundaries = []
        # block() also calls features on microsteps. Collect only task boundaries
        # by replacing block with its equivalent state-only loop.
        def block(state,drive,bg,gs):
            for noise in bg:
                state = oracle.step(state,drive+noise,gs)
            return state,None
        oracle.block = block
        pred = oracle(x,generator=gen(),strategy='eager')
        delta = (2*(pred.detach()-y)*mask.square()/y.numel())*pred.detach()*(1-pred.detach())
        li = -(delta@oracle.readout.weight.detach())@oracle.couplings()[2].detach()
        objective = masked_loss(pred,y,mask)
        for t in range(len(x)):
            r = torch.stack(oracle.i_boundaries[max(0,t-window+1):t+1]).mean(0)
            objective = objective+(li[t]*r).sum()
        objective.backward()
        online_eprop(net,x,y,mask,gen(),i_feedback=True)
        for (name,p),(_,q) in zip(oracle.named_parameters(),net.named_parameters()):
            torch.testing.assert_close(q.grad,p.grad,rtol=2e-4,atol=1e-9)
        assert net.raw_g_ie.grad.norm()>0 and net.raw_g_ii.grad.norm()>0
        print('[online selfcheck] normalized=%s window=%d rect=%s PASS' % (normalized,window,rect))
    print('[online selfcheck] max symmetric relative error %.3g' % worst)
    return True



def calibrate_tonic(net, cfg, device, target_hz=12.0, floor_hz=5.0, mean_lo=8.0, mean_hi=22.0,
                    rounds=14, probe_ms=500.0, gain=0.6):
    """逐神经元无沉默标定（每次重建 settle 池前调用）。

    对每个 E 神经元做比例控制：率低则加 tonic、率高则减 tonic，目标是全部 E 神经元
    落在 [floor_hz, ~2×target_hz]，从而池状态里没有沉默神经元。
    """
    ne = cfg.n_e
    T = max(4, int(round(probe_ms / cfg.task_dt)))
    x = torch.zeros(T, 16, cfg.n_input, device=device)
    gen = torch.Generator(device=device).manual_seed(cfg.seed + 7)
    rate = None
    for r in range(rounds):
        with torch.no_grad():
            st, _ = net.settle(16, gen, warmup_ms=1500.0)
            rt = []
            net(x, state=tuple(z.detach() for z in st), generator=gen,
                strategy="triton", rate_trace=rt, run_readout=False)
        rate = torch.stack(rt, 0).mean((0, 1)) * 25.0
        mean = float(rate.mean()); sil = int((rate < floor_hz).sum())
        print('[tonic_calib] round %d | E mean %.1f Hz | min %.1f | max %.1f | <%gHz: %d' % (
            r, mean, float(rate.min()), float(rate.max()), floor_hz, sil), flush=True)
        if floor_hz <= float(rate.min()) and mean_lo <= mean <= mean_hi:
            break
        with torch.no_grad():
            net.tonic[:ne] = torch.clamp(net.tonic[:ne] + gain * (target_hz/25.0 - rate/25.0), min=0.0)
    return rate


def main():
    ap = argparse.ArgumentParser(description='Explicit online eprop vs BPTT single-task comparison')
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--rule', default='delaydm1')
    ap.add_argument('--rules', nargs='+', default=None,
                    help='多任务：按 step 轮换任务列表（覆盖 --rule）')
    ap.add_argument('--delays', type=float, nargs=4, default=[200., 600., 1000., 1400.])
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--g_lr', type=float, default=2e-4)
    ap.add_argument('--run_dir', default=str(DEFAULT_RUN_DIR))
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--ckpt_every', type=int, default=1000)
    ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument('--eval_trials', type=int, default=32)
    ap.add_argument('--audit_every', type=int, default=500)
    ap.add_argument('--no_audit', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--arms', nargs='+', choices=list(METHODS), default=None,
                    help='只训练指定组（默认三组串行；并行启动时每进程一组）')
    ap.add_argument('--task_rate_budget_reg', type=float, default=0.0,
                    help='任务期分阶段发放率预算正则（仅 eprop 组实现；与生产同式）')
    ap.add_argument('--task_rate_caps', type=float, nargs=4, default=[10., 10., 10., 10.],
                    help='fix/stim/delay/go 四阶段的 E 率上限 (Hz)')
    ap.add_argument('--task_i_rate_reg', type=float, default=0.0,
                    help='任务期 I 发放率上限正则权重（与 E 的 rate budget 同式，I 率用真实 spike 计数）')
    ap.add_argument('--task_i_rate_cap_hz', type=float, default=30.0,
                    help='I 率上限 (Hz)')
    ap.add_argument('--micro_readout', action='store_true',
                    help='每个微步算 y=σ(W_out·r) 的 BPTT（无 boxcar，B 条件）')
    ap.add_argument('--poisson_hz', type=float, default=None,
                    help='覆盖网络 Poisson 背景率 (Hz)；设为 0 即训练时去掉背景噪声')
    ap.add_argument('--grad_ema_beta', type=float, default=0.0,
                    help='对每个参数的梯度做 EMA 平滑（beta=0.9 时用 90%% 历史）后再裁剪/更新')
    ap.add_argument('--warmup_ms', type=float, default=0.0,
                    help='每个 trial 前背景稳态预热时长（0=不预热）；训练与 eval 同步生效')
    ap.add_argument('--task_loss_weight', type=float, default=1.0,
                    help='任务读出损失权重；0 = 只用正则项（homeostasis 预训练）')
    ap.add_argument('--no_input_noise', action='store_true',
                    help='训练/评估时不加任务输入噪声（noise_on=False）')
    ap.add_argument('--noise_probe_every', type=int, default=0,
                    help='每隔 N 个训练 step 插入一个零输入噪声探针 step（用自发率做他稳态正则）')
    ap.add_argument('--pretrain_noise', action='store_true',
                    help='把任务输入置零，仅用背景噪声做正则预训练')
    ap.add_argument('--eprop_gamma', type=float, default=1.0,
                    help='资格迹动量累积器 T_t = gamma*T_{t-1} + L_t e_t；1.0=无动量（原行为）')
    ap.add_argument('--firing_homeo_reg', type=float, default=0.0,
                    help='逐神经元 firing-rate homeostasis：L=(C/2)mean_i(zbar_i-target)^2')
    ap.add_argument('--firing_homeo_target_e_hz', type=float, default=15.0)
    ap.add_argument('--firing_homeo_target_i_hz', type=float, default=20.0)
    ap.add_argument('--firing_homeo_lambda', type=float, default=0.98, help='EMA 系数（每 task step）')
    ap.add_argument('--firing_homeo_gain', type=float, default=0.0, help='E 块学习信号强度')
    ap.add_argument('--firing_homeo_gain_i', type=float, default=None, help='I 块学习信号强度（默认同 E 块）')
    ap.add_argument('--firing_homeo_only_e', action='store_true', help='homeostasis 只作用于 E 群')
    ap.add_argument('--fr_grad_weight', type=float, default=0.0,
                    help='homeostasis 精确梯度权重（EMA-filtered eligibility，>0 启用）')
    ap.add_argument('--homeo_tonic_gain', type=float, default=0.0,
                    help='逐神经元无沉默的 homeostatic tonic 增益（0=关闭）')
    ap.add_argument('--homeo_tonic_hi_hz', type=float, default=10.0)
    ap.add_argument('--homeo_target_hz', type=float, default=3.0)
    ap.add_argument('--reset_tonic', action='store_true')
    ap.add_argument('--homeo_tonic_cap', type=float, default=0.08)
    ap.add_argument('--tonic_target_hz', type=float, default=5.0, help='无沉默标定：每 E 神经元背景率下限')
    ap.add_argument('--tonic_e', type=float, default=0.0, help='E 群恒常 tonic 偏置（每微步电导增量）')
    ap.add_argument('--steady_pool', type=int, default=0, help='settle 状态池大小（0=不用 warm start）')
    ap.add_argument('--steady_warmup_ms', type=float, default=-1.0)
    ap.add_argument('--steady_refresh', type=int, default=20000, help='每多少步重建状态池（0=不重建）')
    ap.add_argument('--mean_rate_reg', type=float, default=0.0, help='600k 同款均值率正则（目标 25Hz）')
    ap.add_argument('--mean_rate_hz', type=float, default=25.0)
    ap.add_argument('--i_grad_scale', type=float, default=1.0,
                    help='I 相关块(ie/ii)梯度重标定系数（对齐 BPTT 尺度，如 1/36≈0.028）')
    ap.add_argument('--task_default_delays', action='store_true',
                    help='训练时使用任务自带的 delay 抽样（rng.choice([200,400,800,1600])*TIME_SCALE），不注入 memory_delay_ms 网格')
    ap.add_argument('--task_bias', default='', help='按任务加权采样，如 dmsnogo=5.0,dm2=2.0')
    ap.add_argument('--cluster_json', default='', help='cluster json：记录结构模块度 Q')
    ap.add_argument('--min_rate_reg', type=float, default=0.0,
                    help='不允许静默的逐神经元最小率正则权重（仅 eprop 路径）')
    ap.add_argument('--min_rate_hz', type=float, default=5.0)
    ap.add_argument('--selfcheck', action='store_true', help='Validate explicit eligibility gradients without training')
    ap.add_argument('--external_scale', type=float, default=1.0)
    ap.add_argument('--encoder_scale', type=float, default=1.0)
    ap.add_argument('--init_sigma', type=float, default=0.2)
    args = ap.parse_args()
    global MICRO_READOUT
    MICRO_READOUT = bool(args.micro_readout)

    arms = tuple(args.arms) if args.arms else METHODS
    if args.selfcheck:
        sys.exit(0 if selfcheck(args.device) else 1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.run_dir)
    if args.poisson_hz is not None:
        print('override poisson_hz: %g -> %g' % (cfg.poisson_hz, args.poisson_hz), flush=True)
        cfg.poisson_hz = float(args.poisson_hz)
    if args.encoder_scale != 1.0:
        cfg.input_hz = cfg.input_hz * args.encoder_scale
    q_labels = None; q_same = None; q_lab_e = None; q_nclu = None
    if args.cluster_json:
        _cj = json.loads(Path(args.cluster_json).read_text(encoding='utf-8'))
        _n = int(_cj['n_units'])
        _lab = -np.arange(1, _n+1, dtype=np.int64)
        _lab[np.asarray(_cj['unit_ids'], int)] = np.asarray(_cj['labels'], int)
        if _n == cfg.n_e:
            q_lab_e = torch.as_tensor(_lab, device=args.device, dtype=torch.long)
            q_nclu = int(_lab.max()) + 1
            q_labels = q_lab_e
            q_same = (q_labels[:,None]==q_labels[None,:]).float()
            print('[struct_mod] Q 记录已启用：%d clusters' % len(set(_lab.tolist())), flush=True)
    assert not cfg.input_layer and cfg.readout == 'rate_state'
    device = args.device

    models = build_models(cfg, args.seed, device, sigma=args.init_sigma)
    if args.external_scale != 1.0:
        for net in models.values():
            with torch.no_grad():
                net.external_g.mul_(args.external_scale)
    models = {m: models[m] for m in arms}
    for net in models.values():
        net._min_rate_reg = float(args.min_rate_reg)
        net._min_rate_hz = float(args.min_rate_hz)
        net._i_grad_scale = float(args.i_grad_scale)
        net._mean_rate_reg = float(args.mean_rate_reg)
        net._mean_rate_hz = float(args.mean_rate_hz)
        net._homeo_gain = float(args.homeo_tonic_gain)
        net._homeo_hi_hz = float(args.homeo_tonic_hi_hz)
        net._homeo_cap = float(args.homeo_tonic_cap)
        net._homeo_target_hz = float(args.homeo_target_hz)
        net._eprop_gamma = float(args.eprop_gamma)
        net._task_loss_weight = float(args.task_loss_weight)
        net._firing_homeo_reg = float(args.firing_homeo_reg)
        net._firing_homeo_target_e_hz = float(args.firing_homeo_target_e_hz)
        net._firing_homeo_target_i_hz = float(args.firing_homeo_target_i_hz)
        net._firing_homeo_gain_i = float(args.firing_homeo_gain_i if args.firing_homeo_gain_i is not None else args.firing_homeo_gain)
        net._firing_homeo_only_e = bool(args.firing_homeo_only_e)
        net._fr_grad_weight = float(args.fr_grad_weight)
        net._firing_homeo_lambda = float(args.firing_homeo_lambda)
        net._firing_homeo_gain = float(args.firing_homeo_gain)
    if args.warmup_ms > 0:
        for m in arms:
            try:
                models[m].cfg.initial_warmup_ms = float(args.warmup_ms)
            except Exception:
                object.__setattr__(models[m].cfg, 'initial_warmup_ms', float(args.warmup_ms))
        print('[warmup] 每个 trial 前稳态预热 %.1f ms（训练+eval）' % args.warmup_ms, flush=True)
    for m in arms:
        with torch.no_grad():
            models[m].tonic.zero_()
            models[m].tonic[:cfg.n_e] = float(args.tonic_e)
    if args.tonic_e != 0.0:
        print('[tonic] E 群 tonic = %.4f' % args.tonic_e, flush=True)
    opts = {m: make_optimizer(models[m], args.lr, args.g_lr) for m in arms}

    done = {}
    for m in arms:
        p = out / m / 'latest.pt'
        if p.exists():
            ck = torch.load(p, map_location='cpu', weights_only=False)
            if ck.get('algorithm') != ALGORITHM:
                raise RuntimeError('Existing checkpoint uses the old backward approximation. '
                                   'Choose an explicitly approved new --out; do not mix runs.')
            _miss, _unexp = models[m].load_state_dict(ck['model'], strict=False)
            assert not _unexp and set(_miss) <= {'tonic'}, (_miss, _unexp)
            opts[m].load_state_dict(ck['optimizer'])
            done[m] = int(ck['step'])
    if done:
        if len(set(done.values())) != 1:
            raise RuntimeError('arms have inconsistent resume steps: %r' % done)
        start = done[arms[0]]
        print('[resume] step %d' % start, flush=True)
        if args.reset_tonic:
            for _m in arms:
                with torch.no_grad():
                    models[_m].tonic.zero_()
            print('[tonic] reset to zero after resume', flush=True)
    else:
        start = 0
    steady = {m: None for m in arms}
    if args.steady_pool > 0:
        if args.tonic_e > 0:
            for m in arms:
                calibrate_tonic(models[m], cfg, device, target_hz=args.tonic_target_hz)
        sgen = torch.Generator(device=device).manual_seed(args.seed + 31)
        for m in arms:
            pool, info = models[m].steady_pool(
                args.steady_pool, sgen,
                warmup_ms=(None if args.steady_warmup_ms < 0 else args.steady_warmup_ms),
                chunk=16)
            steady[m] = pool
            print('[steady_pool] arm=%s size=%d info=%s' % (m, int(pool[0].shape[0]), info), flush=True)
    (out / 'meta.json').write_text(json.dumps(dict(
        args=vars(args), config=cfg.__dict__, methods=list(arms), start_step=start,
        algorithm=ALGORITHM,
    ), indent=1, ensure_ascii=False), encoding='utf-8')

    tasks = list(args.rules) if args.rules else [args.rule]
    task_weights = np.ones(len(tasks), dtype=float)
    if args.task_bias:
        for kv in args.task_bias.split(','):
            k, v = kv.split('='); k = k.strip(); v = float(v)
            if k in tasks: task_weights[tasks.index(k)] = v
        print('[task_bias] %s' % {t: round(w,2) for t,w in zip(tasks, task_weights) if w != 1.0}, flush=True)
    task_prob = task_weights / task_weights.sum()
    task_rng = np.random.RandomState(args.seed + 7777)
    hp = task_hp(args.seed + 100)
    if not args.task_default_delays:
        hp['memory_delay_ms'] = [float(d) for d in args.delays]
    for m in arms:
        (out / m).mkdir(parents=True, exist_ok=True)
    logs = {m: open(out / m / 'train.jsonl', 'a', encoding='utf-8') for m in arms}
    audit_path = out / 'audit.jsonl'
    eval_path = out / 'eval.jsonl'

    previous = {(m, task): {} for m in arms for task in tasks}
    ema_state = {m: {} for m in arms}
    t0 = time.time()
    step = start
    try:
        while step < args.steps:
            task = tasks[task_rng.choice(len(tasks), p=task_prob)]
            trial = generate_trials(task, hp, 'random', batch_size=args.batch, noise_on=not args.no_input_noise)
            x, y, mask = tensors(trial, device)
            noise_probe = bool(args.noise_probe_every > 0 and step % args.noise_probe_every == 0)
            if args.pretrain_noise or noise_probe:
                x = torch.zeros_like(x)
            seed = args.seed + 1000 + step
            for m in arms:
                t_arm = time.time()
                net = models[m]
                if noise_probe:
                    net._task_loss_weight = 0.0
                    net._firing_homeo_reg = float(args.firing_homeo_reg)
                else:
                    net._task_loss_weight = float(args.task_loss_weight)
                    # 修复：常规训练也启用 FR 正则（此前恒置 0，导致 --firing_homeo_reg/--fr_grad_weight 完全失效）
                    net._firing_homeo_reg = float(args.firing_homeo_reg)
                net.zero_grad(set_to_none=True)
                before = {t: getattr(net, 'raw_g_' + t).detach().clone() for t in TAGS}
                physical = [g.detach().clone() for g in net.couplings()]
                gen = torch.Generator(device=device).manual_seed(seed)
                if steady[m] is not None and args.steady_refresh > 0 and step > 0 and step % args.steady_refresh == 0:
                    if args.tonic_e > 0:
                        calibrate_tonic(net, cfg, device, target_hz=args.tonic_target_hz)
                    pool, info = net.steady_pool(args.steady_pool, torch.Generator(device=device).manual_seed(args.seed + 31 + step),
                                                 warmup_ms=(None if args.steady_warmup_ms < 0 else args.steady_warmup_ms), chunk=16)
                    steady[m] = pool
                    print('[steady_pool] refresh at step %d' % step, flush=True)
                pred,loss = training_gradients(net,m,x,y,mask,gen, trial=trial,
                                               rate_reg=args.task_rate_budget_reg,
                                               rate_caps=args.task_rate_caps,
                                               i_rate_reg=args.task_i_rate_reg,
                                               i_rate_cap_hz=args.task_i_rate_cap_hz,
                                               steady_pool=steady[m])
                grads = raw_grads(net)
                if args.grad_ema_beta > 0:
                    beta = args.grad_ema_beta
                    for name, prm in net.named_parameters():
                        if prm.grad is None:
                            continue
                        e = ema_state[m].get(name)
                        if e is None:
                            e = torch.zeros_like(prm)
                            ema_state[m][name] = e
                        e.mul_(beta).add_(prm.grad, alpha=1.0 - beta)
                        prm.grad.copy_(e)
                clip_gradients(net, 10.0)
                opts[m].step()
                q_vals = {'ee': None, 'ei': None, 'ie': None, 'ii': None}
                if q_lab_e is not None:
                    with torch.no_grad():
                        sp_ = torch.nn.functional.softplus
                        g_ = (lambda k: float(getattr(cfg, 'g_ref_' + k))) if cfg.g_normalized else (lambda k: 1.0)
                        A_ee = sp_(net.raw_g_ee) * g_('ee')
                        A_EI = sp_(net.raw_g_ie) * g_('ie')   # target I, source E
                        A_IE = sp_(net.raw_g_ei) * g_('ei')   # target E, source I
                        A_ii = sp_(net.raw_g_ii) * g_('ii')
                        # I 群标签：按其 E→I 输入最强的 E cluster
                        clu_sum = torch.stack([A_EI[:, q_lab_e == c].sum(1) for c in range(q_nclu)], 1)
                        lab_i = clu_sum.argmax(1)
                        def Q(A, ct, cs):
                            msum = A.sum().clamp_min(1e-12)
                            same = (ct[:, None] == cs[None, :]).float()
                            return float((((A - torch.outer(A.sum(1), A.sum(0)) / msum) * same).sum() / msum))
                        q_vals = {'ee': Q(A_ee, q_lab_e, q_lab_e),
                                  'ei': Q(A_EI, lab_i, q_lab_e),
                                  'ie': Q(A_IE, q_lab_e, lab_i),
                                  'ii': Q(A_ii, lab_i, lab_i)}
                        q_val = q_vals['ee']
                row = dict(step=step + 1, method=m, rule=task, loss=float(loss.detach()),
                           struct_Q_ee=q_vals['ee'], struct_Q_ei=q_vals['ei'],
                           struct_Q_ie=q_vals['ie'], struct_Q_ii=q_vals['ii'],
                           perf=performance(pred.detach(), trial.y_loc),
                           seconds=time.time() - t_arm,
                           rate_budget_loss=getattr(net, '_last_rate_budget', 0.0),
                           i_rate_budget_loss=getattr(net, '_last_i_rate_budget', 0.0))
                for t, old_g, new_g in zip(TAGS, physical, net.couplings()):
                    row[t + '_grad_norm'] = float(grads[t].norm())
                    row[t + '_grad_cos_previous'] = cosine(grads[t], previous[(m, task)].get(t, torch.zeros_like(grads[t])))
                    row[t + '_delta_raw'] = float((getattr(net, 'raw_g_' + t).detach() - before[t]).norm())
                    row[t + '_delta_physical'] = float((new_g.detach() - old_g).norm())
                previous[(m, task)] = grads
                logs[m].write(json.dumps(row, ensure_ascii=False) + '\n')
                logs[m].flush()
            step += 1

            if step % args.eval_every == 0 or step == args.steps:
                rows = evaluate(models, args.delays, args.seed + 500, args.eval_trials, device,
                                rules=tasks, warmup_ms=args.warmup_ms,
                                task_default_delays=args.task_default_delays, no_input_noise=args.no_input_noise)
                for r in rows:
                    r['step'] = step
                with eval_path.open('a', encoding='utf-8') as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + '\n')
                print('[eval] step %d | perf %s' % (
                    step, {r['rule'] + '/' + r['method'] + '@%dms' % r['delay_ms']: round(r['perf'], 3) for r in rows}), flush=True)
            if not args.no_audit and (step % args.audit_every == 0 or step == start + 1 or step == args.steps):
                rows = []
                for m in arms:
                    rows += audit(m, models[m], cfg, x, y, mask, seed, device, step)
                with audit_path.open('a', encoding='utf-8') as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + '\n')
                cos = {(r['weights_from'], r['block']): round(r['cosine'], 3) for r in rows}
                print('[audit] step %d | eprop/bptt cos %s' % (step, cos), flush=True)
            if step % args.ckpt_every == 0 or step == args.steps:
                for m in arms:
                    d = out / m
                    ck = dict(model=models[m].state_dict(), optimizer=opts[m].state_dict(), step=step,
                              config=cfg.__dict__, method=m, algorithm=ALGORITHM)
                    torch.save(ck, d / 'latest.pt')
                    torch.save(ck, d / ('ckpt_%07d.pt' % step))
            if step % 100 == 0 or step == args.steps:
                elapsed = time.time() - t0
                eps = (step - start) / elapsed if elapsed > 0 else float('nan')
                eta = (args.steps - step) / eps if eps and eps == eps else float('nan')
                print('[%d/%d] %.1f s | %.2f s/step | ETA %.1f min' % (
                    step, args.steps, elapsed, 1.0 / eps if eps else float('nan'), eta / 60.0), flush=True)
    except KeyboardInterrupt:
        print('[interrupt] saving latest ckpt ...', flush=True)
        for m in arms:
            torch.save(dict(model=models[m].state_dict(), optimizer=opts[m].state_dict(), step=step,
                            config=cfg.__dict__, method=m, algorithm=ALGORITHM), out / m / 'latest.pt')
        raise

    summary = {}
    for m in arms:
        hist = [json.loads(l) for l in (out / m / 'train.jsonl').open(encoding='utf-8') if l.strip()]
        tail = hist[-500:] if len(hist) > 500 else hist
        ev = [json.loads(l) for l in eval_path.open(encoding='utf-8') if l.strip()]
        ev = [r for r in ev if r['method'] == m]
        last_eval = ev[-4 * len(tasks):] if len(ev) >= 4 * len(tasks) else ev
        summary[m] = dict(final_loss=float(np.mean([r['loss'] for r in tail])),
                          final_perf=float(np.mean([r['perf'] for r in tail])),
                          eval_perf={(r['rule'] + '@%d' % r['delay_ms']): r['perf']
                                     for r in last_eval},
                          steps=len(hist))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    for f in logs.values():
        f.close()
    print('[done] %.1f min | summary: %s' % ((time.time() - t0) / 60.0,
                                             json.dumps(summary, ensure_ascii=False)), flush=True)


if __name__ == '__main__':
    main()
