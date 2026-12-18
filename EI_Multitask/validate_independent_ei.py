"""Validate independent synapse indexing, Dale signs and dense CUDA adjoints."""
import json
from pathlib import Path

import torch

from ei_network import EIConfig, EINetwork
from independent_ei_network import IndependentEIConfig, IndependentEINetwork


def semantics():
    cfg=EIConfig(n_e=7,n_i=4,n_input=5,n_output=4,pool_size=32,channels=8)
    torch.manual_seed(41)
    shared=EINetwork(cfg)
    matrix=IndependentEINetwork.from_shared(shared)
    assert sum(p.numel() for n,p in matrix.named_parameters() if n.startswith('raw_g_'))==121
    x=torch.randn(5,3,5)
    # The recurrent physical state remains identical after conversion; the
    # decoder deliberately changed from a fast/slow head to a single r head.
    spikes=torch.rand(3,11).round()
    initial=shared.initial_state(3)
    initial=initial[:5]+(spikes,)+initial[6:]
    external=shared.background(1,3,generator=torch.Generator().manual_seed(87))[0]
    a=shared.step(initial,external);b=matrix.step(initial,external)
    for u,v in zip(a[:9],b[:9]):torch.testing.assert_close(u,v,rtol=1e-5,atol=1e-6)
    physical_difference=max(float((u-v).detach().abs().max()) for u,v in zip(a[:9],b[:9]))
    assert matrix.readout.in_features==cfg.n_e and not matrix.cfg.slow_readout
    # Analytic single-spike response and passive retention of the r state.
    state=list(matrix.initial_state(1));state[0]=torch.full_like(state[0],-49.)
    state[0].requires_grad_()
    fired=matrix.step(tuple(state),torch.zeros_like(state[0]))
    expected=(1-matrix.a_rate)*matrix.rate_spike_scale*fired[5][:,:cfg.n_e]
    torch.testing.assert_close(fired[9],expected)
    quiet=matrix.step(fired,torch.zeros_like(state[0]))
    assert quiet[5].sum()==0
    torch.testing.assert_close(quiet[9],matrix.a_rate*fired[9])
    credit=torch.autograd.grad(fired[9].sum(),state[0])[0]
    assert (credit[:,:cfg.n_e]>0).all()
    source_before={n:p.detach().clone() for n,p in shared.named_parameters()}
    spikes=torch.zeros(1,11);spikes[0,2]=1
    before=matrix.recurrent_drive(spikes)
    with torch.no_grad():matrix.raw_g_ee[3,2]+=0.7
    after=matrix.recurrent_drive(spikes)
    change=after[0]-before[0]
    assert torch.nonzero(change,as_tuple=False).tolist()==[[0,3]]
    torch.testing.assert_close(after[1],before[1])
    for n,p in shared.named_parameters():torch.testing.assert_close(p,source_before[n])
    signed=matrix.signed_weight_matrix()
    assert (signed[:,:7]>0).all() and (signed[:,7:]<0).all()
    # Target-specific loss yields separate gradients and separate Adam updates.
    matrix.zero_grad()
    de,_=matrix.recurrent_drive(spikes)
    de[0,1].backward()
    grad=matrix.raw_g_ee.grad
    assert torch.nonzero(grad,as_tuple=False).tolist()==[[1,2]]
    before=matrix.raw_g_ee.detach().clone()
    opt=torch.optim.Adam(matrix.parameters(),lr=1e-3)
    opt.step()
    assert torch.nonzero(matrix.raw_g_ee.detach()-before,as_tuple=False).tolist()==[[1,2]]
    cfg2=IndependentEIConfig(**matrix.config_dict())
    restored=IndependentEINetwork(cfg2);restored.load_state_dict(matrix.state_dict(),strict=True)
    for a,b in zip(matrix.couplings(),restored.couplings()):torch.testing.assert_close(a,b)
    # Checkpoint/recompute must preserve the dense parameter gradients too.
    grads=[]
    for strategy in ('eager','checkpoint','fused'):
        matrix.zero_grad()
        pred=matrix(x,strategy=strategy,generator=torch.Generator().manual_seed(87))
        pred.square().mean().backward()
        grads.append(matrix.raw_g_ee.grad.detach().clone())
    for g in grads[1:]:torch.testing.assert_close(g,grads[0],rtol=1e-4,atol=1e-7)
    return dict(conversion_physical_state_max_abs=physical_difference,
                one_synapse_changes_only_its_target=True,one_synapse_optimizer_update=True,
                source_shared_model_unchanged=True,Dale_signs=True,
                checkpoint_roundtrip=True,CPU_backend_gradient_parity=True,
                single_r_decoder=True,rate_state_impulse_and_decay=True,
                rate_state_gradient_to_spiking_voltage=True)


def adjoint(ne,ni,steps,delays=None):
    from ei_independent_triton import unroll
    torch.manual_seed(19)
    cfg=IndependentEIConfig(n_e=ne,n_i=ni,**(delays or {}))
    net=IndependentEINetwork(cfg).cuda()
    state=list(net.initial_state(3))
    state[0]=torch.full_like(state[0],-50.3)+torch.rand_like(state[0])*.6
    state[3]=torch.rand_like(state[3])*.2
    state[4]=torch.rand_like(state[4])*.2
    state[5]=torch.ones_like(state[5])
    state[6][:,::4]=2
    state=tuple(state)
    external=net.background(steps,3)
    # Nonuniform targets and sources prevent accidental vector reduction.
    gs=tuple(g.detach()*(.7+.6*torch.rand_like(g)) for g in net.couplings())
    objective_weights=[torch.randn_like(s.float()) for s in state]
    feature_weight=torch.randn(3,ne,device='cuda')
    results=[]
    for backend in ('eager','triton','triton_chunked'):
        initial=tuple(s.detach().float().requires_grad_(i!=6) for i,s in enumerate(state))
        ex=external.clone().requires_grad_()
        g=tuple(w.clone().requires_grad_() for w in gs)
        if backend=='eager':
            net.initial_state(3)
            final=initial;feature=0
            for t in range(steps):
                final=net.step(final,ex[t],g);feature=feature+net.features(final)
        elif backend=='triton':
            final,feature=unroll(initial,ex,g,cfg)
        else:
            middle,f1,tail=unroll(initial,ex[:steps//2],g,cfg,return_tail=True)
            final,f2=unroll(middle,ex[steps//2:],g,cfg,tail=tail);feature=f1+f2
        loss=(feature*feature_weight).sum()+sum((v*w).sum() for i,(v,w) in enumerate(zip(final,objective_weights)) if i!=6)
        variables=tuple(v for i,v in enumerate(initial) if i!=6)+(ex,)+g
        gradients=torch.autograd.grad(loss,variables)
        results.append((final,feature,gradients))
    errors=[]
    for backend_index,candidate in enumerate(results[1:]):
        for a,b in zip(results[0][0],candidate[0]):torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-5)
        torch.testing.assert_close(results[0][1],candidate[1],rtol=2e-4,atol=2e-4)
        for index,(a,b) in enumerate(zip(results[0][2],candidate[2])):
            assert torch.isfinite(b).all()
            scale=max(float(a.abs().max()),float(b.abs().max()),1e-12)
            err=float((a-b).abs().max())/scale
            errors.append(err);assert err<5e-4, (ne,ni,steps,delays,backend_index,index,err)
    return dict(n_e=ne,n_i=ni,steps=steps,delays=delays,max_scaled_gradient_error=max(errors),
                forward_feature_max_abs=float((results[0][1]-results[1][1]).detach().abs().max()))


def network_parity(delays=None):
    torch.manual_seed(42)
    cfg=IndependentEIConfig(n_e=7,n_i=4,n_input=5,n_output=4,pool_size=32,channels=8,
                            **(delays or {}))
    net=IndependentEINetwork(cfg).cuda()
    x=torch.randn(4,3,5,device='cuda');outputs=[];gradients=[]
    for strategy in ('eager','triton'):
        net.zero_grad()
        pred=net(x,strategy=strategy,generator=torch.Generator(device='cuda').manual_seed(63))
        pred.square().mean().backward();outputs.append(pred.detach())
        gradients.append({n:p.grad.detach().clone() for n,p in net.named_parameters()})
    torch.testing.assert_close(*outputs,rtol=2e-4,atol=2e-5)
    for name in gradients[0]:torch.testing.assert_close(gradients[0][name],gradients[1][name],rtol=1e-3,atol=1e-6)
    return dict(delays=delays,full_network_forward_max_abs=float((outputs[0]-outputs[1]).abs().max()),
                all_parameter_gradient_parity=True)


def two_phase_protocol():
    """验证 phase3 的 two_phase 更新协议（CPU、eager）。

    性质：① pass A 只改耦合层，pass B 只改输入/读出层；
          ② 同一噪声 RNG 状态下重放的前向逐位可复现；
          ③ pass B 的前向确实用了更新后的耦合（与更新前不同）；
          ④ 参数集划分与实际优化器分组一致。
    """
    import train_independent_ei as TR
    torch.manual_seed(3)
    torch.set_num_threads(1)
    cfg = IndependentEIConfig(n_e=7, n_i=4, n_input=5, n_output=4, pool_size=32, channels=8, dt=0.2)
    net = IndependentEINetwork(cfg).eval()
    opt = TR.optimizer_for(net, lr=1e-2, g_lr=1e-2)
    coupling, aux = TR._phase_param_sets(net)
    assert len(coupling) == 4 and len(aux) == 4, (len(coupling), len(aux))
    group0, group1 = opt.param_groups[0]['params'], opt.param_groups[1]['params']
    assert set(map(id, group0)) == set(map(id, aux)), '优化器 group0 与输入/读出参数集不一致'
    assert set(map(id, group1)) == set(map(id, coupling)), '优化器 group1 与耦合参数集不一致'

    x = torch.randn(3, 2, cfg.n_input)
    gen = torch.Generator().manual_seed(11)

    def fwd():
        opt.zero_grad(set_to_none=True)
        y = net(x, strategy='eager', generator=gen)
        y.square().mean().backward()
        return y.detach().clone()

    rng0 = gen.get_state()
    y_before = fwd()
    gen.set_state(rng0)
    y_replay = fwd()
    torch.testing.assert_close(y_before, y_replay, rtol=0, atol=0)

    # pass A：只更新耦合层
    aux_before = [p.detach().clone() for p in aux]
    coupling_before = [p.detach().clone() for p in coupling]
    gen.set_state(rng0)
    fwd()
    TR._clear_grads(aux)
    opt.step()
    assert all(torch.equal(a, b) for a, b in zip(aux, aux_before)), 'pass A 修改了输入/读出层'
    assert any(not torch.equal(a, b) for a, b in zip(coupling, coupling_before)), 'pass A 没有修改耦合层'

    # pass B：用更新后的耦合重放，只更新输入/读出层
    gen.set_state(rng0)
    y_after_g = fwd()
    assert not torch.equal(y_after_g, y_before), '重放前向没有反映耦合更新'
    aux_before = [p.detach().clone() for p in aux]
    coupling_before = [p.detach().clone() for p in coupling]
    TR._clear_grads(coupling)
    opt.step()
    assert all(torch.equal(a, b) for a, b in zip(coupling, coupling_before)), 'pass B 修改了耦合层'
    assert any(not torch.equal(a, b) for a, b in zip(aux, aux_before)), 'pass B 没有修改输入/读出层'
    return dict(param_sets_match_optimizer_groups=True, replay_bitwise_identical=True,
                pass_a_only_coupling=True, pass_b_only_input_readout=True,
                pass_b_uses_updated_coupling=True)


def main():
    torch.set_num_threads(1)
    result=dict(semantics=semantics(),CUDA_tests=[],two_phase=two_phase_protocol())
    if torch.cuda.is_available():
        for ne,ni,steps in [(7,4,12),(7,4,100),(205,51,12)]:
            result['CUDA_tests'].append(adjoint(ne,ni,steps))
        for delays in (dict(delay_ee=1.,delay_ie=1.,delay_ei=.25),
                       dict(delay_ee=0.,delay_ie=.4,delay_ei=1.6,delay_ii=.2),
                       dict(delay_ee=4.,delay_ie=2.,delay_ei=.2,delay_ii=1.)):
            result['CUDA_tests'].append(adjoint(7,4,12,delays))
        result['full_network']=network_parity()
        result['delayed_full_network']=network_parity(
            dict(delay_ee=1.,delay_ie=1.,delay_ei=.25))
    out=Path(__file__).parent/'results'/'independent_ei_validation.json'
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('PASS: independent conductance interface')


def memory_training_controls():
    """CPU regression checks; no training run or output artifacts."""
    import numpy as np
    import train_independent_ei as training
    from toolkit.training import task_hp
    import task
    import task_shorter

    for module in (task, task_shorter):
        for rule in task.rules_dict['all']:
            hp = task_hp(42)
            hp['memory_delay_ms'] = [600, 1000, 1400]
            trial = module.generate_trials(rule, hp, 'random', batch_size=2, noise_on=False)
            labels = training.task_phase_labels(trial, 'cpu')
            assert labels.shape == trial.x.shape[:2]
            for name, (start, stop) in trial.epochs.items():
                if name.startswith('delay'):
                    assert (stop - start) * hp['dt'] in hp['memory_delay_ms']
                    assert (trial.x[start:stop, :, 1:65] == 0).all()
            # Empty configuration is exactly the legacy RNG path.
            hp1, hp2 = task_hp(7), task_hp(7)
            hp2['memory_delay_ms'] = []
            t1 = module.generate_trials(rule, hp1, 'random', batch_size=2)
            t2 = module.generate_trials(rule, hp2, 'random', batch_size=2)
            np.testing.assert_array_equal(t1.x, t2.x)
            np.testing.assert_array_equal(t1.y, t2.y)
        durations = set()
        hp = task_hp(9)
        hp['memory_delay_ms'] = [600, 1000, 1400]
        for _ in range(30):
            trial = module.generate_trials('delaygo', hp, 'random', batch_size=2)
            a, b = trial.epochs['delay1']
            durations.add((b-a) * hp['dt'])
        assert durations == {600, 1000, 1400}

    class RateModel(torch.nn.Module):
        def __init__(self, hz):
            super().__init__()
            self.rates = torch.nn.Parameter(torch.tensor(hz) / 25.)
        def forward(self, x, rate_trace=None, **kwargs):
            rate_trace.extend(self.rates[:, None, None])
            return self.rates[:, None, None] * 0, ()

    for hz, expected in [([4., 8., 6., 9.], 0.), ([4., 20., 6., 9.], .04)]:
        model = RateModel(hz)
        x = torch.zeros(4, 1, 1)
        training.backward_trial(model, x, x, torch.ones_like(x), None, 'eager', 0,
                                task_rate_budget_reg=1., task_phases=torch.arange(4)[:, None])
        assert abs(model.last_task_budget_loss - expected) < 1e-6
        assert model.rates.grad[0] == 0 and model.rates.grad[2] == 0
        assert (model.rates.grad[1] > 0) == (expected > 0)

    args = training.build_parser().parse_args(['--out', 'unused', '--device', 'cpu'])
    args.noise_cap_reg_i = .01
    args.noise_rate_cap_i_hz = 30.
    for hz in (20., 30., 41.8):
        rate = torch.tensor(hz / 25., requires_grad=True)
        penalty = training.background_i_cap_loss(rate, args)
        penalty.backward()
        assert abs(float(penalty.detach()) - .01 * (max(0., hz-30.) / 25.)**2) < 1e-7
        assert (float(rate.grad) > 0) == (hz > 30.)
    args.noise_cap_reg_i = 0.
    args.noise_rate_band_hz = [3., 5.]
    args.noise_rate_reg = .1
    args.noise_probe_ms = 40.
    args.noise_probe_burnin_ms = 40.
    model = IndependentEINetwork(IndependentEIConfig(
        n_e=7, n_i=4, n_input=5, n_output=4, pool_size=32, channels=8, dt=1.))
    pool = tuple(z.detach().clone() for z in model.initial_state(3))
    pool_before = tuple(z.clone() for z in pool)
    loss, re, ri = training.background_rate_loss(model, args, 2, 3, pool)
    expected = .1 * (torch.relu(3./25-re).square() + torch.relu(re-5./25).square())
    torch.testing.assert_close(loss, expected)  # no implicit I target
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.raw_g_ee.grad is not None
    assert model.encoder.weight.grad is None
    again = training.background_rate_loss(model, args, 2, 3, pool)
    torch.testing.assert_close(re, again[1])
    torch.testing.assert_close(ri, again[2])
    args.noise_cap_reg_i = .01
    capped, cap_e, cap_i = training.background_rate_loss(model, args, 2, 3, pool)
    torch.testing.assert_close(cap_e, re)
    torch.testing.assert_close(cap_i, ri)
    torch.testing.assert_close(capped, loss + training.background_i_cap_loss(ri, args))

    for before, after in zip(pool_before, pool):
        torch.testing.assert_close(before, after)
    args.noise_probe_burnin_ms = 0.
    # With no adaptation, the first step must receive the selected cached state.
    marked_pool = tuple(z.clone() for z in pool)
    marked_pool[0].fill_(-55.)
    original_step = model.step
    seen = []
    def checked_step(state, external, *rest, **kwargs):
        if not seen:
            torch.testing.assert_close(state[0], torch.full_like(state[0], -55.))
            assert not state[0].requires_grad
        seen.append(True)
        return original_step(state, external, *rest, **kwargs)
    model.step = checked_step
    try:
        training.background_rate_loss(model, args, 2, 3, marked_pool)
    finally:
        model.step = original_step
    assert seen
    from types import SimpleNamespace
    args.task_rate_budget_reg = .1
    args.rate_reg = 0.
    x, y = torch.zeros(4, 2, 5), torch.zeros(4, 2, 4)
    trial = SimpleNamespace(x=x.numpy(), epochs={
        'fix1': (0, 1), 'stim1': (1, 2), 'delay1': (2, 3), 'go1': (3, 4)})
    for two_phase in (False, True):
        args.two_phase = two_phase
        args.aux_every = 1
        opt = torch.optim.Adam(model.parameters(), lr=0.)  # protocol test, no weight update
        result = training.train_step(model, opt, args, 'eager', 0, x, y,
                                     torch.ones_like(y), torch.Generator().manual_seed(8),
                                     model.initial_state(2), None, step=0, trial=trial)
        assert np.isfinite(result[0])
        assert set(model.last_phase_rate_hz) == {'fix', 'stim', 'delay', 'go'}
        assert model.last_noise_probe_seconds > 0
        assert model.last_noise_probe_backward_seconds > 0
        if two_phase:
            assert model.last_aux_stepped
        training.train_step(model, opt, args, 'eager', 0, x, y,
                            torch.ones_like(y), torch.Generator().manual_seed(8),
                            model.initial_state(2), None, step=1, trial=trial)
        assert model.last_noise_probe_seconds == 0
        assert model.last_noise_loss == 0 and model.last_noise_rate_hz is None
    return {'task_sets': 2, 'rules_per_set': 20, 'phase_budget_gradients': 'passed',
            'background_gradients_and_rng': 'passed'}


if __name__=='__main__':main()
