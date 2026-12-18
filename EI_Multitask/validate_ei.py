"""Evidence-producing validation; JSON output is not a substitute for passing gates."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import numpy as np
import torch
from scipy.signal import welch
from ei_network import EIConfig, EINetwork, surrogate_spike
from train_ei import task_hp, tensors, masked_loss, ROOT

sys.path.insert(0,str(ROOT/'EI_SRNN'))
from ei_batch import EIBatch
from task import generate_trials, rules_dict


def compatibility():
    hp = task_hp()
    records=[]
    for rule in rules_dict['all']:
        tr=generate_trials(rule,hp,'random',batch_size=2)
        x,y,m=tensors(tr,'cpu')
        assert x.shape[-1]==85 and y.shape[-1]==33
        assert m.shape==(y.shape[0]*2,33)
        assert masked_loss(y,y,m)==0
        records.append(dict(rule=rule,steps=len(x)))
    return records


def reference_check():
    """Replay reference Poisson draws to compare genuine EIBatch.run states."""
    torch.manual_seed(1)
    cfg=EIConfig()
    net=EINetwork(cfg)
    ref=EIBatch(1,device='cpu',seeds=[1])
    n=cfg.n_e
    state=tuple(t.clone() for t in (ref.v,ref.x_e,ref.x_i,ref.g_e,ref.g_i,ref.S,ref.ref))
    state=state+(torch.zeros(1,n),torch.zeros(1,n))
    draws=[]
    original=torch.poisson
    def capture(*args,**kwargs):
        result=original(*args,**kwargs)
        draws.append(result.clone())
        return result
    with patch('torch.poisson',capture):
        reference=ref.run(20,warmup_ms=0,bin_ms=5,track_neurons=False,record_spikes=True)
    count=torch.zeros(1,cfg.n_e+cfg.n_i)
    with torch.no_grad():
        for pool in draws:
            ext=torch.bmm(pool.unsqueeze(1),ref.sel).squeeze(1)*ref.g_bg
            state=net.step(state,ext)
            count+=state[5]
    target=(ref.v,ref.x_e,ref.x_i,ref.g_e,ref.g_i,ref.S,ref.ref)
    errors=[float((a-b).abs().max()) for a,b in zip(state,target)]
    counts=np.concatenate([reference['spk_e'],reference['spk_i']],axis=1)
    np.testing.assert_array_equal(count.numpy(),counts)
    assert max(errors)<1e-3,errors
    return dict(max_errors=errors,spikes=float(count.sum()),passed=True)


def gradients():
    voltage = torch.linspace(-80, -30, 101, dtype=torch.float64, requires_grad=True)
    for gain in (1.0, 0.01):
        spikes = surrogate_spike(voltage, -50, 2, gain)
        torch.testing.assert_close(spikes, (voltage >= -50).double(), rtol=0, atol=0)
        actual, = torch.autograd.grad(spikes.sum(), voltage)
        sigmoid = torch.sigmoid((voltage.detach()+50)/2)
        torch.testing.assert_close(actual, gain*sigmoid*(1-sigmoid)/2)
    torch.manual_seed(3)
    model=EINetwork(EIConfig(task_dt=1,checkpoint_steps=10))
    gen=torch.Generator().manual_seed(5)
    init=model.initial_state(2,gen)
    # Start on the active attractor so every parameter group is exercised.
    with torch.no_grad():
        for ext in model.background(2000, 2, gen):
            init=model.step(init,ext)
    x=torch.randn(4,2,85)
    target=torch.rand(4,2,33)
    results={}
    all_grads={}
    outputs={}
    for method in ['eager','checkpoint','tbptt','fused']:
        model.zero_grad(set_to_none=True)
        gen.manual_seed(7)
        y=model(x,state=init,generator=gen,strategy=method)
        loss=masked_loss(y,target,torch.ones(8,33))
        loss.backward()
        norms={n:float(p.grad.norm()) for n,p in model.named_parameters()}
        assert all(np.isfinite(v) and v>0 for v in norms.values()),norms
        outputs[method]=y.detach()
        all_grads[method]={n:p.grad.clone() for n,p in model.named_parameters()}
        results[method]=dict(loss=float(loss.detach()),grad_norms=norms)
    for name in all_grads['eager']:
        torch.testing.assert_close(all_grads['eager'][name],all_grads['checkpoint'][name])
        torch.testing.assert_close(all_grads['eager'][name],all_grads['fused'][name],rtol=1e-4,atol=1e-6)
    torch.testing.assert_close(outputs['eager'],outputs['fused'])
    results['checkpoint_matches_full_bptt']=True
    results['fused_forward_checked'] = True
    results['fused_gradients_checked'] = True
    return results


def dynamics(duration=3000, warmup=500):
    model=EINetwork()
    c=model.cfg
    gen=torch.Generator().manual_seed(102)
    state=model.initial_state(3,gen)
    counts=torch.zeros(3,c.n_e+c.n_i)
    bins=[]
    clock=time.perf_counter()
    with torch.no_grad():
        for start in range(0,round(duration/c.dt),100):
            bg=model.background(min(100,round(duration/c.dt)-start),3,gen)
            bin_count=torch.zeros(3)
            for j,ext in enumerate(bg):
                state=model.step(state,ext)
                if (start+j+1)*c.dt>warmup:
                    counts+=state[5]
                    bin_count+=state[5][:,:c.n_e].sum(-1)
            if start*c.dt>=warmup:
                bins.append(bin_count)
    rates=counts/((duration-warmup)/1000)
    pop=torch.stack(bins).numpy()
    f,p=welch(pop,fs=200,axis=0,nperseg=min(128,len(pop)))
    band=(f>=20)&(f<=95)
    peaks=f[band][p[band].argmax(axis=0)]
    return dict(duration_ms=duration,warmup_ms=warmup,rate_e=rates[:,:c.n_e].mean(-1).tolist(),
                rate_i=rates[:,c.n_e:].mean(-1).tolist(),peak_hz=peaks.tolist(),
                seconds=time.perf_counter()-clock,config=model.config_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dynamics',action='store_true')
    p.add_argument('--output',default=str(Path(__file__).parent/'results'/'validation.json'))
    args=p.parse_args()
    torch.set_num_threads(1)
    report=dict(compatibility=compatibility(),reference=reference_check(),gradients=gradients())
    print(json.dumps(report,indent=2),flush=True)
    if args.dynamics:
        report['dynamics']=dynamics()
        print(json.dumps(report['dynamics'],indent=2),flush=True)
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2))
