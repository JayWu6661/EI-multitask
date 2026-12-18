"""20-task training and validation. Run from any working directory."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from ei_network import EIConfig, EINetwork

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pytorch'))
from config import get_default_hp
from task import generate_trials, rules_dict


from toolkit.training import (                    # 单一实现（S2b）：函数体在 toolkit/training.py
    task_hp, masked_loss, performance, tensors, optimizer_for, clip_gradients,
)

def backward_trial(model, x, y, mask, noise, strategy, window):
    """Free each window's graph immediately; carry only detached EI state.

    Normalize each window by the full trial length so this is the original
    masked objective with truncated state gradients, including a short tail.
    Update parameters once per trial, after all windows have accumulated.
    """
    state, predictions, total = None, [], 0.0
    mask = mask.reshape_as(y)
    size = window or len(x)
    for start in range(0, len(x), size):
        stop = min(start+size, len(x))
        pred, state = model(x[start:stop], state=state, generator=noise,
                            strategy=strategy, return_state=True)
        loss = masked_loss(pred, y[start:stop], mask[start:stop])*(stop-start)/len(x)
        loss.backward()
        total += float(loss.detach())
        predictions.append(pred.detach())
        state = tuple(s.detach() for s in state)
    return torch.cat(predictions), total


from toolkit.training import evaluate  # 单一实现（S2b）


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    hp = task_hp(args.seed)
    cfg = EIConfig(seed=args.seed, dt=args.dt, n_e=args.n_e, n_i=args.n_i, checkpoint_steps=args.block,
                   surrogate_gain=args.surrogate_gain, tau_slow=args.tau_slow,
                   slow_readout=not args.no_slow,
                   n_input=hp['n_input'], n_output=hp['n_output'])
    saved = torch.load(args.resume,map_location='cpu',weights_only=False) if args.resume else None
    if saved:
        cfg = EIConfig(**saved['config'])
    model = EINetwork(cfg).to(args.device)
    opt = optimizer_for(model,args.lr,args.g_lr)
    noise = torch.Generator(device=args.device).manual_seed(args.seed+100)
    scale_rng = np.random.RandomState(args.seed + 7777)
    first_step = 0
    if saved:
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        hp['rng'].set_state(saved['task_rng'])
        if saved.get('scale_rng') is not None:
            scale_rng.set_state(saved['scale_rng'])
        noise.set_state(saved['noise_rng'])
        torch.set_rng_state(saved['torch_rng'])
        first_step = saved['step']
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(model.config_dict(),indent=2))
    (out/'arguments.json').write_text(json.dumps(vars(args),indent=2))
    rules = rules_dict['all'] if args.rule=='all' else [args.rule]
    strategy = 'eager' if args.strategy == 'tbptt' else args.strategy
    window = args.window
    if window < 0:
        raise ValueError('window must be nonnegative; 0 means full BPTT')
    previous_recurrent_grad = None
    hard_set = set(t.strip() for t in args.hard_tasks.split(',') if t.strip())
    print(json.dumps(dict(input_scale=[args.input_scale_lo,args.input_scale_hi],
                          hard_tasks=sorted(hard_set),
                          hard_scale=[args.hard_scale_lo,args.hard_scale_hi])),flush=True)
    for step in range(first_step, first_step+args.steps):
        rule = hp['rng'].choice(rules)
        tr = generate_trials(rule,hp,'random',batch_size=args.batch)
        x,y,mask = tensors(tr,args.device)
        # Per-trial random re-weighting of the INPUT signal (same recipe as
        # EI_Current).  lo == hi == 1 everywhere is a no-op.
        _lo,_hi = (args.hard_scale_lo,args.hard_scale_hi) if rule in hard_set \
                  else (args.input_scale_lo,args.input_scale_hi)
        if _hi > _lo or _lo != 1.0:
            s = torch.as_tensor(scale_rng.uniform(_lo,_hi,size=(args.batch,)),
                                dtype=x.dtype,device=x.device)
            x = x * s[None,:,None]
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        pred, data_loss = backward_trial(model,x,y,mask,noise,strategy,window)
        reg = sum(p.square().mean() for p in (model.encoder.weight,model.readout.weight))*1e-6
        reg.backward()
        recurrent_grad = torch.cat([p.grad.detach().flatten() for n,p in model.named_parameters()
                                    if n.startswith('raw_g') and p.grad is not None])
        if previous_recurrent_grad is None:
            direction_cosine = None
        else:
            direction_cosine = float(torch.nn.functional.cosine_similarity(
                recurrent_grad, previous_recurrent_grad, dim=0))
        previous_recurrent_grad = recurrent_grad
        raw_norm, norm = clip_gradients(model, args.max_grad_norm)
        opt.step()
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        entry = dict(step=step,rule=str(rule),loss=data_loss+float(reg.detach()),perf=performance(pred,tr.y_loc),
                     seconds=time.perf_counter()-start,grad_norm=float(raw_norm),clipped_grad_norm=float(norm),
                     recurrent_grad_cosine=direction_cosine,
                     task_steps=len(x),
                     peak_mb=torch.cuda.max_memory_allocated()/2**20 if args.device.startswith('cuda') else None)
        print(json.dumps(entry),flush=True)
        with (out/'train.jsonl').open('a') as f:
            f.write(json.dumps(entry)+'\n')
        # Atomic write: a reader mapping latest.pt while torch.save rewrites it
        # makes Windows fail with ERROR_USER_MAPPED_FILE and kills the run.
        _payload = dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1,
                        config=model.config_dict(),task_rng=hp['rng'].get_state(),
                        scale_rng=scale_rng.get_state(),
                        noise_rng=noise.get_state(),torch_rng=torch.get_rng_state())
        _tmp = out/'latest.pt.tmp'
        try:
            torch.save(_payload,_tmp)
            for _ in range(40):
                try:
                    _tmp.replace(out/'latest.pt'); break
                except PermissionError:
                    time.sleep(0.25)
        except Exception as _exc:
            print(json.dumps(dict(save_warning=repr(_exc)[:200],step=step+1)),flush=True)
        if (step+1)%args.eval_every == 0 or step == first_step+args.steps-1:
            report = dict(step=step+1,validation=evaluate(model,rules,args.device,strategy,
                          args.eval_batches,args.batch,args.seed+10000))
            print(json.dumps(report),flush=True)
            with (out/'eval.jsonl').open('a') as f:
                f.write(json.dumps(report)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rule',default='fdgo',choices=rules_dict['all']+['all'])
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--dt',type=float,default=0.20)
    p.add_argument('--n_e',type=int,default=205)
    p.add_argument('--n_i',type=int,default=51)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--strategy',choices=['eager','checkpoint','tbptt','fused','compiled','triton'],default='triton' if torch.cuda.is_available() else 'checkpoint')
    p.add_argument('--window',type=int,default=0,help='Task steps per backward window; 0 = full BPTT')
    p.add_argument('--surrogate_gain',type=float,default=0.01,help='Local spike Jacobian gain; forward spikes unchanged')
    p.add_argument('--block',type=int,default=400,help='Microsteps per triton/fused/checkpoint block')
    p.add_argument('--no_slow',action='store_true',
                   help='read out the filtered trace r directly (doc 2.6); no leaky slow channel')
    p.add_argument('--tau_slow',type=float,default=2000.0,
                   help='Time constant of the slow readout trace; task_dt or less disables the memory it provides')
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--g_lr',type=float,default=1e-4)
    p.add_argument('--max_grad_norm',type=float,default=10.0)
    p.add_argument('--input_scale_lo',type=float,default=1.0,
                   help='lower bound of the per-trial random weight on the INPUT (1.0 = off)')
    p.add_argument('--input_scale_hi',type=float,default=1.0,
                   help='upper bound of the per-trial random weight on the INPUT')
    p.add_argument('--hard_tasks',default='dmsgo,dmsnogo,dmcgo,dmcnogo',
                   help='comma list of hard rules; they use the hard_scale band')
    p.add_argument('--hard_scale_lo',type=float,default=1.0,
                   help='lower bound for hard tasks (1.0 with hi=1.0 = off)')
    p.add_argument('--hard_scale_hi',type=float,default=1.0,
                   help='upper bound for hard tasks (1.0 = off)')
    p.add_argument('--eval_every',type=int,default=50)
    p.add_argument('--eval_batches',type=int,default=8)
    p.add_argument('--resume',help='Trusted local training checkpoint')
    p.add_argument('--out',default=str(Path(__file__).parent/'runs'/'fdgo'))
    train(p.parse_args())
