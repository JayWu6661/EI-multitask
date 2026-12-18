"""Target-size, untruncated BPTT gates; no clipping or optimizer for gradients."""
import json
import argparse
from pathlib import Path
import torch
from ei_network import EIConfig, EINetwork
from train_ei import task_hp, tensors, masked_loss
from task import generate_trials, rules_dict


def main(seed=1):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = EINetwork(EIConfig(checkpoint_steps=400,seed=seed)).cuda()
    hp = task_hp(123)
    records = []
    for rule in rules_dict['all']:
        trial = generate_trials(rule, hp, 'random', batch_size=2)
        x, y, mask = tensors(trial, 'cuda')
        model.zero_grad(set_to_none=True)
        gen = torch.Generator(device='cuda').manual_seed(17)
        pred = model(x, generator=gen, strategy='triton')
        loss = masked_loss(pred, y, mask)
        loss.backward()
        norms = {n: float(p.grad.double().norm()) for n,p in model.named_parameters()}
        assert all(torch.isfinite(p.grad).all() for p in model.parameters()), rule
        assert all(norms[n] > 0 for n in norms if n.startswith('raw_g')), rule
        row = dict(rule=rule, microsteps=len(x)*model.micro_steps,
                   loss=float(loss.detach()), norms=norms)
        records.append(row)
        print(json.dumps(row), flush=True)
        del pred, loss

    # Isolate recurrent learning: encoder/readout are frozen, input/noise replayed.
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith('raw_g'))
    params = [p for p in model.parameters() if p.requires_grad]
    before = [g.detach().clone() for g in model.couplings()]
    opt = torch.optim.Adam(params, lr=1e-3)
    trial = generate_trials('fdgo', task_hp(9), 'random', batch_size=4)
    x,y,mask = tensors(trial, 'cuda')
    losses = []
    for step in range(61):
        opt.zero_grad(set_to_none=True)
        gen = torch.Generator(device='cuda').manual_seed(29)
        pred = model(x, generator=gen, strategy='triton')
        loss = masked_loss(pred,y,mask)
        losses.append(float(loss.detach()))
        if step < 60:
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in params)
            opt.step()  # deliberately no clipping
        if step % 10 == 0:
            print(json.dumps(dict(recurrent_only_step=step,loss=losses[-1])),flush=True)
    changes = [float((g.detach()-old).norm()) for g,old in zip(model.couplings(),before)]
    report = dict(config=model.config_dict(),all_tasks=records,
                  recurrent_only=dict(losses=losses,coupling_changes=changes,
                                      optimizer='Adam, lr=0.001, no clipping',
                                      frozen='encoder and readout',noise='fixed replay'))
    path = Path(__file__).parent/'results'/f'full_bptt_validation_seed{seed}.json'
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    assert all(v > 0 for v in changes)
    assert losses[-1] < losses[0], 'Recurrent-only optimization did not improve loss'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=1)
    main(parser.parse_args().seed)
