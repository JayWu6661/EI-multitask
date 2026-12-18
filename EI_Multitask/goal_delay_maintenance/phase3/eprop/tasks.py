"""任务批量生成与 held-out 评估（从旧脚本搬迁）。"""
import numpy as np
import torch

from toolkit.training import task_hp, generate_trials, tensors, performance, masked_loss


def make_batch(rule, hp, batch, device, noise_on=True):
    trial = generate_trials(rule, hp, 'random', batch_size=batch, noise_on=noise_on)
    x, y, mask = tensors(trial, device)
    return trial, x, y, mask


def evaluate(models, delays, seed, trials, device, rules=None, warmup_ms=0.0,
             task_default_delays=False, no_input_noise=False):
    """Held-out 评估；task_default_delays=True 时每任务用 4 个种子各一批再平均。"""
    rows = []
    n_rep = 4 if task_default_delays else 1
    for rule in (rules or ['delaydm1']):
        conds = [None] if task_default_delays else list(delays)
        for delay in conds:
            for method, net in models.items():
                net.eval()
                perfs, losses = [], []
                with torch.no_grad():
                    for _rep in range(n_rep):
                        _seed = seed + 1000 * _rep
                        _hp = task_hp(_seed)
                        _hp['rng'] = np.random.RandomState(_seed)
                        if delay is not None:
                            _hp['memory_delay_ms'] = [float(delay), float(delay)]
                        _trial = generate_trials(rule, _hp, 'random', batch_size=trials,
                                                 noise_on=not no_input_noise)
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
                        losses.append(float(masked_loss(_pred, _y, _m)))
                        perfs.append(float(performance(_pred, _trial.y_loc)))
                net.train()
                rows.append(dict(method=method, rule=rule,
                                 delay_ms=(float(delay) if delay is not None else -1.0),
                                 trials=int(trials * n_rep),
                                 perf=float(np.mean(perfs)), loss=float(np.mean(losses))))
    return rows
