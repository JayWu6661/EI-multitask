"""homeostasis：firing-rate 正则（精确资格迹梯度，25Hz 归一化单位）。

    zbar <- lambda_f * zbar + (1-lambda_f) * r_t        (r_t 与读出同一模式)
    dev  = clamp(zbar - target, -2, 2)
    grad += C_FR / T * sum_t dev(t) * Ebar(t)            (Ebar = 资格迹 EMA，单位与 ∂r/∂W 一致)

复核意见已并入：rate 与资格迹由调用方按同一模式（count/ema）传入；
dev 先对 batch 求均值、penalty 按群体平均；首步 bar 用当前 r 初始化（不再跳步）。
"""
import torch


class PopulationRate:
    """B 的全窗 E 均值目标与可选 I 单侧预算。输入率和迹均以 25 Hz 为单位。"""

    def __init__(self, n_e, e_weight, i_weight, e_hz, i_hz):
        self.n_e = n_e
        self.weights = (e_weight, i_weight)
        self.targets = (e_hz / 25., i_hz / 25.)
        self.count = 0

    def update(self, step_rate, elig_step, mode, k_sizes):
        if not self.count:
            self.rate = step_rate.new_zeros(step_rate.size(1))
            self.elig = [torch.zeros_like(e[0]) for e in elig_step]
        self.rate.add_(step_rate.mean(0))
        for total, e in zip(self.elig, elig_step):
            total.add_(e.mean(0))
        self.count += 1

    def finish(self, sums, net, metrics):
        loss = self.rate.new_zeros(())
        for j, rows in enumerate((slice(None, self.n_e), slice(self.n_e, None))):
            rates = self.rate[rows] / self.count
            dev = rates.mean() - self.targets[j]
            if j:
                dev = dev.relu()
            penalty = self.weights[j] * dev.square()
            loss += penalty
            scale = 2 * self.weights[j] * dev / (self.count * rates.numel())
            if metrics is not None:
                prefix = 'i_' if j else ''
                metrics[prefix + 'rate_budget_loss'] = float(penalty)
                metrics['ei'[j] + '_rate_hz'] = float(rates.mean() * 25)
                metrics['ei'[j] + '_p95_hz'] = float(torch.quantile(rates, .95) * 25)
            for k, (task, total) in enumerate(zip(sums, self.elig)):
                reg = total[rows] * scale
                if metrics is not None and k < 2:
                    tag = 'ei'[j] + 'ei'[k]
                    jac = getattr(net, 'raw_g_' + tag).sigmoid()
                    if net.cfg.g_normalized:
                        jac *= getattr(net.cfg, 'g_ref_' + tag)
                    if j == k and getattr(net, '_no_autapse', False):
                        jac.fill_diagonal_(0)
                    gt, gf = task[rows] * jac, reg * jac
                    nt, nf = gt.norm(), gf.norm()
                    metrics[tag + '_task_norm'] = float(nt)
                    metrics[tag + '_fr_norm'] = float(nf)
                    metrics[tag + '_task_fr_cos'] = (float((gt * gf).sum() / (nt * nf))
                                                     if nt > 0 and nf > 0 else None)
                    metrics[tag + '_task_mean'] = float(gt.mean())
                    metrics[tag + '_fr_mean'] = float(gf.mean())
                task[rows].add_(reg)
        return loss


class FiringRateHomeostasis:
    def __init__(self, n_e, n_i, target_e_hz=10.0, target_i_hz=15.0, lambda_f=0.98,
                 only_e=True, grad_weight=0.0):
        self.n_e, self.n_i = n_e, n_i
        self.tgt_e = target_e_hz / 25.0
        self.tgt_i = target_i_hz / 25.0
        self.lam = float(lambda_f)
        self.only_e = bool(only_e)
        self.grad_weight = float(grad_weight)
        self.bar_e = None
        self.bar_i = None
        self.penalty = 0.0
        self.n_update = 0
        self.sums = None
        self._ebar = [None, None, None]

    def _ensure(self, k_sizes, device):
        if self.sums is None:
            self.sums = [torch.zeros(self.n_e + self.n_i, k, device=device) for k in k_sizes]

    def update(self, step_rate, elig_step, mode, k_sizes):
        """step_rate [b, N]（25Hz 单位）；elig_step 为 3 族资格迹（单位与 ∂r/∂W 一致）。"""
        r_e = step_rate[:, :self.n_e].mean(0)
        r_i = step_rate[:, self.n_e:].mean(0)
        if self.bar_e is None:
            # 首步直接用当前率初始化，避免"跳过一个 EMA 步"的不一致
            self.bar_e = r_e.detach().clone()
            self.bar_i = r_i.detach().clone()
        else:
            self.bar_e = self.lam * self.bar_e + (1.0 - self.lam) * r_e.detach()
            self.bar_i = self.lam * self.bar_i + (1.0 - self.lam) * r_i.detach()
        self.n_update += 1
        dev_e = (self.bar_e - self.tgt_e).clamp(-2.0, 2.0)
        dev_i = (self.bar_i - self.tgt_i).clamp(-2.0, 2.0)
        # penalty 与文档一致：群体内均方，batch 维由 r 的 batch 均值吸收
        self.penalty += float(dev_e.square().mean())
        if not self.only_e:
            self.penalty += float(dev_i.square().mean())
        if self.grad_weight > 0:
            self._ensure(k_sizes, step_rate.device)
            dev_vec = torch.zeros(step_rate.shape[0], self.n_e + self.n_i,
                                  device=step_rate.device)
            dev_vec[:, :self.n_e] = dev_e.unsqueeze(0)
            if not self.only_e:
                dev_vec[:, self.n_e:] = dev_i.unsqueeze(0)
            for k in range(3):
                tk = elig_step[k].detach()
                prev = self._ebar[k]
                self._ebar[k] = ((1.0 - self.lam) * tk if prev is None
                                 else self.lam * prev + (1.0 - self.lam) * tk)
                self.sums[k].add_(torch.einsum('bj,bji->ji', dev_vec, self._ebar[k]))
