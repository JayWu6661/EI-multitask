# -*- coding: utf-8 -*-
"""严格 Urn Model with Triggering（Tria et al. 2014）—— 计数版（O(颜色数)，与球数无关）。

颜色空间 = 3200 个 (task, 方向, 强度) 组合；池 = 每色若干个"球"，只存**计数**：
  * 抽样概率 ∝ 该色计数；
  * 抽中后 counts[i] += rho（触发）；
  * novelty：从"从未用过"的颜色里取一个 counts[j] += 1（颜色用尽后随机取已有颜色）。
与物化球列表的版本**等价**，但每抽 O(3200) 而不是 O(球数)。
"""
import numpy as np


class UrnSampler:
    def __init__(self, seed=1, rules=None, n_dir=32, n_strength_slots=5,
                 rho=10.0, novelty=True, boost=None):
        self.rules = list(rules)
        self.n_dir = int(n_dir)
        self.n_strength = int(n_strength_slots)
        self.rho = float(rho)
        self.novelty = bool(novelty)
        self.rng = np.random.RandomState(seed)
        self.colors = np.array([(ri, di, si)
                                for ri in range(len(self.rules))
                                for di in range(self.n_dir)
                                for si in range(self.n_strength)], dtype=np.int64)
        self.n_color = len(self.colors)
        self.n_inst = self.n_color                     # 兼容旧字段名
        # 初始计数：1 + boost
        self.counts = np.ones(self.n_color, dtype=np.float64)
        for rule, factor in (boost or {}).items():
            if rule in self.rules:
                sel = self.colors[:, 0] == self.rules.index(rule)
                self.counts[sel] += float(factor) - 1.0
        self.unused = np.arange(self.n_color)
        self.rng.shuffle(self.unused)
        self.draws = 0

    @property
    def n_balls(self):
        return int(self.counts.sum())

    def draw(self, n=1):
        out = []
        for _ in range(n):
            p = self.counts / self.counts.sum()
            ci = int(self.rng.choice(self.n_color, p=p))
            ri, di, si = self.colors[ci]
            out.append((self.rules[ri], int(di), int(si)))
            self.counts[ci] += self.rho                # 触发
            if self.novelty:                            # 新颖性：新颜色 +1
                if self.unused.size:
                    new_ci = int(self.unused[-1])
                    self.unused = self.unused[:-1]
                else:
                    new_ci = int(self.rng.randint(self.n_color))
                self.counts[new_ci] += 1.0
            self.draws += 1
        return out

    def draw_rule(self):
        rule, _di, _si = self.draw(1)[0]
        return rule

    def rule_counts(self):
        agg = np.zeros(len(self.rules))
        for ri in range(len(self.rules)):
            agg[ri] = self.counts[self.colors[:, 0] == ri].sum()
        return {r: float(agg[i]) for i, r in enumerate(self.rules)}

    def color_counts(self):
        return self.counts

    def summary(self, top=6):
        rc = self.rule_counts()
        s = sum(rc.values()) or 1e-9
        order = sorted(rc, key=rc.get, reverse=True)
        return dict(draws=self.draws, colors=self.n_color, balls=self.n_balls,
                    head=[(r, round(rc[r] / s, 4)) for r in order[:top]],
                    tail=[(r, round(rc[r] / s, 4)) for r in order[-top:]])
