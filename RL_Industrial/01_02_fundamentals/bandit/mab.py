"""多臂老虎机：ε-greedy / UCB1 / Thompson Sampling。

统一以"累计懊悔"（regret）衡量算法表现：
每一步的懊悔 = 最优臂的期望收益 - 实际所选臂的期望收益。
"""
from __future__ import annotations

import numpy as np


class BernoulliBandit:
    """K 个伯努利收益臂，拉一次以 probs[arm] 的概率返回 1，否则返回 0。"""

    def __init__(self, probs, rng: np.random.Generator | None = None):
        self.probs = np.asarray(probs, dtype=float)
        self.k = len(self.probs)
        self.best_prob = float(self.probs.max())
        self._rng = rng if rng is not None else np.random.default_rng()

    def pull(self, arm: int) -> int:
        return int(self._rng.random() < self.probs[arm])


class BanditAgent:
    """算法基类：维护每根臂的尝试次数和收益均值，子类只需要实现 select()。"""

    name = "base"

    def __init__(self, k: int):
        self.k = k
        self.counts = np.zeros(k, dtype=int)
        self.values = np.zeros(k, dtype=float)
        self.total_pulls = 0

    def reset(self) -> None:
        self.counts.fill(0)
        self.values.fill(0.0)
        self.total_pulls = 0

    def select(self) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: int) -> None:
        self.total_pulls += 1
        self.counts[arm] += 1
        # 增量式样本均值：新均值 = 旧均值 + (回报 - 旧均值) / 次数
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]

    def run(self, bandit: BernoulliBandit, steps: int) -> np.ndarray:
        """交互 steps 步，返回每步结束时的累计懊悔曲线。"""
        regrets = np.empty(steps, dtype=float)
        cumulative = 0.0
        for step in range(steps):
            arm = self.select()
            reward = bandit.pull(arm)
            cumulative += bandit.best_prob - bandit.probs[arm]
            regrets[step] = cumulative
            self.update(arm, reward)
        return regrets


class EpsilonGreedy(BanditAgent):
    """以 ε 的概率随机探索，其余时间选当前收益均值最高的臂。"""

    name = "epsilon-greedy"

    def __init__(self, k: int, epsilon: float = 0.1, rng: np.random.Generator | None = None):
        super().__init__(k)
        self.epsilon = epsilon
        self._rng = rng if rng is not None else np.random.default_rng()

    def select(self) -> int:
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.k))
        return int(np.argmax(self.values))


class UCB(BanditAgent):
    """UCB1：按"收益均值 + 不确定性奖励"选臂，未试过的臂优先。"""

    name = "ucb1"

    def __init__(self, k: int, exploration: float = 2.0):
        super().__init__(k)
        self.exploration = exploration

    def select(self) -> int:
        untried = np.flatnonzero(self.counts == 0)
        if untried.size:
            return int(untried[0])
        bonus = np.sqrt(self.exploration * np.log(self.total_pulls) / self.counts)
        return int(np.argmax(self.values + bonus))


class ThompsonSampling(BanditAgent):
    """贝叶斯方法：每根臂的收益概率服从 Beta(成功数+1, 失败数+1)，每步从后验采样并选最大。"""

    name = "thompson"

    def __init__(self, k: int, rng: np.random.Generator | None = None):
        super().__init__(k)
        self._successes = np.zeros(k, dtype=float)
        self._rng = rng if rng is not None else np.random.default_rng()

    def reset(self) -> None:
        super().reset()
        self._successes.fill(0.0)

    def select(self) -> int:
        samples = self._rng.beta(self._successes + 1.0, self.counts - self._successes + 1.0)
        return int(np.argmax(samples))

    def update(self, arm: int, reward: int) -> None:
        self._successes[arm] += reward
        super().update(arm, reward)


def main() -> None:
    probs = [0.2, 0.5, 0.35, 0.7, 0.4]
    steps = 2000
    agents = [
        EpsilonGreedy(len(probs), epsilon=0.1, rng=np.random.default_rng(1)),
        UCB(len(probs)),
        ThompsonSampling(len(probs), rng=np.random.default_rng(1)),
    ]
    print(f"臂的期望收益: {probs}，步数: {steps}")
    for agent in agents:
        bandit = BernoulliBandit(probs, rng=np.random.default_rng(7))
        regrets = agent.run(bandit, steps)
        print(f"{agent.name:<16} 最终累计懊悔 = {regrets[-1]:8.1f}  "
              f"最优臂被选次数 = {agent.counts[int(np.argmax(probs))]}")


if __name__ == "__main__":
    main()
