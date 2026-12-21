"""首次访问蒙特卡洛控制：不依赖 bootstrap，用完整回合的实际回报估计 Q 值。"""
from __future__ import annotations

import numpy as np
from q_learning import QLearningAgent


class MonteCarloAgent(QLearningAgent):
    name = "monte-carlo"

    def __init__(self, n_states: int, n_actions: int = 4,
                 gamma: float = 0.9, epsilon: float = 0.1, seed: int = 0):
        super().__init__(n_states, n_actions, alpha=1.0, gamma=gamma, epsilon=epsilon, seed=seed)
        self.counts = np.zeros((n_states, n_actions), dtype=int)

    def update_from_episode(self, episode: list[tuple[int, int, float]]) -> None:
        """episode 为 [(state, action, reward), ...]；按首次访问更新 Q 的均值。

        先倒序算出每一步的回报（从该步起折扣累加），再正序遍历只保留每个 (s, a)
        第一次出现的位置——这样用的是首次访问的回报，而不是最后一次的。
        """
        returns_to_go = [0.0] * len(episode)
        running = 0.0
        for i in range(len(episode) - 1, -1, -1):
            running = episode[i][2] + self.gamma * running
            returns_to_go[i] = running

        visited: set[tuple[int, int]] = set()
        for (state, action, _), returns in zip(episode, returns_to_go):
            pair = (state, action)
            if pair in visited:
                continue
            visited.add(pair)
            self.counts[state, action] += 1
            self.q[state, action] += (returns - self.q[state, action]) / self.counts[state, action]

    def run_episode(self, env) -> float:
        state = env.reset()
        episode: list[tuple[int, int, float]] = []
        total_reward = 0.0
        while True:
            action = self.act(state)
            next_state, reward, done = env.step(action)
            episode.append((state, action, reward))
            total_reward += reward
            state = next_state
            if done:
                self.update_from_episode(episode)
                return total_reward
