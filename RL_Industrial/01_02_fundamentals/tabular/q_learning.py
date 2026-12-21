"""表格型 Q-learning：off-policy 时序差分控制。

目标策略是贪心的 max_a Q(s', a)，行为策略是 ε-greedy，二者分离，
所以是 off-policy——这也是后来 DQN 能配合经验回放的理论基础。
"""
from __future__ import annotations

import numpy as np


class QLearningAgent:
    name = "q-learning"

    def __init__(self, n_states: int, n_actions: int = 4,
                 alpha: float = 0.1, gamma: float = 0.9, epsilon: float = 0.1, seed: int = 0):
        self.n_states, self.n_actions = n_states, n_actions
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((n_states, n_actions), dtype=float)

    def act(self, state: int) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q[state]))

    def update(self, state: int, action: int, reward: float,
               next_state: int, done: bool) -> float:
        """Q(s,a) <- Q(s,a) + α [r + γ·max_a' Q(s',a') - Q(s,a)]，返回 TD 误差。"""
        target = reward + (0.0 if done else self.gamma * float(self.q[next_state].max()))
        td_error = target - self.q[state, action]
        self.q[state, action] += self.alpha * td_error
        return float(td_error)

    def run_episode(self, env) -> float:
        state = env.reset()
        total_reward = 0.0
        while True:
            action = self.act(state)
            next_state, reward, done = env.step(action)
            self.update(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            if done:
                return total_reward

    def train(self, env, episodes: int) -> list[float]:
        return [self.run_episode(env) for _ in range(episodes)]

    def greedy_policy(self) -> np.ndarray:
        return np.argmax(self.q, axis=1)
