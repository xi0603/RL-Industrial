"""表格型 SARSA：on-policy 时序差分控制。

与 Q-learning 的唯一区别是目标值用"实际将要执行的下一动作"的 Q 值，
因此学到的策略会把探索带来的风险也算进去（例如会绕开悬崖边缘）。
"""
from __future__ import annotations

from q_learning import QLearningAgent


class SarsaAgent(QLearningAgent):
    name = "sarsa"

    def update(self, state: int, action: int, reward: float,
               next_state: int, next_action: int, done: bool) -> float:
        """Q(s,a) <- Q(s,a) + α [r + γ·Q(s',a') - Q(s,a)]，返回 TD 误差。"""
        target = reward + (0.0 if done else self.gamma * float(self.q[next_state, next_action]))
        td_error = target - self.q[state, action]
        self.q[state, action] += self.alpha * td_error
        return float(td_error)

    def run_episode(self, env) -> float:
        state = env.reset()
        action = self.act(state)
        total_reward = 0.0
        while True:
            next_state, reward, done = env.step(action)
            next_action = 0 if done else self.act(next_state)
            self.update(state, action, reward, next_state, next_action, done)
            total_reward += reward
            state, action = next_state, next_action
            if done:
                return total_reward
