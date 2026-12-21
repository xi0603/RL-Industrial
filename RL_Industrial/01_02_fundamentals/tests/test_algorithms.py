"""基础算法正确性验证（不依赖 matplotlib 绘图）。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bandit"))
sys.path.insert(0, str(ROOT / "tabular"))


def test_epsilon_greedy收敛到最优臂():
    from mab import BernoulliBandit, EpsilonGreedy

    probs = [0.1, 0.3, 0.9]
    agent = EpsilonGreedy(3, epsilon=0.1, rng=np.random.default_rng(0))
    bandit = BernoulliBandit(probs, rng=np.random.default_rng(42))
    agent.run(bandit, 3000)
    assert int(np.argmax(agent.counts)) == 2


def test_ucb先探索没试过的臂():
    from mab import UCB

    agent = UCB(3)
    picks = []
    for _ in range(3):
        arm = agent.select()
        picks.append(arm)
        agent.update(arm, 0)
    assert picks == [0, 1, 2]


def test_thompson采样锁定最优臂():
    from mab import BernoulliBandit, ThompsonSampling

    probs = [0.1, 0.3, 0.9]
    agent = ThompsonSampling(3, rng=np.random.default_rng(0))
    bandit = BernoulliBandit(probs, rng=np.random.default_rng(42))
    agent.run(bandit, 3000)
    assert int(np.argmax(agent.counts)) == 2


def test_q_learning更新公式():
    from q_learning import QLearningAgent

    agent = QLearningAgent(n_states=2, n_actions=4, alpha=0.5, gamma=0.9, seed=0)
    agent.q[1] = [0.0, 2.0, 1.0, 0.0]
    td_error = agent.update(state=0, action=1, reward=-1.0, next_state=1, done=False)
    assert np.isclose(agent.q[0, 1], 0.5 * (-1.0 + 0.9 * 2.0))
    assert np.isclose(td_error, -1.0 + 0.9 * 2.0)


def test_终止状态的q_learning目标不含bootstrap():
    from q_learning import QLearningAgent

    agent = QLearningAgent(n_states=2, n_actions=4, alpha=1.0, gamma=0.9, seed=0)
    agent.q[1] = 100.0
    agent.update(state=0, action=0, reward=5.0, next_state=1, done=True)
    assert np.isclose(agent.q[0, 0], 5.0)


def test_sarsa用实际下一动作的q值():
    from sarsa import SarsaAgent

    agent = SarsaAgent(n_states=2, n_actions=4, alpha=0.5, gamma=0.9, seed=0)
    agent.q[1] = [0.0, 4.0, 9.0, 0.0]
    agent.update(state=0, action=0, reward=1.0, next_state=1, next_action=1, done=False)
    # 用 Q(s', a'=1)=4 而不是 max Q(s')=9，这是 on-policy 与 off-policy 的核心差异
    assert np.isclose(agent.q[0, 0], 0.5 * (1.0 + 0.9 * 4.0))


def test_蒙特卡洛首次访问取平均():
    from mc import MonteCarloAgent

    agent = MonteCarloAgent(n_states=2, n_actions=2, gamma=1.0, epsilon=0.0, seed=0)
    agent.update_from_episode([(0, 1, 2.0)])
    agent.update_from_episode([(0, 1, 4.0)])
    assert agent.counts[0, 1] == 2
    assert np.isclose(agent.q[0, 1], 3.0)
    # 同一回合里重复出现的 (s, a) 只按首次访问计一次，回报从后往前累加
    agent.update_from_episode([(0, 1, 1.0), (1, 0, 2.0), (0, 1, 3.0)])
    assert agent.counts[0, 1] == 3
    assert np.isclose(agent.q[0, 1], (3.0 * 2 + 6.0) / 3)


def test_悬崖环境动力学():
    from cliff_env import DOWN, RIGHT, UP, CliffWalkingEnv

    env = CliffWalkingEnv()
    assert env.reset() == env.start_state
    state, reward, done = env.step(RIGHT)      # 离开起点往右一格就是悬崖：回起点
    assert state == env.start_state and reward == -100.0 and not done
    state, reward, done = env.step(UP)         # 向上走一步
    assert state == env.start_state - env.cols and reward == -1.0 and not done
    env.reset()
    env.step(UP)
    for _ in range(env.cols - 1):
        _, _, done = env.step(RIGHT)
    assert not done
    state, _, done = env.step(DOWN)            # 从终点正上方走下来
    assert done and state == env.goal_state


def test_两种td算法都能完成悬崖世界训练():
    from cliff_env import CliffWalkingEnv
    from q_learning import QLearningAgent
    from sarsa import SarsaAgent

    for cls in (QLearningAgent, SarsaAgent):
        env = CliffWalkingEnv()
        agent = cls(env.n_states, env.n_actions, alpha=0.5, gamma=0.95, epsilon=0.1, seed=0)
        returns = agent.train(env, episodes=50)
        assert len(returns) == 50 and all(np.isfinite(returns))
