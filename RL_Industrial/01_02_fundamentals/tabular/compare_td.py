"""对比实验：Q-learning（off-policy）与 SARSA（on-policy）在悬崖网格世界上的表现。

运行：python tabular/compare_td.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cliff_env import ACTION_NAMES, CliffWalkingEnv
from q_learning import QLearningAgent
from sarsa import SarsaAgent

EPISODES = 500
SEEDS = 10


def greedy_path(agent, env) -> str:
    """贪心策略从起点出发的路径（动作方向字符串），跑出上限 100 步。"""
    state = env.reset()
    path = []
    for _ in range(100):
        action = int(np.argmax(agent.q[state]))
        path.append(ACTION_NAMES[action])
        state, _, done = env.step(action)
        if done:
            break
    return "".join(path)


def main():
    factories = {"q-learning": QLearningAgent, "sarsa": SarsaAgent}
    curves: dict[str, np.ndarray] = {}
    for name, cls in factories.items():
        runs = []
        for seed in range(SEEDS):
            env = CliffWalkingEnv()
            agent = cls(env.n_states, env.n_actions, alpha=0.5, gamma=0.95, epsilon=0.1, seed=seed)
            runs.append(agent.train(env, EPISODES))
        curves[name] = np.asarray(runs, dtype=float)

    print(f"悬崖网格世界：{EPISODES} 回合 × {SEEDS} 个种子，最后 50 回合平均回报（均值 ± 标准差）")
    for name, runs in curves.items():
        final = runs[:, -50:].mean(axis=1)
        print(f"  {name:<12} {final.mean():8.1f} ± {final.std():5.1f}")

    print("各算法（seed=0）学到的贪心路径：")
    for name, cls in factories.items():
        env = CliffWalkingEnv()
        agent = cls(env.n_states, env.n_actions, alpha=0.5, gamma=0.95, epsilon=0.1, seed=0)
        agent.train(env, EPISODES)
        path = greedy_path(agent, CliffWalkingEnv())
        print(f"  {name:<12} {path}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图")
        return

    out = Path(__file__).resolve().parent.parent / "outputs" / "tabular_learning_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    window = 20
    for name, runs in curves.items():
        mean = runs.mean(axis=0)
        smooth = np.convolve(mean, np.ones(window) / window, mode="valid")
        plt.plot(np.arange(window, EPISODES + 1), smooth, label=name)
    plt.xlabel("episode")
    plt.ylabel(f"return (moving average, w={window})")
    plt.title("Cliff Walking: Q-learning vs SARSA")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"学习曲线已保存到 {out}")


if __name__ == "__main__":
    main()
