"""对比实验：在同一组伯努利臂上多次重复运行三种老虎机算法，输出平均懊悔。

运行：python bandit/compare_bandits.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mab import BernoulliBandit, EpsilonGreedy, ThompsonSampling, UCB

PROBS = [0.2, 0.5, 0.35, 0.7, 0.4]
STEPS = 1000
SEEDS = 50


def evaluate(agent_factory, probs=PROBS, steps=STEPS, seeds=SEEDS):
    """返回每条 seed 的累计懊悔曲线矩阵，形状 [seeds, steps]。"""
    curves = []
    for seed in range(seeds):
        agent = agent_factory(len(probs), seed)
        bandit = BernoulliBandit(probs, rng=np.random.default_rng(10_000 + seed))
        curves.append(agent.run(bandit, steps))
    return np.stack(curves)


def main():
    factories = {
        "epsilon-greedy(0.1)": lambda k, s: EpsilonGreedy(k, epsilon=0.1, rng=np.random.default_rng(s)),
        "ucb1": lambda k, s: UCB(k),
        "thompson": lambda k, s: ThompsonSampling(k, rng=np.random.default_rng(s)),
    }
    results = {name: evaluate(factory) for name, factory in factories.items()}

    print(f"{len(PROBS)} 臂, {STEPS} 步, {SEEDS} 次重复：最终累计懊悔（均值 ± 标准差）")
    for name, curves in results.items():
        final = curves[:, -1]
        print(f"  {name:<22} {final.mean():8.1f} ± {final.std():6.1f}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图")
        return

    out = Path(__file__).resolve().parent.parent / "outputs" / "bandit_regret.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(1, STEPS + 1)
    for name, curves in results.items():
        mean, std = curves.mean(axis=0), curves.std(axis=0)
        plt.plot(steps, mean, label=name)
        plt.fill_between(steps, mean - std, mean + std, alpha=0.2)
    plt.xlabel("step")
    plt.ylabel("cumulative regret")
    plt.title("Bandit algorithms: cumulative regret")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"懊悔曲线已保存到 {out}")


if __name__ == "__main__":
    main()
