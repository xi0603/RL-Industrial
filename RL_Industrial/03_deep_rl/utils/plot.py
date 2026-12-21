# -*- coding: utf-8 -*-
"""学习曲线绘图：多 seed 均值 ± 标准差。"""
from __future__ import annotations

import numpy as np


def plot_learning_curve(results: list[dict], save_path: str):
    import matplotlib
    matplotlib.use("Agg")  # 无头环境
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    curves = []
    for r in results:
        rewards = np.asarray(r["episode_rewards"], dtype=float)
        if len(rewards) == 0:
            continue
        # 按 episodes 对齐到最短长度
        curves.append(rewards)

    if not curves:
        plt.close()
        return

    min_len = min(len(c) for c in curves)
    curves = [c[:min_len] for c in curves]
    arr = np.stack(curves)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)

    x = np.arange(min_len)
    plt.plot(x, mean, label="mean", linewidth=2)
    plt.fill_between(x, mean - std, mean + std, alpha=0.3, label="±1 std")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(f"{results[0]['algorithm']} on {results[0]['env']} ({len(results)} seeds)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
