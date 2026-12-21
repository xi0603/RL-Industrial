# -*- coding: utf-8 -*-
"""
训练入口：加载对话 → 划分训练/留出集 → 编码状态 → 离线 DQN → 过拟合检查 → 保存。

留出集按整段对话划分（不是按 transition），避免同一对话同时出现在两边造成泄漏。
"""
from __future__ import annotations

import argparse

from marketing_agent.agents.dqn import OfflineDQNAgent
from marketing_agent.config.settings import settings
from marketing_agent.utils.data import TransitionDataset


def main(data_path: str, timesteps: int | None, train_ratio: float):
    dataset = TransitionDataset(data_path)
    if len(dataset) == 0:
        raise RuntimeError("没有有效训练数据，请先标注对话数据")
    if len(dataset) < 5:
        raise RuntimeError("对话数太少，无法划分留出集。至少需要 5 段对话。")

    train_ids, val_ids = dataset.split(train_ratio=train_ratio)
    train_ts = dataset.transitions_for(train_ids)
    val_ts = dataset.transitions_for(val_ids)
    print(f"[split] 训练 {len(train_ids)} 段对话 / {len(train_ts)} 条 transition，"
          f"留出 {len(val_ids)} 段 / {len(val_ts)} 条")

    state_dim = len(train_ts[0]["state"])
    agent = OfflineDQNAgent(state_dim=state_dim, n_actions=settings.n_strategies)
    agent.fill_buffer(train_ts)

    # 训练步数与数据量挂钩：小数据跑满配置步数只会过拟合
    steps = timesteps or min(settings.total_timesteps, 300 * len(train_ts))
    print(f"[train] 训练步数: {steps}")
    agent.train(steps)

    train_loss = agent.eval_loss(train_ts)
    val_loss = agent.eval_loss(val_ts)
    gap_ratio = (val_loss - train_loss) / max(abs(train_loss), 1e-6)
    print(f"[eval] 训练集损失={train_loss:.4f}  留出集损失={val_loss:.4f}  差距={gap_ratio:+.1%}")
    if gap_ratio > 0.5:
        print("[WARN] 留出集损失明显高于训练集，存在过拟合。"
              "建议增加对话数量、减少训练步数，或换用 CQL/IQL 等保守离线 RL 算法。")

    agent.save(settings.model_dir / "dqn_marketing.pt")

    breakdowns = [t["reward_breakdown"] for t in train_ts]
    n_done = sum(1 for t in train_ts if t["done"])
    avg_task = sum(b["task"] for b in breakdowns) / len(breakdowns)
    violations = sum(len(b["violations"]) for b in breakdowns)
    print(f"[summary] 平均任务分={avg_task:.3f}  合规违规数={violations}  "
          f"终止 transition={n_done}/{len(train_ts)}")
    if n_done == len(train_ts):
        print("[WARN] 所有 transition 都是终止状态，Bellman 目标退化为 r，"
              "DQN 等价于有监督回归。请使用多轮对话数据以获得真正的多步信号。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(settings.data_dir / "dialogue_logs.jsonl"))
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    args = parser.parse_args()
    main(args.data, args.timesteps, args.train_ratio)
