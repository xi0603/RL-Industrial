# -*- coding: utf-8 -*-
"""实验入口：python -m experiments.run_experiment --preset cart --algo PPO --seeds 3"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

# 支持 `python experiments/run_experiment.py` 直接运行：脚本目录在 sys.path[0] 时也能找到 configs/experiments
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.presets import PRESETS
from experiments.trainer import Experiment
from utils.plot import plot_learning_curve


def main(preset: str, algo: str, seeds: int):
    cfg = PRESETS[preset](algo)
    exp = Experiment(cfg)
    results = []
    for i in range(seeds):
        print(f"[run] {cfg.name} seed={cfg.seed + i}")
        results.append(exp.run(seed=cfg.seed + i))

    rewards = [r["mean_reward"] for r in results]
    summary = {
        "algorithm": algo,
        "env": cfg.env_id,
        "seeds": seeds,
        "mean_reward": round(statistics.mean(rewards), 2),
        "std_reward": round(statistics.stdev(rewards), 2) if seeds > 1 else 0.0,
        "per_seed": rewards,
    }
    Path(exp.run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_learning_curve(results, exp.run_dir / "learning_curve.png")
    print(f"[done] {summary}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default="cart")
    p.add_argument("--algo", choices=["DQN", "A2C", "PPO"], default="PPO")
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()
    main(args.preset, args.algo, args.seeds)
