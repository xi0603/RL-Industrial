# -*- coding: utf-8 -*-
"""统一实验配置：dataclass + YAML 覆盖，所有算法共用。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass
class ExperimentConfig:
    # 实验标识
    name: str = "exp"
    algorithm: str = "PPO"             # DQN / A2C / PPO（REINFORCE 见 algorithms/ 下的手写参考实现）
    env_id: str = "CartPole-v1"

    # 可复现
    seed: int = 42
    n_seeds: int = 3                   # 多个随机种子取均值±方差

    # 训练
    total_timesteps: int = 50_000
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10

    # DQN 专用
    buffer_size: int = 100_000
    exploration_initial_eps: float = 1.0
    exploration_final_eps: float = 0.05
    exploration_fraction: float = 0.3
    target_update_interval: int = 500

    # 评估与日志
    eval_freq: int = 10_000
    n_eval_episodes: int = 10
    log_dir: str = "logs"
    save_model: bool = True

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path):
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, allow_unicode=True)
