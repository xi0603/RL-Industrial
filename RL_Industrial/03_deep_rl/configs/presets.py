# -*- coding: utf-8 -*-
"""预设超参：CartPole / LunarLander 的常用配置。"""
from configs.base import ExperimentConfig


def cart_preset(algo: str) -> ExperimentConfig:
    return ExperimentConfig(
        name=f"cartpole_{algo.lower()}",
        algorithm=algo,
        env_id="CartPole-v1",
        total_timesteps=50_000,
        eval_freq=5_000,
        n_eval_episodes=10,
    )


def lunar_preset(algo: str) -> ExperimentConfig:
    return ExperimentConfig(
        name=f"lunar_{algo.lower()}",
        algorithm=algo,
        env_id="LunarLander-v3",
        total_timesteps=200_000,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        eval_freq=20_000,
        n_eval_episodes=10,
    )


PRESETS = {
    "cart": cart_preset,
    "lunar": lunar_preset,
}
