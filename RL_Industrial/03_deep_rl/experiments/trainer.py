# -*- coding: utf-8 -*-
"""统一训练器：封装 SB3，提供可复现、可评估、可复用的实验骨架。"""
from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from configs.base import ExperimentConfig

ALGO_MAP = {"DQN": DQN, "A2C": A2C, "PPO": PPO}


class RewardLogger(BaseCallback):
    """记录每个 episode 回报，供绘图。"""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards: list[float] = []
        self._current = 0.0

    def _on_step(self) -> bool:
        self._current += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.episode_rewards.append(self._current)
            self._current = 0.0
        return True


class Experiment:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.run_dir = Path(cfg.log_dir) / cfg.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        cfg.save(self.run_dir / "config.yaml")

    def run(self, seed: int | None = None) -> dict:
        seed = seed if seed is not None else self.cfg.seed
        run_dir = self.run_dir / f"seed{seed}"      # 每个种子独立目录，结果互不覆盖
        run_dir.mkdir(parents=True, exist_ok=True)
        set_random_seed(seed)

        env = Monitor(gym.make(self.cfg.env_id))
        eval_env = Monitor(gym.make(self.cfg.env_id))

        algo_cls = ALGO_MAP[self.cfg.algorithm]
        model = algo_cls(
            "MlpPolicy", env,
            learning_rate=self.cfg.learning_rate,
            gamma=self.cfg.gamma,
            verbose=0,
            seed=seed,
            tensorboard_log=str(run_dir / "tb"),
            **self._algo_kwargs(),
        )

        reward_logger = RewardLogger()
        eval_cb = EvalCallback(
            eval_env,
            best_model_save_path=str(run_dir / "best"),
            log_path=str(run_dir / "eval"),
            eval_freq=self.cfg.eval_freq,
            n_eval_episodes=self.cfg.n_eval_episodes,
            deterministic=True,
        )

        model.learn(
            total_timesteps=self.cfg.total_timesteps,
            callback=[reward_logger, eval_cb],
        )

        mean_reward, std_reward = evaluate_policy(
            model, eval_env, n_eval_episodes=self.cfg.n_eval_episodes, deterministic=True
        )

        if self.cfg.save_model:
            model.save(str(run_dir / "final_model"))

        result = {
            "algorithm": self.cfg.algorithm,
            "env": self.cfg.env_id,
            "seed": seed,
            "mean_reward": round(float(mean_reward), 2),
            "std_reward": round(float(std_reward), 2),
            "episode_rewards": reward_logger.episode_rewards,
        }
        (run_dir / f"result_seed{seed}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        env.close()
        eval_env.close()
        return result

    def _algo_kwargs(self) -> dict:
        c = self.cfg
        if c.algorithm == "PPO":
            return dict(n_steps=c.n_steps, batch_size=c.batch_size,
                        n_epochs=c.n_epochs, clip_range=c.clip_range,
                        ent_coef=c.ent_coef, gae_lambda=c.gae_lambda)
        if c.algorithm == "A2C":
            return dict(n_steps=c.n_steps, gae_lambda=c.gae_lambda, ent_coef=c.ent_coef)
        if c.algorithm == "DQN":
            return dict(buffer_size=c.buffer_size, batch_size=c.batch_size,
                        exploration_initial_eps=c.exploration_initial_eps,
                        exploration_final_eps=c.exploration_final_eps,
                        exploration_fraction=c.exploration_fraction,
                        target_update_interval=c.target_update_interval,
                        learning_starts=1000)
        return {}
