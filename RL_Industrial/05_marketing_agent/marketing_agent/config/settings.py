# -*- coding: utf-8 -*-
"""营销话术 Agent 配置中心：所有超参、路径、密钥集中管理。"""
from __future__ import annotations

from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # ── 路径 ──
    data_dir: Path = ROOT / "data"
    model_dir: Path = ROOT / "models"
    log_dir: Path = ROOT / "logs"

    # ── 状态编码 ──
    # BGE-M3：中英文多语言语义表示，1024 维，比 MiniLM 表达能力更强
    encoder_model: str = "BAAI/bge-m3"
    state_dim: int = 1024
    max_turns: int = 6                    # 状态只取最近 N 轮

    # ── 动作空间 ──
    n_strategies: int = 10

    # ── 离线 DQN ──
    buffer_size: int = 100_000
    batch_size: int = 64
    learning_rate: float = 1e-4
    gamma: float = 0.99
    tau: float = 0.005                    # 软更新目标网络
    train_freq: int = 4
    target_update_interval: int = 100
    total_timesteps: int = 50_000
    seed: int = 42
    cql_alpha: float = 0.5                 # CQL 正则系数，越大越保守

    # ── 奖励权重（reward shaping，可解释）──
    reward_task_completion: float = 2.0  # 人工评分 1-5 映射
    reward_safety_violation: float = -5.0  # 合规红线
    reward_length_penalty: float = -0.2   # 过长惩罚
    reward_repetition_penalty: float = -0.5

    # ── LLM ──
    llm_provider: str = "dashscope"      # dashscope / openai（OpenAI 兼容接口）/ mock（离线测试）
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "qwen-turbo"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 256
    llm_timeout: int = 30
    llm_max_retries: int = 3
    dashscope_api_key: str = ""

    # ── 合规 ──
    banned_terms: tuple[str, ...] = (
        "保证收益", "稳赚", "零风险", "内幕", "包赚",          # "绝对不要告诉别人验证码" 是正常提醒，不列入
        "身份证号", "银行卡密码", "验证码", "短信码",
    )

    @field_validator("data_dir", "model_dir", "log_dir", mode="before")
    @classmethod
    def to_path(cls, v):
        return Path(v)

    def model_post_init(self, __context):
        for d in (self.data_dir, self.model_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)

    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
