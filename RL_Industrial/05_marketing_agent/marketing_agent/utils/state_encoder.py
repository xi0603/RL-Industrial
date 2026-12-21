# -*- coding: utf-8 -*-
"""
真实对话状态编码器。

原项目致命缺陷：build_state() 虽然写了真实编码，但环境的 reset/step 完全没用它，
返回的是随机向量和全零 —— DQN 学的是噪声。

本模块：把对话历史编码成定长语义状态向量。
状态 = 最近 N 轮对话的语义（按轮次指数加权，越近权重越大），向量 L2 归一化。
"""
from __future__ import annotations

import threading

import numpy as np

from marketing_agent.config.settings import settings

# 每往前一轮（一条消息），权重乘以该系数：越新的发言对当前决策影响越大
RECENCY_DECAY = 0.7


class StateEncoder:
    """线程安全的单例： SentenceTransformer 加载一次，全局复用。"""

    _instance = None
    CACHE_SIZE = 8192
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(settings.encoder_model)
        self.dim = settings.state_dim
        self._cache = {}
        self._cache_lock = threading.Lock()
        self._initialized = True

    def encode(self, text: str) -> np.ndarray:
        """编码单句并缓存，重复出现的句子不重复推理。"""
        with self._cache_lock:
            cached = self._cache.get(text)
        if cached is None:
            cached = np.asarray(
                self.model.encode(text, convert_to_numpy=True, normalize_embeddings=True),
                dtype=np.float32,
            )
            with self._cache_lock:
                if len(self._cache) < self.CACHE_SIZE:      # 有上限，不会随对话量无限增长
                    self._cache[text] = cached
        return cached

    def encode_dialogue(self, history: list[dict] | None) -> np.ndarray:
        """把一段对话历史编码成定长状态向量。

        - 只取最近 max_turns 轮（每轮按 user + assistant 两条消息计）
        - 每条消息编码后按时间做指数加权：最新一条权重 1，往前每条乘以 RECENCY_DECAY
        - 加权求和后做 L2 归一化；空历史返回全零向量，不编造信息
        """
        messages = [
            m for m in (history or [])
            if (m.get("content") or "").strip() and m.get("role") in ("user", "assistant")
        ]
        messages = messages[-(settings.max_turns * 2):]
        if not messages:
            return np.zeros(self.dim, dtype=np.float32)

        weighted_sum = np.zeros(self.dim, dtype=np.float32)
        latest_idx = len(messages) - 1
        for idx, message in enumerate(messages):
            text = f"{message['role']}：{message['content'].strip()}"
            weight = RECENCY_DECAY ** (latest_idx - idx)
            weighted_sum += weight * self.encode(text)

        norm = float(np.linalg.norm(weighted_sum))
        if norm < 1e-8:
            return np.zeros(self.dim, dtype=np.float32)
        return weighted_sum / norm
