# -*- coding: utf-8 -*-
"""状态编码器测试：验证对话级编码的维度、归一化与时间加权，不加载真实 BGE-M3。"""
import threading

import numpy as np

from marketing_agent.config.settings import settings
from marketing_agent.utils.state_encoder import StateEncoder


class _StubEncoder(StateEncoder):
    """绕过单例与模型加载，用确定性向量替换真实 embedding。"""

    def __new__(cls):
        obj = object.__new__(cls)
        obj.dim = 2
        obj._cache = {}
        obj._cache_lock = threading.Lock()
        obj._initialized = True
        return obj

    def encode(self, text: str) -> np.ndarray:
        if "旧" in text:
            return np.array([1.0, 0.0], dtype=np.float32)
        if "新" in text:
            return np.array([0.0, 1.0], dtype=np.float32)
        return np.array([1.0, 1.0], dtype=np.float32) / np.sqrt(2)


def test_存在对话级编码方法():
    assert callable(getattr(StateEncoder, "encode_dialogue", None))


def test_空历史返回零向量():
    vec = _StubEncoder().encode_dialogue([])
    assert vec.shape == (2,)
    assert np.allclose(vec, 0.0)


def test_状态向量已归一化且越近权重越大():
    history = [
        {"role": "user", "content": "旧问题"},
        {"role": "user", "content": "新问题"},
        {"role": "assistant", "content": "新回答"},
    ]
    vec = _StubEncoder().encode_dialogue(history)
    assert vec.shape == (2,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
    # 最新两条是"新"，指数加权后应更靠近 [0, 1]
    assert vec[1] > vec[0]


def test_只保留最近_maxturns_轮(monkeypatch):
    monkeypatch.setattr(settings, "max_turns", 1)
    history = [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
        {"role": "user", "content": "新问题"},
        {"role": "assistant", "content": "新回答"},
    ]
    vec = _StubEncoder().encode_dialogue(history)
    # 截断后只剩两条"新"消息，向量应等于 [0, 1]
    assert np.allclose(vec, [0.0, 1.0], atol=1e-5)


def test_忽略空内容消息():
    history = [{"role": "user", "content": "  "}, {"role": "assistant", "content": "新回答"}]
    vec = _StubEncoder().encode_dialogue(history)
    assert np.allclose(vec, [0.0, 1.0], atol=1e-5)
