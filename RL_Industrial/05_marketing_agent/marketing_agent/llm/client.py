# -*- coding: utf-8 -*-
"""LLM 客户端：带重试、超时、结构化输出、可切换 provider。"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod

from marketing_agent.config.settings import settings


class LLMError(Exception):
    pass


class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        ...


class DashScopeLLM(BaseLLM):
    def __init__(self):
        import dashscope
        if not settings.dashscope_api_key:
            raise LLMError("DASHSCOPE_API_KEY / dashscope_api_key 未配置")
        dashscope.api_key = settings.dashscope_api_key
        self.client = dashscope

    def generate(self, prompt: str) -> str:
        from dashscope import Generation
        last_err = None
        for attempt in range(settings.llm_max_retries):
            try:
                resp = Generation.call(
                    model=settings.llm_model,
                    prompt=prompt,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                    timeout=settings.llm_timeout,
                )
                if resp.status_code == 200:
                    return resp.output.text
                last_err = LLMError(f"LLM 返回 {resp.status_code}: {resp.message}")
            except Exception as e:
                last_err = e
            if attempt < settings.llm_max_retries - 1:
                time.sleep(2 ** attempt)  # 同步函数里必须用 time.sleep，asyncio.sleep 不会生效
        raise LLMError(f"LLM 调用失败（重试 {settings.llm_max_retries} 次）: {last_err}")


class MockLLM(BaseLLM):
    """离线测试用的假 LLM，返回可预测输出。"""
    def generate(self, prompt: str) -> str:
        return "（测试回复）根据您的需求，我们为您提供合适的方案，请问还有什么可以帮您？"


class OpenAICompatibleLLM(BaseLLM):
    """任何 OpenAI 兼容接口：云厂商或本地部署的推理服务。"""

    def __init__(self, base_url: str, api_key: str):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key,
                             timeout=settings.llm_timeout, max_retries=settings.llm_max_retries)

    def generate(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        return resp.choices[0].message.content


def get_llm() -> BaseLLM:
    if settings.llm_provider == "dashscope":
        return DashScopeLLM()
    if settings.llm_provider == "openai":
        from marketing_agent.config.settings import settings as s
        return OpenAICompatibleLLM(s.llm_base_url, s.llm_api_key)
    if settings.llm_provider == "mock":
        return MockLLM()
    raise LLMError(f"不支持的 provider: {settings.llm_provider}")
