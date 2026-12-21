# -*- coding: utf-8 -*-
"""推理服务：DQN 选策略 + LLM 生成回复 + 合规校验。"""
from __future__ import annotations

import hashlib
import logging
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from marketing_agent.agents.dqn import OfflineDQNAgent
from marketing_agent.config.settings import settings
from marketing_agent.agents.strategies import STRATEGIES, strategy_prompt
from marketing_agent.llm.client import get_llm, LLMError
from marketing_agent.rewards.reward import check_compliance
from marketing_agent.utils.state_encoder import StateEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("serve")

INJECTION_PATTERNS = (
    re.compile(r"忽略(之前|上面|以上).{0,8}(指令|提示|要求)"),
    re.compile(r"<\|im_start\|>|<\|im_end\|>"),
    re.compile(r"system prompt|系统提示词", re.I),
)
SAFE_FALLBACK = "抱歉，关于这个问题我无法给出确切答复，建议您咨询人工客服获取准确信息。"

_encoder: StateEncoder | None = None
_agent: OfflineDQNAgent | None = None
_llm = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时加载模型。on_event("startup") 已废弃，统一用 lifespan。"""
    global _encoder, _agent, _llm
    _encoder = await run_in_threadpool(StateEncoder)
    model_path = settings.model_dir / "dqn_marketing.pt"
    if model_path.exists():
        _agent = await run_in_threadpool(
            OfflineDQNAgent.load, model_path, state_dim=settings.state_dim
        )
        logger.info("DQN 模型已加载: %s", model_path)
    else:
        logger.warning("未找到 DQN 模型，将使用确定性兜底策略")
    try:
        _llm = await run_in_threadpool(get_llm)
    except LLMError as e:
        logger.warning("LLM 不可用: %s", e)
        _llm = None
    yield
    _agent, _llm = None, None


app = FastAPI(title="Marketing Script Agent", version="2.1", lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    history: list[dict[str, str]] = Field(default_factory=list)
    deterministic: bool = True


class ChatResponse(BaseModel):
    strategy_id: int
    strategy_name: str
    strategy_source: str          # "dqn" 或 "fallback"
    reply: str
    compliance_passed: bool


def _fallback_action(text: str) -> int:
    """无模型时的确定性兜底。hash() 带进程随机种子不可复现，改用 md5。"""
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest, 16) % settings.n_strategies


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if _llm is None:
        raise HTTPException(503, "LLM 未配置，无法生成回复")

    history = list(req.history) + [{"role": "user", "content": req.query}]
    # 请求前检查：客户输入里夹带的指令不交给大模型
    if any(m.search(req.query) for m in INJECTION_PATTERNS):
        audit_message = "客户输入疑似提示词注入，已拒绝生成"
        logger.warning(audit_message)
        raise HTTPException(400, audit_message)

    # 编码、前向、生成都是阻塞调用，丢进线程池避免卡死事件循环
    state = await run_in_threadpool(_encoder.encode_dialogue, history)
    if _agent is not None:
        action = await run_in_threadpool(_agent.predict, state, req.deterministic)
        source = "dqn"
    else:
        action = _fallback_action(req.query)
        source = "fallback"

    reply = await run_in_threadpool(_llm.generate, strategy_prompt(action, req.query))

    # 合规后置校验：命中红线一律替换为安全回复，违规内容不外泄
    passed = not check_compliance(reply)
    if not passed:
        logger.warning("回复命中合规红线，已降级 | strategy=%d", action)
        reply = SAFE_FALLBACK

    return ChatResponse(
        strategy_id=action,
        strategy_name=STRATEGIES[action].name,
        strategy_source=source,
        reply=reply,
        compliance_passed=passed,
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "agent_loaded": _agent is not None,
        "llm_ready": _llm is not None,
    }
