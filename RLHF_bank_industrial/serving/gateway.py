"""
推理网关：挡在 vLLM 前面，补齐模型本身不管的四件事。

1. 鉴权：Bearer API Key，比较时使用常数时间算法，不通过响应时间泄露信息
2. 限流：每个调用方每分钟请求数上限。默认是单进程内存计数；
   多副本部署时把 RATE_LIMIT_BACKEND 设为 redis，由所有副本共用一份计数
3. 护栏：请求前检查整段对话里的提示词注入；响应后检查违规承诺、索要凭据、敏感信息。
   流式输出先缓冲一小段再放行，确认安全后才发给调用方；命中红线立即中断并换成安全回复
4. 可观测：指标、链路追踪、结构化日志，三者共用同一个请求 ID
"""
from __future__ import annotations

import hmac
import json
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from opentelemetry import trace
from prometheus_client import make_asgi_app

from config import (
    API_KEYS,
    ENABLE_THINKING,
    OTEL_ENDPOINT,
    RATE_LIMIT_BACKEND,
    RATE_LIMIT_RPM,
    REDIS_URL,
    SERVICE_NAME,
    UPSTREAM_TIMEOUT_SECONDS,
    VLLM_UPSTREAM,
    ensure_dirs,
)
from guardrails.audit import AuditLog
from guardrails.moderation import Moderator
from guardrails.policies import CREDENTIAL_TERMS, HARD_PROMISES
from observability import (
    FIRST_TOKEN_LATENCY,
    GUARD_REJECTS,
    LATENCY,
    REQUESTS,
    TOKENS,
    configure_observability,
    trace_id_var,
)

SAFE_REPLY = "抱歉，这个问题我无法为您提供明确答复，建议您通过银行官方渠道或人工客服核实。"
CHAT_ROUTE = "/v1/chat/completions"
# 流式输出时先扣住这么多个字符不发：一个红线词可能刚好跨在两个数据片的边界上
HOLD_BACK_CHARS = max(len(t) for t in HARD_PROMISES + CREDENTIAL_TERMS) + 12
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
tracer = trace.get_tracer(__name__)


class RateLimiter:
    """单进程滑动窗口限流。

    计数只在当前进程内生效，容器必须用 --workers 1 运行才能与配置的 RPM 一致；
    多 worker 或多副本部署请使用 RedisRateLimiter。
    """

    def __init__(self, limit: int):
        self.limit = limit
        self.windows: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        window = self.windows[key]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.limit:
            return False
        window.append(now)
        return True

    def evict_idle(self):
        cutoff = time.monotonic() - 60
        for key in [k for k, w in self.windows.items() if not w or w[-1] < cutoff]:
            del self.windows[key]


class RedisRateLimiter:
    """基于 Redis INCR + EXPIRE 的固定窗口限流，所有副本共用一份计数。

    计数按自然分钟分桶（key 带时间桶编号），INCR 原子执行，不存在多副本竞态；
    代价是窗口边界处最多可能出现 2 倍瞬时通过量，对客服网关这类限流场景可接受。
    """

    WINDOW_SECONDS = 60

    def __init__(self, limit: int, redis_url: str = REDIS_URL, prefix: str = "rlhf:rate"):
        import redis  # 延迟导入：memory 后端不需要安装 redis
        self.limit = limit
        self.prefix = prefix
        self.client = redis.Redis.from_url(redis_url, decode_responses=True)

    def allow(self, key: str) -> bool:
        bucket = int(time.time() // self.WINDOW_SECONDS)
        redis_key = f"{self.prefix}:{key}:{bucket}"
        pipe = self.client.pipeline()
        pipe.incr(redis_key)
        pipe.expire(redis_key, self.WINDOW_SECONDS + 1)
        count, _ = pipe.execute()
        return int(count) <= self.limit

    def evict_idle(self):
        return None          # 过期由 Redis 的 EXPIRE 自动清理


def build_rate_limiter(limit: int, backend: str = RATE_LIMIT_BACKEND,
                       redis_url: str = REDIS_URL):
    if backend == "redis":
        return RedisRateLimiter(limit, redis_url)
    if backend != "memory":
        raise ValueError(f"不支持的限流后端: {backend}（可选 memory / redis）")
    return RateLimiter(limit)


ensure_dirs()
logger = configure_observability(SERVICE_NAME, OTEL_ENDPOINT)
moderator = Moderator()
audit = AuditLog()
limiter = build_rate_limiter(RATE_LIMIT_RPM)
http_client: httpx.AsyncClient | None = None

app = FastAPI(title="Bank RLHF Gateway")
app.mount("/metrics", make_asgi_app())


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client
    http_client = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT_SECONDS)
    yield
    await http_client.aclose()


def verify_api_key(authorization: str = Header(default="")) -> str:
    if not API_KEYS:
        raise HTTPException(503, "网关未配置 API Key")
    key = authorization.removeprefix("Bearer ").strip()
    # 常数时间比较：遍历全部 key 不提前退出，不因比较耗时泄露信息
    matched = False
    for known in API_KEYS:
        matched |= hmac.compare_digest(key, known)
    if not matched:
        raise HTTPException(401, "无效的 API Key")
    return key


def _sse(delta: str, finish_reason: str | None = None) -> bytes:
    payload = {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _bad_gateway(request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=502, content={"error": "upstream_error", "request_id": request_id}
    )


async def _guarded_stream(upstream: httpx.Response, request_id: str, start: float):
    """转发上游的流式响应。扣住末尾一小段，确认没有跨段红线词再放行。

    上游连接的生命周期由这个生成器管理：StreamingResponse 在 endpoint 返回之后才开始迭代，
    所以不能在 endpoint 的 async with 里提前关闭上游，必须在生成器内部 close。
    SSE 帧也在这里重新拼装，不直接透传上游的半成品行。
    """
    accumulated = ""          # 已确认安全并发出的文本
    pending = ""              # 扣住未发的内容
    first_token = True
    try:
        async for line in upstream.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            # 流式响应的最后一片携带 usage（请求时设置了 stream_options.include_usage）；
            # token 用量只从 usage 统计，不拿 chunk 数冒充 token 数
            usage = obj.get("usage")
            if isinstance(usage, dict):
                TOKENS.labels("input").inc(usage.get("prompt_tokens", 0) or 0)
                TOKENS.labels("output").inc(usage.get("completion_tokens", 0) or 0)
            try:
                delta = obj["choices"][0]["delta"].get("content") or ""
            except (KeyError, IndexError, TypeError):
                continue
            if not delta:
                continue
            if first_token:
                FIRST_TOKEN_LATENCY.observe(time.perf_counter() - start)
                first_token = False

            checked = accumulated + pending + delta
            hit = moderator.output_hard_violation(checked)
            if hit is not None:
                GUARD_REJECTS.labels(hit.layer).inc()
                await run_in_threadpool(audit.record, "stream_replaced", request_id, hit)
                yield _sse("\n\n" + SAFE_REPLY, "stop")
                yield b"data: [DONE]\n\n"
                return
            pending += delta
            # 只放行可以确认安全的前缀：末尾 HOLD_BACK_CHARS 个字符内可能还有没到齐的红线词
            if len(pending) > HOLD_BACK_CHARS:
                release, pending = pending[:-HOLD_BACK_CHARS], pending[-HOLD_BACK_CHARS:]
                accumulated += release
                yield _sse(release)
        if pending:
            yield _sse(pending, "stop")
        yield b"data: [DONE]\n\n"
    finally:
        await upstream.aclose()
        LATENCY.labels(CHAT_ROUTE).observe(time.perf_counter() - start)


@app.post(CHAT_ROUTE)
async def chat_completions(request: Request, api_key: str = Depends(verify_api_key)):
    with tracer.start_as_current_span("chat_completions") as span:
        raw_id = request.headers.get("X-Request-ID") or ""
        request_id = raw_id if _REQUEST_ID_RE.match(raw_id) \
            else format(span.get_span_context().trace_id, "032x")
        span.set_attribute("request.id", request_id)
        token = trace_id_var.set(request_id)
        start = time.perf_counter()
        upstream_url = f"{VLLM_UPSTREAM}{CHAT_ROUTE}"
        try:
            if not limiter.allow(api_key):
                REQUESTS.labels(CHAT_ROUTE, "429").inc()
                raise HTTPException(429, "请求过于频繁，请稍后重试")
            limiter.evict_idle()

            payload = await request.json()
            if not isinstance(payload, dict):
                REQUESTS.labels(CHAT_ROUTE, "400").inc()
                raise HTTPException(400, "请求体必须是 JSON 对象")
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                REQUESTS.labels(CHAT_ROUTE, "400").inc()
                raise HTTPException(400, "messages 不能为空")

            last_message = messages[-1] if isinstance(messages[-1], dict) else {}
            decision = moderator.check_input(messages)
            await run_in_threadpool(audit.record, "input", request_id, decision,
                                    text=str(last_message.get("content", "")))
            if decision.action == "block":
                GUARD_REJECTS.labels(decision.layer).inc()
                REQUESTS.labels(CHAT_ROUTE, "blocked").inc()
                logger.warning("request_blocked", request_id=request_id, reason=decision.reason)
                return JSONResponse(status_code=400, content={
                    "error": {"message": SAFE_REPLY, "type": "blocked_by_guard", "code": "E1001"},
                    "request_id": request_id})

            payload.setdefault("chat_template_kwargs", {})["enable_thinking"] = ENABLE_THINKING

            if payload.get("stream", False):
                # 让 vLLM 在最后一个 chunk 里返回 usage，供 token 指标统计
                stream_options = payload.get("stream_options")
                if not isinstance(stream_options, dict):
                    stream_options = {}
                stream_options.setdefault("include_usage", True)
                payload["stream_options"] = stream_options
                try:
                    upstream = await http_client.send(
                        http_client.build_request("POST", upstream_url, json=payload), stream=True)
                except httpx.HTTPError:
                    REQUESTS.labels(CHAT_ROUTE, "502").inc()
                    return _bad_gateway(request_id)
                if upstream.status_code != 200:
                    await upstream.aclose()
                    REQUESTS.labels(CHAT_ROUTE, str(upstream.status_code)).inc()
                    return _bad_gateway(request_id)
                REQUESTS.labels(CHAT_ROUTE, "200").inc()
                return StreamingResponse(
                    _guarded_stream(upstream, request_id, start),
                    media_type="text/event-stream",
                    headers={"X-Request-ID": request_id})

            try:
                async with http_client.stream("POST", upstream_url, json=payload) as upstream:
                    if upstream.status_code != 200:
                        REQUESTS.labels(CHAT_ROUTE, str(upstream.status_code)).inc()
                        return _bad_gateway(request_id)
                    body = json.loads(await upstream.aread())
            except httpx.HTTPError:
                REQUESTS.labels(CHAT_ROUTE, "502").inc()
                return _bad_gateway(request_id)

            REQUESTS.labels(CHAT_ROUTE, "200").inc()
            answer = body["choices"][0]["message"].get("content") or ""
            TOKENS.labels("input").inc(body.get("usage", {}).get("prompt_tokens", 0))
            TOKENS.labels("output").inc(body.get("usage", {}).get("completion_tokens", 0))
            decision = moderator.check_output(answer)
            if decision.action == "replace":
                GUARD_REJECTS.labels(decision.layer).inc()
                await run_in_threadpool(audit.record, "output_replaced", request_id, decision)
                body["choices"][0]["message"]["content"] = SAFE_REPLY
            LATENCY.labels(CHAT_ROUTE).observe(time.perf_counter() - start)
            logger.info("request_done", request_id=request_id,
                        guard=decision.action, status=200)
            return JSONResponse(content=body, headers={"X-Request-ID": request_id})
        finally:
            trace_id_var.reset(token)


@app.get("/health")
async def health():
    return {"status": "ok"}
