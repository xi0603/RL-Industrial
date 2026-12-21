"""
可观测性：结构化日志、链路追踪、指标。

- structlog：JSON 日志，每条带 trace_id，方便日志平台按请求聚合
- OpenTelemetry：把一次请求跨服务的数据中心 trace_id 上报给采集器
- Prometheus：请求量、时延、拦截数等指标，供 Grafana 看板与告警
"""
from __future__ import annotations

import logging
import os
import sys
from contextvars import ContextVar

import structlog
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Gauge, Histogram

trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")

REQUESTS = Counter(
    "bank_gateway_requests_total", "网关请求数", ["route", "status"]
)
LATENCY = Histogram(
    "bank_gateway_latency_seconds", "网关请求时延（秒）", ["route"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
)
GUARD_REJECTS = Counter(
    "bank_guard_rejects_total", "护栏拦截数", ["layer"]
)
TOKENS = Counter("bank_tokens_total", "token 用量", ["direction"])
FIRST_TOKEN_LATENCY = Histogram(
    "bank_gateway_first_token_seconds", "首字时延（秒）",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)
DRIFT_PSI = Gauge("bank_drift_psi", "线上分布相对训练分布的 PSI", ["feature"])


def configure_observability(service_name: str, otel_endpoint: str, level=logging.INFO):
    """初始化追踪与结构化日志，返回 logger。

    OTEL_SDK_DISABLED=true 时不注册 OTLP 导出器（本地测试 / 无采集器环境用），
    日志与 Prometheus 指标仍然正常工作。
    """
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    disabled = os.environ.get("OTEL_SDK_DISABLED", "false").lower() == "true"
    if otel_endpoint and not disabled:
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=otel_endpoint, insecure=True))
        )
    trace.set_tracer_provider(provider)

    def add_trace_id(logger, method_name, event_dict):
        event_dict["trace_id"] = trace_id_var.get()
        return event_dict

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            add_trace_id,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(sys.stdout),
        cache_logger_on_first_use=True,
    )
    return structlog.get_logger(service_name)

