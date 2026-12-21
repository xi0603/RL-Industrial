# 推理网关镜像：只含网关进程需要的依赖（vLLM 服务由 K8s 单独部署）。
FROM python:3.10-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-gateway.txt .
RUN pip install -r requirements-gateway.txt \
    && useradd --create-home --uid 10000 appuser

COPY config.py observability.py ./
COPY guardrails ./guardrails
COPY serving/gateway.py ./gateway.py
# 日志目录交给 k8s 挂载的 emptyDir（根文件系统只读）
RUN mkdir -p /app/logs

USER appuser
EXPOSE 8000
# 单 worker：默认内存限流器按进程计数，--workers>1 会让有效 RPM 放大 N 倍。
# 需要更高吞吐时用多副本 + RATE_LIMIT_BACKEND=redis 水平扩容（k8s manifest 已配置 Redis 后端）。
CMD ["uvicorn", "gateway:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
