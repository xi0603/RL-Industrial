# 训练镜像。32B 模型的 SFT / 奖励模型 / PPO / GRPO 都用这一个镜像。
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git python3.10 python3-pip python3-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-test.txt ./
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 \
    && pip install -r requirements.txt \
    && pip install flash-attn==2.7.4.post1 --no-build-isolation

COPY . .
RUN useradd --create-home appuser
USER appuser
