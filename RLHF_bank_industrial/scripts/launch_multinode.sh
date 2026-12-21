#!/usr/bin/env bash
# 多机训练入口。每个节点执行一次，所有节点填同一个 MASTER_ADDR / rdzv_id。
# c10d rendezvous 会自动为各节点分配 rank（torchrun 的 --node_rank 只在 static rendezvous 生效，
# elastic/c10d 模式下不需要也不能依赖它做节点编号）。
#
#   NNODES=4 MASTER_ADDR=10.0.0.1 bash scripts/launch_multinode.sh grpo_train.py
# 单机（调试或扫参）不设 NNODES 即可，默认 1 个节点。
set -euo pipefail

NNODES=${NNODES:-1}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}
MAX_RESTARTS=${MAX_RESTARTS:-3}
SCRIPT=${1:?用法: launch_multinode.sh <训练脚本> [参数...]}; shift

# ── 集合通信调优 ────────────────────────────────────────────
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}       # 有 InfiniBand 时保持 0
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5}
export NCCL_IB_TIMEOUT=23
export NCCL_IB_RETRY_CNT=7
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUM_MACHINES="${NNODES}"

# 弹性模式：单个 worker 进程故障会自动重启；rdzv 主节点故障则整个作业失败
exec torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --max_restarts="${MAX_RESTARTS}" \
  --rdzv_backend=c10d \
  --rdzv_id="${JOB_ID:-bank-rlhf}" \
  --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  "${SCRIPT}" "$@"
