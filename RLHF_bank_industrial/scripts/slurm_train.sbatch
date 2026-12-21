#!/bin/bash
# Slurm 作业脚本：4 节点 x 8 卡。
#   提交：sbatch scripts/slurm_train.sbatch grpo_train.py
#SBATCH --job-name=bank-rlhf
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
SCRIPT=${1:?用法: sbatch slurm_train.sbatch <训练脚本>}; shift

# 第一个节点作为通信主节点
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export NNODES=$SLURM_NNODES
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_HCA=mlx5
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

# 每个节点一个任务，所有节点都连接到 MASTER_ADDR，由 c10d rendezvous 自动分配节点 rank
srun --ntasks-per-node=1 --export=ALL bash scripts/launch_multinode.sh "$SCRIPT" "$@"
