#!/usr/bin/env bash
# 实验矩阵：网格搜索 KL 系数与每组采样数。每组一个独立输出目录。
# 单节点即可运行；多节点时把 NNODES / MASTER_ADDR / NODE_RANK 传给启动脚本。
# 跑完后用 compare_experiments.py 汇总，它会自动发现 outputs/ 下的全部实验。
set -euo pipefail

for BETA in 0.0 0.04 0.10; do
  for G in 4 8; do
    OUT="outputs/grpo_beta${BETA}_g${G}"
    echo "=== GRPO beta=${BETA} generations=${G} -> ${OUT} ==="
    bash scripts/launch_multinode.sh grpo_train.py --beta "${BETA}" --generations "${G}" --output-dir "${OUT}"
  done
done

python compare_experiments.py
