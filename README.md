# 强化学习项目

| 目录 | 内容 | 定位 |
|---|---|---|
| `RLHF_bank_industrial/` | 银行智能客服对话偏好对齐：数据管线 → SFT → 奖励模型 → PPO/GRPO → 评估 → 护栏 → 推理网关 → 监控 | 主力项目 |
| `RL_Industrial/01_02_fundamentals/` | ε-greedy / UCB1 / Thompson、Q-learning / SARSA / MC | 基础算法 + 对比实验 |
| `RL_Industrial/03_deep_rl/` | SB3 统一实验框架 | 实验平台 |
| `RL_Industrial/05_marketing_agent/` | 离线 CQL/DQN 策略选择 + 合规护栏 + FastAPI（`marketing_agent/` 唯一包名） | 方法原型（数据规模有限） |

## 验证状态

| 检查 | 命令 | 结果 |
|---|---|---|
| RLHF lint | `cd RLHF_bank_industrial && ruff check .` | 通过 |
| RLHF 单测 | `cd RLHF_bank_industrial && pytest tests/ -q`（依赖 `requirements-test.txt`） | 57 passed |
| RLHF 数据管线（CPU） | `make_smoke_data → build_dataset → prepare_data → build_evalset` | 已实际跑通 |
| RLHF 依赖解析 | `uv pip compile requirements.txt --python-platform linux` | 可解析 |
| 05 营销 Agent 单测 | `cd RL_Industrial/05_marketing_agent && pytest tests/ -q` | 21 passed |
| 01/02 基础算法单测与对比实验 | `cd RL_Industrial/01_02_fundamentals && pytest tests/ -q` | 9 passed，2 个对比实验可运行 |
| GPU 训练链路（SFT/RM/PPO/GRPO） | `RLHF_bank_industrial/.github/workflows/ci.yml` 的 `smoke-test` job | 需 GPU runner，仓库不含 32B 训练产物 |

## 快速开始

```bash
cd RLHF_bank_industrial
pip install -r requirements-test.txt      # CPU 单测
pytest tests/ -q
ruff check .

# CPU 数据管线（冒烟数据）
python scripts/make_smoke_data.py
python data_pipeline/build_dataset.py
python prepare_data.py
python evaluation/build_evalset.py

# GPU 训练环境
pip install -r requirements.txt
bash scripts/launch_multinode.sh sft_train.py
# 后续步骤见 RLHF_bank_industrial/README.md
```

各子项目细节见各自目录下的 `README.md`。
