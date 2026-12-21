# 强化学习项目合集

四个子项目按定位划分：

| 目录 | 内容 | 定位 | 当前验证状态 |
|---|---|---|---|
| `01_02_fundamentals/` | ε-greedy / UCB1 / Thompson、Q-learning / SARSA / MC（自实现） | 基础算法 + 对比实验 | 单测通过（9 项），两个对比实验可运行 |
| `03_deep_rl/` | SB3 统一实验框架（配置驱动、多 seed、评估、checkpoint） | 实验平台 | 导入路径与预配置已验证；完整训练需装 SB3 |
| `../RLHF_bank_industrial/` | SFT + 奖励模型 + PPO/GRPO + 评估 + 护栏 + 网关 | 主力项目 | CPU 侧 57 项单测通过；GPU 链路见其 CI 冒烟 job |
| `05_marketing_agent/` | 离线 CQL/DQN 策略选择 + 合规护栏 + FastAPI | 方法原型 | 单测通过（21 项，含打包导入安全测试）；数据规模有限，见其 README |

## 01/02 基础算法

用统一接口从零实现的经典算法（只依赖 numpy）：ε-greedy / UCB1 / Thompson Sampling、
Q-learning（off-policy）、SARSA（on-policy）、首次访问蒙特卡洛；自带 4×12 悬崖网格世界。
附两个多种子对比实验：

- `bandit/compare_bandits.py`：三种老虎机算法的累计懊悔（均值 ± 标准差）+ 懊悔曲线
- `tabular/compare_td.py`：Q-learning 贴着悬崖走 / SARSA 绕远求稳的学习曲线与贪心路径对比

```bash
cd 01_02_fundamentals
pip install numpy pytest matplotlib
pytest tests/
python bandit/mab.py
python bandit/compare_bandits.py
python tabular/compare_td.py
```

## 03 深度强化学习实验框架

把 DQN / A2C / PPO 的脚本式 demo 收编进统一实验框架：

- `configs/base.py`：`ExperimentConfig` dataclass + YAML 覆盖
- `configs/presets.py`：CartPole / LunarLander 预设
- `experiments/trainer.py`：统一训练器（种子、EvalCallback、checkpoint、奖励记录）
- `experiments/run_experiment.py`：多 seed 自动跑 + 均值/标准差汇总 + 学习曲线
- `algorithms/`：REINFORCE / Actor-Critic 手写参考实现（教学用）

```bash
cd 03_deep_rl
pip install -r requirements.txt
python -m experiments.run_experiment --preset cart --algo PPO --seeds 3
# 或 python experiments/run_experiment.py --preset cart --algo PPO --seeds 3
python -m experiments.run_experiment --preset lunar --algo DQN --seeds 3
```

## 05 营销话术策略 Agent（方法原型）

离线数据 → 真实语义状态编码 → CQL/Double DQN → 策略选择 → LLM 生成 → 合规后置校验。

- `marketing_agent/utils/state_encoder.py`：`encode_dialogue()` 把最近 N 轮对话按时间指数加权编码成 1024 维语义状态
- 所有子模块统一放在唯一包名 `marketing_agent/` 下（每个子目录都有 `__init__.py`），避免 `config` / `utils` / `environment` 等通用名被环境里的同名模块遮蔽
- `marketing_agent/utils/data.py`：数据校验、按整段对话切分留出集、中间轮 `done=False` 的 transition 构造
- `marketing_agent/rewards/reward.py`：任务分 / 合规惩罚 / 长度 / 重复 的可解释奖励分解
- `marketing_agent/agents/dqn.py`：离线 DQN（Double + Huber + 软更新 + CQL 正则）
- `serve.py`：FastAPI 推理 + 合规后置降级

```bash
cd 05_marketing_agent
pip install torch sentence-transformers fastapi pydantic-settings dashscope openai pytest
pytest tests/
python train.py --data data/dialogue_logs.jsonl
python serve.py
```

**定位说明**：仓库自带数据只有 48 段对话 / 115 条 transition（22 条唯一回复模板），
足以验证链路与算法实现，不足以支撑泛化结论；该子项目按方法原型维护，不要当作生产系统。

## 测试总览

| 子项目 | 命令 | 结果 |
|---|---|---|
| 01/02 | `cd 01_02_fundamentals && pytest tests/ -q` | 9 passed |
| 05 | `cd 05_marketing_agent && pytest tests/ -q` | 21 passed |
| RLHF | `cd ../RLHF_bank_industrial && pytest tests/ -q` | 57 passed |
