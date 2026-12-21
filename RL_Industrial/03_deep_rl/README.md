# 深度强化学习实验框架

## 原版问题

原 03 目录的 5 个文件（DQN/A2C/PPO/REINFORCE/Actor-Critic）都是脚本式 demo：

- 训练、画图、超参全混在顶层代码里，一运行就训+画图
- 无随机种子 → 结果不可复现
- 无 checkpoint、无评估回调
- 无统一配置 → 每个算法改一次代码
- 无多 seed 统计 → 单次结果说明不了问题

## 改造内容

| 模块 | 作用 |
|---|---|
| `configs/base.py` | 统一配置 dataclass + YAML 覆盖 |
| `configs/presets.py` | CartPole / LunarLander 预设超参 |
| `experiments/trainer.py` | 统一训练器：封装 SB3，加种子/评估/checkpoint/监控 |
| `experiments/run_experiment.py` | 实验入口：多 seed 自动跑 + 汇总 |
| `utils/plot.py` | 学习曲线：多 seed 均值 ± 标准差 |

## 运行

```bash
pip install -r requirements.txt
python -m experiments.run_experiment --preset cart --algo PPO --seeds 3
# 直接运行脚本也可以：python experiments/run_experiment.py --preset cart --algo PPO --seeds 3
python -m experiments.run_experiment --preset lunar --algo DQN --seeds 3
```

## REINFORCE / Actor-Critic 手写版

这两个是手写实现，保留在 `algorithms/` 目录作为教学参考。
生产训练统一用 `experiments/` 框架（SB3 成熟实现）。
