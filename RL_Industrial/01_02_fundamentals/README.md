# 强化学习基础算法（自实现教学库）

## 定位

用统一接口从零实现的经典强化学习算法，用来巩固算法直觉并做对比实验。
实现只依赖 numpy，不依赖任何教程源码。

## 目录

| 文件 | 算法 | 知识点 |
|---|---|---|
| `bandit/mab.py` | ε-greedy / UCB1 / Thompson Sampling | 探索-利用权衡、累计懊悔 |
| `bandit/compare_bandits.py` | 三种老虎机算法的对比实验 | 多种子平均懊悔 ± 标准差、懊悔曲线 |
| `tabular/cliff_env.py` | 4×12 悬崖网格世界 | 回合制环境接口 `reset/step` |
| `tabular/q_learning.py` | Q-learning | off-policy TD 控制 |
| `tabular/sarsa.py` | SARSA | on-policy TD 控制 |
| `tabular/mc.py` | 首次访问蒙特卡洛控制 | 完整回合回报、无 bootstrap |
| `tabular/compare_td.py` | Q-learning vs SARSA 对比实验 | 学习曲线、学到的贪心路径对比 |

## 运行

```bash
pip install numpy pytest matplotlib   # matplotlib 仅画图需要
pytest tests/
python bandit/mab.py
python bandit/compare_bandits.py
python tabular/compare_td.py
```

## 对比实验会看到什么

- **老虎机**（5 臂、1000 步、50 次重复）：Thompson Sampling 的最终累计懊悔通常明显低于
  ε-greedy（本仓库实测约 24 vs 67）；UCB1 在默认探索系数 2.0 下偏保守，可通过
  `UCB(k, exploration=...)` 调整。数值随机器/种子会略有波动，脚本会打印当前均值 ± 标准差。
- **悬崖世界**（500 回合 × 10 个种子）：Q-learning 学到贴着悬崖边缘的最短路径
  （`↑→→→→→→→→→→→↓`），SARSA 因为把 ε-greedy 探索的跌崖风险算进目标值，
  学到的是绕远但更安全的路径（最后 50 回合平均回报更高，约 -30 vs -44）。
  这正是 on-policy 与 off-policy 差异的直观体现。
