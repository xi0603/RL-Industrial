# 营销话术助手（离线 RL 原型）

## 定位

用历史标注对话学习"什么状态该用什么策略"的离线 RL 方法原型。
仓库自带数据只有 48 段对话、115 条 transition、22 条唯一回复模板——可以验证链路和算法实现，
**不足以支撑泛化结论**，按原型维护，不要当作生产系统。

## 原版问题诊断

| 缺陷 | 原代码 | 后果 |
|---|---|---|
| 状态是假数据 | `reset()` 返回全零，`step()` 返回 dummy，`_reset_state()` 返回随机向量 | DQN 学的是噪声，与真实对话无关 |
| 状态编码器与 RL 脱节 | `state_utils.build_state()` 写了真实编码，但环境完全没调用 | 编码模块形同虚设 |
| hack SB3 私有方法 | 重写 `_setup_learn` 绕过环境 | 脆弱、版本敏感、不可控 |
| 奖励是随手打分 | 人工直接给分，无合规约束 | 可能学到违规话术（如"保证收益"） |
| 无数据校验 | 直接读 JSON，坏数据混入 | 训练不稳定 |
| 无种子/无评估 | 结果不可复现 | 没法对比实验 |

## 架构

```
标注数据 → 校验 → 真实语义状态编码 → 离线 DQN(CQL/Double/Huber) → 策略选择
                                                                  ↓
                                             LLM 生成 + 合规校验 + 降级兜底
```

### 关键改造点

1. **真实状态**：`StateEncoder.encode_dialogue()` 把最近 N 轮对话编码成 1024 维语义向量（BGE-M3），
   按时间指数加权（越近权重越大）、L2 归一化；空历史返回零向量，不编造信息。
2. **干净 DQN**：PyTorch 手写离线 DQN，不用 hack SB3 私有方法。
   - Double DQN 抑制 Q 值过高估计
   - Huber loss 比 MSE 抗异常值
   - 软更新 target network（τ=0.005）
   - CQL（Conservative Q-Learning）正则项，抑制离线场景下对数据外动作的高估
   - 固定种子可复现、加载 checkpoint 用 `weights_only=True`
3. **可解释奖励**：`RewardBreakdown` 拆解任务分/合规分/长度分/重复分，
   合规红线（"保证收益"等）硬性大负分，压过任何任务分。
4. **合规兜底**：推理时若 LLM 输出违规内容，降级为安全通用回复，绝不外泄。
5. **数据校验**：每条 transition 校验 schema、分数范围、动作越界；留出集按整段对话切分，防止泄漏。
6. **可观测**：FastAPI 服务 + 健康检查（lifespan 加载模型）。

## 为什么用 DQN 而不是规则/LLM 直接选策略？

> 规则写死：10 种策略的适用场景无法穷举，客户表达千变万化。
> LLM 直接选：每次都要调 LLM 判断策略，延迟高、成本高、输出不稳定。
> DQN 的价值：从历史标注中**学到"什么状态该用什么策略"的映射**，
> 推理时一次前向传播（微秒级）即可决策。Off-policy（DQN/CQL）尤其适合——
> 历史标注数据可以反复复用，不需要重新与环境交互。

## 数据格式（多轮对话）

```json
{"turns": [
  {"role": "user", "content": "客户提问"},
  {"role": "assistant", "content": "客服回复", "action": 3, "human_score": 4.0},
  {"role": "user", "content": "客户追问"},
  {"role": "assistant", "content": "客服回复", "action": 7, "human_score": 5.0}
]}
```

每个 assistant 轮次产出一条 transition：`state` 是开口前的上下文，`next_state` 是回复加入后的上下文，
`done` 在最后一个客服轮次为 True（即使对话后面还有客户发言）。其余客服轮次 `done=False`，Bellman 目标 `r + γ·Q(s')` 才有真正的多步含义。

**如果所有 transition 都是 `done=True`，DQN 会退化成对奖励的有监督回归。** 单轮选策略本质上是
contextual bandit 问题，严格说更适合 bandit 算法；只有多轮对话才是真正的序列决策，用 DQN 才说得通。
训练脚本在全部 `done=True` 时会打印警告。

## 运行

```bash
pip install torch sentence-transformers fastapi pydantic-settings dashscope openai pytest
python train.py --data data/dialogue_logs.jsonl --timesteps 5000
python serve.py   # uvicorn serve:app
pytest tests/
```

## 文件结构

所有子模块统一放在唯一包名 `marketing_agent` 下（每个子目录都有 `__init__.py`），
避免 `config` / `utils` / `environment` 这类通用顶层名被环境里的同名模块遮蔽：

- `marketing_agent/config/settings.py` 配置中心
- `marketing_agent/utils/state_encoder.py` 对话级语义状态编码（`encode` / `encode_dialogue`）
- `marketing_agent/utils/data.py` 数据校验与 transition 构造
- `marketing_agent/rewards/reward.py` 可解释奖励 + 合规红线
- `marketing_agent/agents/strategies.py` 策略定义
- `marketing_agent/agents/dqn.py` 离线 DQN（Double + Huber + CQL）
- `marketing_agent/llm/client.py` LLM 客户端（重试/超时/可切换 provider）
- `train.py` 训练入口
- `serve.py` FastAPI 推理服务
- `tests/` 单元测试（含状态编码器与打包导入安全测试）

## 部署要求

状态编码器使用 BGE-M3（1024 维）。推理时编码、策略网络前向、大模型生成都是阻塞调用，统一放入线程池执行。
