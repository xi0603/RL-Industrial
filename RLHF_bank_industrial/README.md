# 银行智能客服对话偏好对齐系统

面向银行客服场景，用 RLHF 对大模型做偏好对齐。覆盖数据、训练、评估、服务、监控的全链路。

> 项目定位：**全链路原型**（工程骨架按生产标准组织）。CPU 侧的数据管线、单元/集成测试、网关均已验证；
> GPU 训练脚本以 CI 的 GPU 冒烟 job 为验收路径，仓库不附带真实业务数据与 32B 训练产物。

## 当前验证状态

| 范围 | 状态 | 说明 |
|---|---|---|
| 依赖解析 | 已验证 | `requirements.txt` 在 Linux 下可完整解析（vllm 0.8.5 + opentelemetry 1.26.0）；CI 与运行基线 Python 3.10，`pyproject` 要求 >=3.10 |
| 代码规范 | 已验证 | `ruff check .` 通过 |
| CPU 单元/集成测试 | 已验证 | `pytest tests/ -q` 共 57 项通过：数据管线、留出集隔离、统计检验、护栏、网关流式/鉴权/限流（含 Redis 后端）、指标报告汇总 |
| 数据管线（CPU） | 已验证 | 冒烟数据 → 清洗 → SFT/偏好对/训练 prompt/评测 prompt 池 → 评测集，全部命令可直接运行 |
| GPU 训练链路 | 需 GPU 环境 | `ci.yml` 的 `smoke-test` job 在 GPU runner 上用小模型（Qwen3-0.6B）跑通全链路，并上传 `logs/smoke_report.md`（SFT loss / RM 准确率与 margin / GRPO 指标 / 评审胜率与置信区间） |

## 整体架构

```
数据管线          训练                      评估                上线
─────────        ─────────────────        ──────────          ──────────────
脱敏             SFT（LoRA）              留出评测集分层抽样   vLLM 推理服务
质量门禁    →    奖励模型            →    LLM 评审（去偏）  →  推理网关
去重             PPO / GRPO               聚类 bootstrap      护栏
标注一致性       多机训练                  置换检验 + Holm     审计日志
                                                           漂移监控
```

## 技术选型

| 环节 | 选型 | 原因 |
|---|---|---|
| 底座模型 | Qwen3-32B | 中文业务场景需要足够强的底座；关闭思考模式降低首字延迟 |
| 微调方式 | LoRA（r=32） | 只训练少量参数，适配器可按业务线切换 |
| 分布式训练 | DeepSpeed ZeRO-3 + torchrun | 参数、梯度、优化器状态分片到多张卡；c10d rendezvous 支持 worker 故障重启 |
| 对齐算法 | PPO 与 GRPO | 两者都实现，用同一套评估比较，由数据决定选哪个 |
| 采样 | GRPO 由 vLLM 承担 | 采样与训练解耦，训练卡不被生成占用 |
| 奖励模型 | 独立部署为打分服务 | 与主模型同规模的奖励模型放进每个训练进程会占满显存 |
| 评估 | LLM 评审 + cluster bootstrap + 置换检验 + Holm 校正 | 人工评分不可复现；同题多条样本相关，必须按题重采样 |
| 护栏 | 规则层 + 分类模型 | 规则层确定性兜底，模型层补语义盲区 |
| 可观测 | structlog + OpenTelemetry + Prometheus | 日志、链路、指标共用同一个请求 ID |

## 模块说明

| 模块 | 文件 | 做什么 |
|---|---|---|
| 配置 | `config.py` | 超参、路径、模型名；主机地址和密钥可由环境变量覆盖 |
| Prompt 口径 | `prompting.py` | system prompt 与 ChatML 构造的唯一来源，训练/评测共用 |
| 数据管线 | `data_pipeline/build_dataset.py` | 脱敏、质量门禁、近似去重（MinHash+LSH）、标注一致性、数据卡 |
| 训练样本 | `prepare_data.py` | 按问题切分训练/留出集，构造 SFT、偏好对、训练 prompt、评测 prompt 池 |
| SFT | `sft_train.py`、`merge_lora.py` | 只对客服回答计算损失；训练后把适配器合并进底座 |
| 奖励模型 | `reward_model_train.py`、`serving/rm_server.py` | 成对排序损失；质量报告（准确率 + chosen/rejected 平均分差）；独立打分服务 |
| 奖励塑形 | `reward_shaping.py` | 奖励模型分数之外叠加合规、长度、重复的规则惩罚 |
| 对齐训练 | `ppo_train.py`、`grpo_train.py` | 多轮训练、按步保存、断点恢复 |
| 评估 | `evaluate.py`、`evaluation/` | 留出评测集构建、评审模型（磁盘缓存+重试）、置信区间与 p 值 |
| 实验对比 | `compare_experiments.py` | 自动发现 `outputs/` 下的实验并统一比较、给出统计结论 |
| 模型加载 | `model_utils.py` | 底座、适配器、奖励模型（合并后展开为完整分类模型）的统一加载入口 |
| 护栏 | `guardrails/` | 规则口径、敏感信息识别、提示词注入拦截、内容审核、审计 |
| 推理服务 | `serving/gateway.py` | 鉴权、限流、流式转发、护栏、指标 |
| 训练编排 | `deepspeed/`、`scripts/` | 多机启动、Slurm 作业、实验矩阵、冒烟数据 |
| 模型管理 | `model_registry.py` | 训练完成后登记数据哈希、配置哈希、代码版本，按别名晋级 |
| 依赖清单 | `requirements.txt` / `requirements-test.txt` / `requirements-gateway.txt` | 训练镜像 / CPU 单测 / 网关镜像（不含 torch、transformers）三套最小依赖 |
| 监控 | `monitoring/drift.py` | PSI 漂移检测，超过阈值告警 |
| 可观测 | `observability.py` | 结构化日志、链路追踪、指标 |
| 指标与报告 | `run_metrics.py`、`scripts/build_smoke_report.py` | 各阶段指标落盘 `logs/*_metrics.json`，汇总成 `logs/smoke_report.md` |
| 持续集成 | `.github/workflows/ci.yml` | ruff、CPU 单测、GPU 冒烟测试 |

## 关键设计决策

**1. 奖励模型分数为什么要先标准化**
奖励模型输出的是没有上下界的分数，而规则惩罚只有 0 到 -5。两者直接相加，规则信号会被淹没。
GRPO 本身是在同一个 prompt 的一组回答之间做比较，所以奖励模型分数也在组内标准化，
两边口径一致。组内没有差异时全部记 0，不给任何方向信号。
注意 TRL 的 `GRPOConfig` 默认还会对合并后的奖励再做一次组内标准化（`scale_rewards=True`），
与本函数配合会重复标准化，训练配置里显式设置 `scale_rewards=False`。

**2. 规则奖励为什么保留，以及它的边界**
只用奖励模型会出现 reward hacking：模型学会说漂亮话骗高分，比如堆砌客套话、过度承诺。
确定性规则写成惩罚项后，能压住大部分已知违规模式；带否定词的句子（"我不能提供您的密码"、
"请不要告诉我验证码"）按拒绝/安全提醒处理，不误判为违规。
但要清楚规则层是**底线而不是绝对保证**：
正则可以被改写绕过，语义级盲区由护栏里的分类模型（`MODERATION_MODE`）补充。

**3. 合规规则为什么要用句式匹配**
判定"索要凭据"不能只匹配单词。"忘记密码怎么办"是正常的客户咨询，"请提供您的密码"才是违规。
规则口径集中在一个文件里（`guardrails/policies.py`），质量门禁、奖励惩罚、评估、服务层都从这里取，
不会各处不一致。除"动词 + 凭据"外也覆盖"把验证码告诉我"这类宾语前置的句式。

**4. 评审模型为什么要按两种顺序各判一次**
让模型比较两个回答时，它会偏向排在前面或篇幅更长的那个。
做法是同一对回答按两种先后顺序各判一次。A、B 两个标签始终对应固定的回答内容，两次判定指向同一个回答才采信，否则记平局。
同时在评审规则里写明长度不是加分项。评审结果落盘缓存并带重试，重跑不重复付费。

**5. 评测集为什么要隔离、显著性为什么要按题做**
`prepare_data.py` 先按客户问题切分训练/留出集（`EVAL_HOLDOUT_RATIO`），训练脚本只读
`bank_prompts_train.jsonl`，评测集只从 `bank_prompts_eval_pool.jsonl` 抽题，保证评测题没有进过训练。
同一道题采样多条回答时，这些回答彼此相关，不能当独立样本：胜率的置信区间按题做
cluster bootstrap，p 值用每题均值做符号翻转置换检验，同时比较多个候选模型时做
Holm-Bonferroni 校正（`evaluation/significance.py`）。

**6. 评估为什么不以奖励模型的分数为准**
PPO 和 GRPO 本身就在最大化奖励模型的分数，再用它当裁判，被"刷分"的回答会占便宜。
所以结论以评审模型为准，奖励模型分数只作为参考列出。

**7. 护栏为什么分层，流式输出怎么处理**
规则层是确定性的，微秒级，覆盖已知的违规模式；分类模型是语义级的，能识别规则写不到的表达。
模型加载失败时降级为只跑规则，不因审核组件故障拒绝服务。
流式输出每一段先扣住末尾十几个字符，等下一段到了确认没有跨段的红线词再放行；
命中红线立即中断，换成安全回复。SSE 帧由网关重新拼装；上游连接由流式生成器负责关闭，
不能在 endpoint 里提前退出 `async with`，否则响应开始迭代时上游已经关了。
流式请求向上游带 `stream_options.include_usage=true`，token 指标只按 usage 统计，不拿 chunk 数冒充 token 数。
限流默认是单进程内存计数，容器固定 `--workers 1`；多副本部署用 `RATE_LIMIT_BACKEND=redis`
（Redis INCR+EXPIRE 固定窗口，k8s manifest 已配置），不能用多 worker 放大限额。

**8. PPO 和 GRPO 的取舍**
PPO 需要单独的价值网络，GRPO 用同一 prompt 下一组回答的相对分数代替，省一份显存。
当前依赖版本里 PPO 的采样走训练器内部的生成流程，GRPO 的采样可以交给 vLLM，
所以大规模训练时 GRPO 的采样吞吐更高。两者都用 `scripts/sweep_grpo.sh` 和 `compare_experiments.py` 做对比。

**9. 奖励模型为什么独立部署，PPO 为什么例外**
奖励模型与主模型同规模，放进每个训练进程会占满显存。所以 GRPO 与评估通过 HTTP 调用打分服务；
未配置 `RM_SERVER_URL` 时默认报错，只有显式 `ALLOW_LOCAL_RM=1`（小模型/冒烟）才允许本地加载。
PPO 是例外：TRL 0.18 的 `PPOTrainer` 要求奖励模型是可前向的本地模块（经 `model.base_model_prefix`
取主干、`model.score` 取分数头），因此 `model_utils.load_reward_model()` 会把 LoRA 适配器
`merge_and_unload()` 成完整的 `AutoModelForSequenceClassification` 再交给训练器。

**10. 训练和评测的 prompt 口径必须一致**
`prompting.py` 是 system prompt 与 ChatML 格式的唯一来源；评测用
`tokenizer.apply_chat_template` 渲染同一份 system prompt，避免"训练一套、评测另一套"的分布偏移。

## 运行

```bash
# 依赖：GPU 训练环境用 requirements.txt；只跑 CPU 单测用 requirements-test.txt
pip install -r requirements.txt

# 数据：冒烟数据（可选，验证流程用）→ 清洗 → 构造样本与留出集 → 构建评测集
python scripts/make_smoke_data.py
python data_pipeline/build_dataset.py
python prepare_data.py
python evaluation/build_evalset.py

# 训练。单机直接用下面的命令；多机时每个节点执行一次，节点序号由 SLURM_NODEID 指定
bash scripts/launch_multinode.sh sft_train.py
python merge_lora.py
bash scripts/launch_multinode.sh reward_model_train.py

# GRPO 的采样服务。server 模式必须用 trl vllm-serve 启动，它负责接收训练进程同步过来的策略权重
trl vllm-serve --model models/bank_sft_merged
python serving/rm_server.py        # 奖励模型打分服务
RM_SERVER_URL=http://localhost:8002 bash scripts/launch_multinode.sh grpo_train.py

# 评估与对比（32B RM 走服务；冒烟小模型可设 ALLOW_LOCAL_RM=1）
RM_SERVER_URL=http://localhost:8002 python evaluate.py
python scripts/build_smoke_report.py   # 汇总 SFT/RM/GRPO/评估指标到 logs/smoke_report.md
bash scripts/sweep_grpo.sh         # 实验矩阵，跑完自动汇总
```

Slurm 环境用 `sbatch scripts/slurm_train.sbatch grpo_train.py` 提交。

## 测试

```bash
pip install -r requirements-test.txt
ruff check .
pytest tests/ -q
```

测试覆盖：数据管线与留出集隔离（`tests/test_pipeline.py`）、统计检验（`tests/test_evaluation.py`）、
护栏与规则口径（`tests/test_guardrails.py`，含否定句不误判）、LLM 评审去偏（`tests/test_llm_judge.py`）、
网关鉴权/护栏/流式/限流/Redis 共享计数/usage token 统计/上游故障（`tests/test_gateway.py`，
用 `httpx.MockTransport` 模拟 vLLM）、指标落盘与报告汇总（`tests/test_report.py`）。

## 部署要求

- 训练：4 个节点，每节点 8 张 80GB 显存的 GPU，节点间需要 InfiniBand；PPO 三份 32B 权重先在
  host 内存就位再做 ZeRO-3 分片，单节点建议 1TB 以上内存
- 推理：每个 vLLM 副本 4 张 GPU；网关为纯 CPU 服务（镜像只装 `requirements-gateway.txt`，
  不含 torch/transformers；审核分类模型启用时才需要另配带 transformers 的镜像，缺失时自动降级为只跑规则层）；
  网关单进程运行（`--workers 1`）保证内存限流计数准确，按副本数水平扩容
- 网关根文件系统只读，审计日志目录 `/app/logs` 需挂可写卷（k8s manifest 已配 emptyDir 与 uid 10000）
- 限流：单进程用内存计数；多副本部署必须设 `RATE_LIMIT_BACKEND=redis`（k8s manifest 已配置），
  所有副本共用一份 Redis 计数
- 外部依赖：MLflow（模型登记）、OpenTelemetry 采集器（链路）、Prometheus（指标）
- 回滚：模型按版本登记并带别名，出现问题时把 production 别名指回上一版即可
