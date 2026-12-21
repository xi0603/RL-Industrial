"""
全局配置中心。
所有超参、路径、模型名集中在这里。环境相关的主机地址、密钥、模型名可以从环境变量覆盖。
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"
CKPT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"


def ensure_dirs():
    """按需创建目录。只在脚本入口调用，导入配置本身不产生副作用。"""
    for path in (DATA_DIR, MODEL_DIR, LOG_DIR, CKPT_DIR, OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)


# ── 底座模型 ────────────────────────────────────────────────
# 对齐任务的底座按业务规模选：14B 是成本档，32B 是效果档。同一模型家族内切换只改这一行。
BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-32B")
TRUST_REMOTE_CODE = os.environ.get("TRUST_REMOTE_CODE", "0") == "1"   # 只在底座需要时开启
ENABLE_THINKING = False        # 客服场景关闭思考模式，降低首字延迟

# ── LoRA ─────────────────────────────────────────────────────
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# ── 序列与训练通用参数 ──────────────────────────────────────
MAX_LENGTH = 1024
MAX_PROMPT_LENGTH = 512
SEED = 42

SFT_EPOCHS = int(os.environ.get("SFT_EPOCHS", "3"))
SFT_LR = 1e-4
SFT_BATCH_SIZE = 1              # 每卡 batch，32B 模型显存吃紧
GRAD_ACCUM_STEPS = 32

RM_EPOCHS = 1
RM_LR = 5e-6
RM_MIN_ACCURACY = 0.65         # 低于此值不建议用于强化学习阶段

PPO_LR = 5e-7
PPO_BATCH_SIZE = 8             # PPO 的 batch 独立于 SFT，太小会让奖励白化失去意义
PPO_EPOCHS = 4                 # 每批数据的更新轮数
KL_COEF = 0.04                 # KL 惩罚系数

GRPO_LR = 1e-6
GRPO_BETA = 0.04                # KL 系数
GRPO_EPOCHS = 2

# PPO / GRPO 共用
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.9
TOP_P = 0.9
GROUP_SIZE = 8                 # GRPO：每个 prompt 采样几条
SAVE_STEPS = 50                # 每多少步保存一次 checkpoint
TEST_SPLIT_RATIO = 0.1

# ── 训练集群 ────────────────────────────────────────────────
NUM_MACHINES = int(os.environ.get("NUM_MACHINES", "4"))
GPUS_PER_MACHINE = 8
WORLD_SIZE = NUM_MACHINES * GPUS_PER_MACHINE
MASTER_ADDR = os.environ.get("MASTER_ADDR", "localhost")
MASTER_PORT = int(os.environ.get("MASTER_PORT", "29500"))

# ── vLLM Rollout ─────────────────────────────────────────────
# GRPO 的采样由 vLLM 承担。server 模式需要用 `trl vllm-serve` 启动采样服务，
# 它除了生成还负责接收训练进程同步过来的策略权重。
VLLM_MODE = os.environ.get("VLLM_MODE", "server")
VLLM_GPU_MEMORY_UTILIZATION = 0.35     # 仅 colocate 模式有效：分给 vLLM 的显存比例
VLLM_TENSOR_PARALLEL_SIZE = 4         # 仅 colocate 模式有效
VLLM_SERVER_HOST = os.environ.get("VLLM_SERVER_HOST", "localhost")
VLLM_SERVER_PORT = int(os.environ.get("VLLM_SERVER_PORT", "8001"))
VLLM_UPSTREAM = f"http://{VLLM_SERVER_HOST}:{VLLM_SERVER_PORT}"

# 奖励模型独立部署为打分服务。32B 的奖励模型放到每张训练卡上会占满显存，
# 所以训练与评估进程通过 HTTP 调用它。
# 未配置 RM_SERVER_URL 时不默认在本地加载（32B 会占满 CPU 内存、速度极慢）；
# 只有显式设置 ALLOW_LOCAL_RM=1（小模型 / 冒烟测试）才允许本地加载。
RM_SERVER_URL = os.environ.get("RM_SERVER_URL", "")
ALLOW_LOCAL_RM = os.environ.get("ALLOW_LOCAL_RM", "0") == "1"

# ── 评估 ─────────────────────────────────────────────────────
EVALSET_PATH = str(DATA_DIR / "eval_set.jsonl")
EVALSET_SIZE = int(os.environ.get("EVALSET_SIZE", "1000"))
SAMPLES_PER_PROMPT = 4         # 每题采样次数，用于估计方差
EVAL_BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", "8"))   # 评估时每次前向的问题数
BOOTSTRAP_N = 10_000
PERMUTATION_N = 10_000
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen-max")
JUDGE_BASE_URL = os.environ.get(
    "OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
JUDGE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
JUDGE_TIMEOUT_SECONDS = 60
JUDGE_MAX_WORKERS = 8
JUDGE_MAX_RETRIES = int(os.environ.get("JUDGE_MAX_RETRIES", "3"))
JUDGE_CACHE_PATH = str(LOG_DIR / "judge_cache.jsonl")   # 评审结果磁盘缓存，重跑不重复付费

# ── 护栏 ─────────────────────────────────────────────────────
# off：只用规则。银行中文对话建议接入云厂商内容安全接口或自训分类器，
# 公开的英文审核模型在这个场景下并不适用，所以默认关闭。
MODERATION_MODE = os.environ.get("MODERATION_MODE", "off")
MODERATION_MODEL = os.environ.get("MODERATION_MODEL", "")
MODERATION_THRESHOLD = 0.7
AUDIT_LOG_PATH = str(LOG_DIR / "audit.jsonl")

# ── 服务 ─────────────────────────────────────────────────────
GATEWAY_PORT = int(os.environ.get("GATEWAY_PORT", "8000"))
RATE_LIMIT_RPM = 60                    # 每个调用方每分钟请求数
# 限流计数后端：memory 只在单进程内生效（容器必须以 --workers 1 运行）；
# 多副本/多 worker 部署必须用 redis，所有副本共用一份计数。
RATE_LIMIT_BACKEND = os.environ.get("RATE_LIMIT_BACKEND", "memory")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
UPSTREAM_TIMEOUT_SECONDS = 120
API_KEYS = [k for k in os.environ.get("RLHF_API_KEYS", "").split(",") if k.strip()]

# ── 可观测与模型管理 ────────────────────────────────────────
SERVICE_NAME = "bank-rlhf"
OTEL_ENDPOINT = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = "bank-rlhf"

# ── 训练产物路径 ────────────────────────────────────────────
SFT_ADAPTER_PATH = str(MODEL_DIR / "bank_sft_lora")
SFT_MODEL_PATH = str(MODEL_DIR / "bank_sft_merged")      # 合并后权重，供后续阶段加载
RM_MODEL_PATH = str(MODEL_DIR / "bank_rm_lora")          # 奖励模型适配器
PPO_MODEL_PATH = str(MODEL_DIR / "bank_ppo_model")
GRPO_MODEL_PATH = str(MODEL_DIR / "bank_grpo_lora")

# ── 数据路径 ────────────────────────────────────────────────
RAW_DATA = str(DATA_DIR / "bank_support_raw.jsonl")
CLEANED_DATA = str(DATA_DIR / "bank_support_cleaned.jsonl")   # 数据管线的输出
SFT_DATA = str(DATA_DIR / "bank_sft.jsonl")
PREF_DATA = str(DATA_DIR / "bank_preference.jsonl")
# 训练用 prompt（PPO / GRPO）与评测 prompt 池严格隔离：
# prepare_data 按 EVAL_HOLDOUT_RATIO 从清洗数据里切出一份留出集，训练脚本只读 PROMPT_DATA，
# 评测集构建脚本只读 EVAL_POOL_DATA，避免在训练题上评测。
PROMPT_DATA = str(DATA_DIR / "bank_prompts_train.jsonl")
EVAL_POOL_DATA = str(DATA_DIR / "bank_prompts_eval_pool.jsonl")
EVAL_HOLDOUT_RATIO = float(os.environ.get("EVAL_HOLDOUT_RATIO", "0.1"))
DATASET_CARD_PATH = str(DATA_DIR / "dataset_card.json")

# ── 实验追踪与编排 ──────────────────────────────────────────
USE_WANDB = os.environ.get("USE_WANDB", "0") == "1"
WANDB_PROJECT = "bank-rlhf"
DEEPSPEED_CONFIG = str(ROOT / "deepspeed" / "zero3_tuned.json")
DEEPSPEED_OFFLOAD_CONFIG = str(ROOT / "deepspeed" / "zero3_offload.json")
