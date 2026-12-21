"""
阶段 3a：PPO 对齐。

这个版本的 TRL 里，PPO 训练器是一个标准 Trainer：采样、打分、优势估计、更新都在
train() 内部完成，调用方只需要提供四个模型和数据集。

- Policy：SFT 合并权重 + 价值头，可训练
- Ref：冻结的 SFT，用来约束策略不要偏离太远，强度由 kl_coef 控制
- Value：与策略共用主干的价值头
- Reward：奖励模型（SFT 合并权重 + 奖励适配器）

说明：这个版本的 PPO 采样走训练器内部的生成流程，不走 vLLM；vLLM 采样目前在 GRPO 里使用。

资源要求：TRL 0.18 的 PPOTrainer 要求奖励模型是可前向的本地模块（通过 model.<base_model_prefix>
取主干、model.score 取分数头），因此 PPO 无法走 RM HTTP 服务，policy / ref / reward 三份 32B
权重会先在每个节点的 host 内存中就位再由 DeepSpeed ZeRO-3 分片，单节点建议 1TB 以上内存。
奖励模型由 model_utils.load_reward_model 合并 LoRA 适配器后返回，才能满足这个接口。
"""
import logging
from pathlib import Path

from datasets import load_dataset
from transformers import set_seed
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer

from config import (
    CKPT_DIR,
    DEEPSPEED_CONFIG,
    GRAD_ACCUM_STEPS,
    KL_COEF,
    MAX_NEW_TOKENS,
    MAX_PROMPT_LENGTH,
    PPO_BATCH_SIZE,
    PPO_EPOCHS,
    PPO_LR,
    PPO_MODEL_PATH,
    PROMPT_DATA,
    SAVE_STEPS,
    SEED,
    SFT_MODEL_PATH,
    TRUST_REMOTE_CODE,
    USE_WANDB,
    ensure_dirs,
)
from model_registry import log_run_safe
from model_utils import load_merged_model, load_reward_model, load_tokenizer
from run_metrics import summarize_history, write_stage_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ppo")

PARAMS = {"base": SFT_MODEL_PATH, "lr": PPO_LR, "kl_coef": KL_COEF,
          "ppo_epochs": PPO_EPOCHS, "batch_size": PPO_BATCH_SIZE}


def main(resume_from_checkpoint=None):
    ensure_dirs()
    set_seed(SEED)

    tokenizer = load_tokenizer()
    tokenizer.padding_side = "left"     # 生成任务左填充，每个样本末位都是 prompt 结尾

    policy = AutoModelForCausalLMWithValueHead.from_pretrained(
        SFT_MODEL_PATH, torch_dtype="bfloat16", trust_remote_code=TRUST_REMOTE_CODE,
    )
    ref_model = load_merged_model()
    reward_model = load_reward_model()

    dataset = load_dataset("json", data_files=PROMPT_DATA, split="train")

    def tokenize(example):
        # 不预先 pad 到固定长度：交给 TRL 的 DataCollatorWithPadding 在每个 batch 内按最长
        # 左填充，同时保留 attention_mask，避免几百个无意义的 pad token 混进生成上下文
        enc = tokenizer(example["prompt"], truncation=True, max_length=MAX_PROMPT_LENGTH)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

    ppo_config = PPOConfig(
        output_dir=str(Path(CKPT_DIR) / "ppo"),
        learning_rate=PPO_LR,
        per_device_train_batch_size=PPO_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        num_ppo_epochs=PPO_EPOCHS,         # 每批数据更新的轮数
        kl_coef=KL_COEF,                   # 与参考模型的 KL 惩罚系数
        whiten_rewards=True,               # 奖励在 batch 内白化，消除奖励模型的尺度差异
        response_length=MAX_NEW_TOKENS,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=10,
        save_strategy="steps",              # 按 step 保存完整 checkpoint（含模型权重）
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        report_to="wandb" if USE_WANDB else "none",
        deepspeed=DEEPSPEED_CONFIG,
        seed=SEED,
    )

    trainer = PPOTrainer(
        args=ppo_config,
        processing_class=tokenizer,
        model=policy,
        ref_model=ref_model,
        reward_model=reward_model,
        train_dataset=dataset,
        value_model=policy,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    trainer.save_model(PPO_MODEL_PATH)
    tokenizer.save_pretrained(PPO_MODEL_PATH)
    metrics = summarize_history(trainer.state.log_history)
    metrics_path = write_stage_metrics("ppo", trainer.state.log_history,
                                       {"base_model": SFT_MODEL_PATH})
    log_run_safe("ppo", PARAMS, metrics, [PPO_MODEL_PATH, str(metrics_path)],
                 dataset_path=PROMPT_DATA)
    logger.info("PPO 模型已保存到 %s", PPO_MODEL_PATH)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="从 checkpoint 目录恢复")
    main(parser.parse_args().resume)
