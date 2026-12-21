"""
阶段 3b：GRPO 对齐。

- 采样由 vLLM 承担。server 模式下采样跑在独立的推理服务上，训练进程每一步把策略权重同步过去。
  这个服务需要用 `trl vllm-serve` 启动，普通 vLLM 服务没有权重同步通道。
- 奖励由两部分相加：奖励模型分数 + 规则惩罚。
  奖励模型分数在"同一个 prompt 的一组回答"内部做标准化，与 GRPO 组内比较的口径一致，
  同时把无界的分数拉到和规则惩罚相同的量级。
- 规则惩罚复用 reward_shaping.rule_penalty。多轮上下文不在这个接口里，重复惩罚在这里不生效。
"""
import logging
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import set_seed
from trl import GRPOConfig, GRPOTrainer

from config import (
    ALLOW_LOCAL_RM,
    DEEPSPEED_CONFIG,
    GRAD_ACCUM_STEPS,
    GROUP_SIZE,
    GRPO_BETA,
    GRPO_EPOCHS,
    GRPO_LR,
    GRPO_MODEL_PATH,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_NEW_TOKENS,
    PROMPT_DATA,
    SAVE_STEPS,
    SEED,
    SFT_BATCH_SIZE,
    SFT_MODEL_PATH,
    TEMPERATURE,
    USE_WANDB,
    VLLM_GPU_MEMORY_UTILIZATION,
    VLLM_MODE,
    VLLM_SERVER_HOST,
    VLLM_SERVER_PORT,
    VLLM_TENSOR_PARALLEL_SIZE,
    ensure_dirs,
)
from model_registry import log_run_safe
from model_utils import ScoreFn, load_tokenizer
from reward_shaping import rule_penalty
from run_metrics import summarize_history, write_stage_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("grpo")

GROUP_EPS = 1e-4


def group_normalize(scores: list[float], prompts: list[str]) -> list[float]:
    """同一 prompt 的一组回答内部做标准化。组内没有差异时全部记 0，不给任何方向信号。"""
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, prompt in enumerate(prompts):
        groups[prompt].append(idx)
    normalized = [0.0] * len(scores)
    for indices in groups.values():
        values = torch.tensor([scores[i] for i in indices], dtype=torch.float32)
        if len(indices) > 1 and values.std() > GROUP_EPS:
            values = (values - values.mean()) / values.std()
        for idx, value in zip(indices, values.tolist(), strict=False):
            normalized[idx] = value
    return normalized


def main(resume_from_checkpoint=None, lr: float = GRPO_LR, beta: float = GRPO_BETA,
         generations: int = GROUP_SIZE, epochs: int = GRPO_EPOCHS,
         output_dir: str = GRPO_MODEL_PATH):
    ensure_dirs()
    set_seed(SEED)

    tokenizer = load_tokenizer()
    score_fn = ScoreFn(allow_local=ALLOW_LOCAL_RM)

    def rm_reward_fn(prompts, completions, **kwargs):
        scores = score_fn([p + c for p, c in zip(prompts, completions, strict=False)])
        return group_normalize(scores, list(prompts))

    def rule_reward_fn(completions, **kwargs):
        return [rule_penalty(c) for c in completions]

    vllm_kwargs = {"use_vllm": True, "vllm_mode": VLLM_MODE}
    if VLLM_MODE == "server":
        vllm_kwargs.update(vllm_server_host=VLLM_SERVER_HOST, vllm_server_port=VLLM_SERVER_PORT)
    else:   # 以下参数只在训练与采样同卡的 colocate 模式下有意义
        vllm_kwargs.update(
            vllm_gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
            vllm_tensor_parallel_size=VLLM_TENSOR_PARALLEL_SIZE,
        )

    training_args = GRPOConfig(
        output_dir=output_dir,
        run_name=Path(output_dir).name,
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=SFT_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        num_generations=generations,        # 每个 prompt 采样几条
        max_completion_length=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        beta=beta,                          # KL 系数
        # 奖励函数里已经对奖励模型分数做了组内标准化；关闭 TRL 的再次标准化，
        # 避免同一组奖励被标准化两遍，也保持规则惩罚相对 RM 分数的权重不被二次缩放
        scale_rewards=False,
        max_grad_norm=1.0,
        logging_steps=10,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        bf16=True,
        report_to="wandb" if USE_WANDB else "none",
        deepspeed=DEEPSPEED_CONFIG,
        seed=SEED,
        **vllm_kwargs,
    )

    peft_config = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES, task_type="CAUSAL_LM", bias="none",
    )

    dataset = load_dataset("json", data_files=PROMPT_DATA, split="train")
    trainer = GRPOTrainer(
        model=SFT_MODEL_PATH,               # 在 SFT 合并权重上训练 LoRA 适配器
        reward_funcs=[rm_reward_fn, rule_reward_fn],
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    params = {"base": SFT_MODEL_PATH, "lr": lr, "beta": beta, "generations": generations}
    metrics = summarize_history(trainer.state.log_history)
    metrics_path = write_stage_metrics("grpo", trainer.state.log_history,
                                       {"base_model": SFT_MODEL_PATH, "output_dir": output_dir})
    log_run_safe("grpo", params, metrics, [output_dir, str(metrics_path)],
                 dataset_path=PROMPT_DATA)
    logger.info("GRPO 适配器已保存到 %s", output_dir)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="从 checkpoint 目录恢复")
    parser.add_argument("--lr", type=float, default=GRPO_LR)
    parser.add_argument("--beta", type=float, default=GRPO_BETA, help="KL 系数")
    parser.add_argument("--generations", type=int, default=GROUP_SIZE, help="每个 prompt 采样数")
    parser.add_argument("--epochs", type=int, default=GRPO_EPOCHS)
    parser.add_argument("--output-dir", default=GRPO_MODEL_PATH)
    args = parser.parse_args()
    main(args.resume, args.lr, args.beta, args.generations, args.epochs, args.output_dir)
