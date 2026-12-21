"""
阶段 2：奖励模型。

- 底座是 SFT 合并权重，加一个输出标量的打分头，用 LoRA 训练
- 成对排序损失：让模型给"更好的回答"打更高的分
- 训练完成后输出质量报告：准确率、损失、chosen 与 rejected 的平均分差

分差和准确率一样重要。准确率达标但分差很小，说明奖励模型区分度不够，
在强化学习里提供的信号会很弱。
"""
import json
import logging
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, set_seed
from trl import RewardConfig, RewardTrainer

from config import (
    DEEPSPEED_CONFIG,
    GRAD_ACCUM_STEPS,
    LOG_DIR,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_LENGTH,
    PREF_DATA,
    RM_LR,
    RM_MIN_ACCURACY,
    RM_MODEL_PATH,
    SAVE_STEPS,
    SEED,
    SFT_BATCH_SIZE,
    SFT_MODEL_PATH,
    TEST_SPLIT_RATIO,
    TRUST_REMOTE_CODE,
    USE_WANDB,
    ensure_dirs,
)
from model_registry import log_run_safe
from model_utils import load_tokenizer
from run_metrics import write_stage_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("reward_model")

MARGIN_SAMPLE_SIZE = 200
PARAMS = {"base": SFT_MODEL_PATH, "lora_r": LORA_R, "lr": RM_LR, "epochs": 1}


def mean_margin(model, tokenizer, rows: list[dict], limit: int = MARGIN_SAMPLE_SIZE) -> float:
    """在样本上计算 chosen 与 rejected 的平均分差。"""
    model.eval()
    margins = []
    for row in rows[:limit]:
        scores = []
        for key in ("chosen", "rejected"):
            enc = tokenizer(row["prompt"] + row[key], return_tensors="pt", truncation=True,
                            max_length=MAX_LENGTH).to(next(model.parameters()).device)
            with torch.no_grad():
                scores.append(float(model(**enc).logits.squeeze()))
        margins.append(scores[0] - scores[1])
    return sum(margins) / len(margins) if margins else 0.0


def main(resume_from_checkpoint=None):
    ensure_dirs()
    set_seed(SEED)

    tokenizer = load_tokenizer()
    tokenizer.padding_side = "right"
    base = AutoModelForSequenceClassification.from_pretrained(
        SFT_MODEL_PATH, num_labels=1, torch_dtype=torch.bfloat16,
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    base.config.pad_token_id = tokenizer.pad_token_id
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()

    model = get_peft_model(base, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES, task_type="SEQ_CLS", bias="none",
    ))
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files=PREF_DATA, split="train")
    split = dataset.train_test_split(test_size=TEST_SPLIT_RATIO, seed=SEED)

    args = RewardConfig(
        output_dir=str(Path(RM_MODEL_PATH).parent / "rm_ckpt"),
        num_train_epochs=1,
        per_device_train_batch_size=SFT_BATCH_SIZE,
        per_device_eval_batch_size=SFT_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=RM_LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_grad_norm=1.0,
        bf16=True,
        max_length=MAX_LENGTH,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        report_to="wandb" if USE_WANDB else "none",
        deepspeed=DEEPSPEED_CONFIG,
        seed=SEED,
    )
    trainer = RewardTrainer(model=model, args=args, train_dataset=split["train"],
                            eval_dataset=split["test"], processing_class=tokenizer)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    metrics = trainer.evaluate()
    margin = mean_margin(model, tokenizer, list(split["test"]))
    report = {
        "eval_accuracy": metrics.get("eval_accuracy"),
        "eval_loss": metrics.get("eval_loss"),
        "mean_margin": round(margin, 4),
    }
    report_path = Path(LOG_DIR) / "rm_eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    trainer.save_model(RM_MODEL_PATH)
    tokenizer.save_pretrained(RM_MODEL_PATH)
    metrics_path = write_stage_metrics("reward_model", trainer.state.log_history,
                                       {"report": report, "base_model": SFT_MODEL_PATH})
    log_run_safe("reward_model", PARAMS, report,
                 [RM_MODEL_PATH, str(report_path), str(metrics_path)],
                 dataset_path=PREF_DATA)

    logger.info("奖励模型适配器已保存到 %s，评估报告: %s", RM_MODEL_PATH, report)
    if report["eval_accuracy"] is not None and report["eval_accuracy"] < RM_MIN_ACCURACY:
        logger.warning("验证集准确率低于 %.2f，不建议用于 PPO / GRPO，请检查偏好对质量",
                       RM_MIN_ACCURACY)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None)
    main(parser.parse_args().resume)
