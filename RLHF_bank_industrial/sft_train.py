"""
阶段 1：SFT 监督微调。

- 底座 Qwen3-32B，bf16 加载
- LoRA：只训练少量参数，适配器可按业务线切换
- completion-only loss：只对客服回答计算损失，客户提问部分不参与
- DeepSpeed ZeRO-3 分布式，按步保存 checkpoint，支持断点恢复
- 训练完成后登记到模型注册表
"""
import logging
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, set_seed
from trl import SFTConfig, SFTTrainer

from config import (
    BASE_MODEL,
    DEEPSPEED_CONFIG,
    GRAD_ACCUM_STEPS,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_LENGTH,
    SAVE_STEPS,
    SEED,
    SFT_ADAPTER_PATH,
    SFT_BATCH_SIZE,
    SFT_DATA,
    SFT_EPOCHS,
    SFT_LR,
    TEST_SPLIT_RATIO,
    TRUST_REMOTE_CODE,
    USE_WANDB,
    ensure_dirs,
)
from model_registry import log_run_safe
from model_utils import load_tokenizer
from run_metrics import summarize_history, write_stage_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("sft")

PARAMS = {"model": BASE_MODEL, "lora_r": LORA_R, "lr": SFT_LR, "epochs": SFT_EPOCHS,
          "batch_size": SFT_BATCH_SIZE, "grad_accum": GRAD_ACCUM_STEPS}


def main(resume_from_checkpoint=None):
    ensure_dirs()
    set_seed(SEED)

    tokenizer = load_tokenizer(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype="bfloat16", attn_implementation="flash_attention_2",
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    model.config.use_cache = False               # 训练时关闭 KV cache
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()           # 配合梯度检查点，让 LoRA 能收到梯度

    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES, task_type="CAUSAL_LM", bias="none",
    ))
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files=SFT_DATA, split="train")
    dataset = dataset.train_test_split(test_size=TEST_SPLIT_RATIO, seed=SEED)

    training_args = SFTConfig(
        output_dir=str(Path(SFT_ADAPTER_PATH).parent / "sft_ckpt"),
        num_train_epochs=SFT_EPOCHS,
        per_device_train_batch_size=SFT_BATCH_SIZE,
        per_device_eval_batch_size=SFT_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=SFT_LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        max_length=MAX_LENGTH,
        packing=False,                 # completion-only loss 不能 packing
        completion_only_loss=True,     # 只对客服回答算损失
        report_to="wandb" if USE_WANDB else "none",
        deepspeed=DEEPSPEED_CONFIG,
        gradient_checkpointing=True,
        seed=SEED,
    )

    trainer = SFTTrainer(
        model=model, args=training_args,
        train_dataset=dataset["train"], eval_dataset=dataset["test"],
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    trainer.save_model(SFT_ADAPTER_PATH)
    tokenizer.save_pretrained(SFT_ADAPTER_PATH)
    metrics = summarize_history(trainer.state.log_history)
    metrics_path = write_stage_metrics("sft", trainer.state.log_history,
                                       {"base_model": BASE_MODEL})
    log_run_safe("sft", PARAMS, metrics,
                 [SFT_ADAPTER_PATH, str(metrics_path)], dataset_path=SFT_DATA)
    logger.info("LoRA 适配器已保存到 %s，运行 merge_lora.py 生成合并权重", SFT_ADAPTER_PATH)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None)
    main(parser.parse_args().resume)
