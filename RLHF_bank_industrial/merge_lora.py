"""把 SFT 阶段训练出的 LoRA 适配器合并进底座，供奖励模型 / PPO / GRPO 直接加载。

合并不适合在 ZeRO-3 分片状态下做，所以单独成脚本，在大内存节点上离线执行。
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import BASE_MODEL, SFT_ADAPTER_PATH, SFT_MODEL_PATH, TRUST_REMOTE_CODE, ensure_dirs


def main():
    ensure_dirs()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=TRUST_REMOTE_CODE)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cpu",
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    model = PeftModel.from_pretrained(base, SFT_ADAPTER_PATH)
    merged = model.merge_and_unload()
    merged.save_pretrained(SFT_MODEL_PATH)
    tokenizer.save_pretrained(SFT_MODEL_PATH)
    print(f"合并后的模型已保存到 {SFT_MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    main()
