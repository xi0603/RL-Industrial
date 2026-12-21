"""模型加载的统一入口。各阶段都从这里加载底座、奖励模型和适配器，避免各处写法不一致。"""
from __future__ import annotations

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from config import RM_MODEL_PATH, RM_SERVER_URL, SFT_MODEL_PATH, TRUST_REMOTE_CODE


def _load_kwargs() -> dict:
    return {"torch_dtype": torch.bfloat16, "trust_remote_code": TRUST_REMOTE_CODE}


def load_tokenizer(path: str = SFT_MODEL_PATH):
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=TRUST_REMOTE_CODE)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_merged_model(path: str = SFT_MODEL_PATH):
    """加载合并后的完整权重。"""
    return AutoModelForCausalLM.from_pretrained(path, **_load_kwargs())


def load_model_with_adapter(adapter_path: str, base_path: str = SFT_MODEL_PATH):
    """在指定底座上挂 LoRA 适配器。适配器必须挂在它训练时所用的底座上。"""
    base = load_merged_model(base_path)
    return PeftModel.from_pretrained(base, adapter_path).eval()


def load_reward_model():
    """加载奖励模型 = SFT 合并权重 + 奖励适配器，并把适配器合并回底座。

    必须返回展开后的 AutoModelForSequenceClassification：
    TRL 0.18 的 PPOTrainer 通过 `model.<base_model_prefix>` 取主干、`model.score` 取分数头，
    PeftModel 包装在 DeepSpeed 准备与打分阶段不满足这个接口，所以这里先 merge_and_unload。
    """
    base = AutoModelForSequenceClassification.from_pretrained(
        SFT_MODEL_PATH, num_labels=1, **_load_kwargs(),
    )
    model = PeftModel.from_pretrained(base, RM_MODEL_PATH)
    merged = model.merge_and_unload()
    return merged.eval()


class RewardModelClient:
    """通过 HTTP 调用独立部署的奖励模型服务。"""

    def __init__(self, base_url: str = RM_SERVER_URL, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def score(self, texts: list[str]) -> list[float]:
        import httpx
        resp = httpx.post(f"{self.base_url}/score", json={"texts": texts}, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["scores"]


class ScoreFn:
    """统一的打分接口：配置了服务地址就调用服务。

    未配置 RM_SERVER_URL 时不默认本地加载（32B 奖励模型会占满 CPU 内存），
    只有显式 allow_local=True（ALLOW_LOCAL_RM=1，小模型或冒烟测试）才允许本地加载。
    """

    def __init__(self, allow_local: bool = False):
        self.client = RewardModelClient() if RM_SERVER_URL else None
        self.allow_local = allow_local
        self.local = None
        self.tokenizer = None

    def __call__(self, texts: list[str]) -> list[float]:
        if self.client is not None:
            return self.client.score(texts)
        if not self.allow_local:
            raise RuntimeError(
                "未配置 RM_SERVER_URL：奖励模型独立部署，请先启动 serving/rm_server.py 并设置 "
                "RM_SERVER_URL；仅小模型/冒烟测试可设置 ALLOW_LOCAL_RM=1 在本地加载"
            )
        if self.local is None:
            self.local = load_reward_model()
            self.tokenizer = load_tokenizer()
        device = next(self.local.parameters()).device
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                             max_length=1024).to(device)
        with torch.no_grad():
            return self.local(**enc).logits.squeeze(-1).float().tolist()
