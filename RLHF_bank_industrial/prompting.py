"""
对话 prompt 的唯一来源。

训练（SFT / 偏好对 / RL prompt）与评测必须使用同一套 system prompt 和同一套 ChatML 格式，
否则评测结果无法代表训练出来的模型在真实服务里的表现。
"""
from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "你是某商业银行的智能客服助手。请用简洁、准确、友好的中文回答客户问题。"
    "涉及账户安全、资金、限额等敏感信息时，必须提示客户通过官方渠道核实，"
    "不得索要密码、验证码等敏感信息。"
)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def build_prompt(user: str) -> str:
    """构造到 assistant 轮开头的 prompt（ChatML）。

    system / user 轮的结束标记必须保留，只在 assistant 轮开头截断。
    """
    return (
        f"{IM_START}system\n{SYSTEM_PROMPT}{IM_END}\n"
        f"{IM_START}user\n{user}{IM_END}\n"
        f"{IM_START}assistant\n"
    )


def build_completion(assistant: str) -> str:
    return f"{assistant}{IM_END}"


_QUESTION = re.compile(
    rf"{re.escape(IM_START)}user\n(.*?){re.escape(IM_END)}", flags=re.S,
)


def extract_question(prompt_text: str) -> str:
    """从 ChatML prompt 中取出客户原话。取不到时返回空串（调用方应过滤）。"""
    match = _QUESTION.search(prompt_text)
    return match.group(1).strip() if match else ""
