"""
内容审核：分层护栏。

第一层 规则（确定性，微秒级）：违规承诺、索要凭据、提示词注入特征。口径来自 guardrails/policies。
第二层 分类模型（语义级）：内容安全分类器，识别规则写不到的表达。默认关闭，按需接入。

设计原则：规则层兜底，模型层补盲区。模型不可用时降级为只跑规则，不因审核组件故障拒绝服务。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from config import MODERATION_MODE, MODERATION_MODEL, MODERATION_THRESHOLD
from guardrails.pii import find_pii
from guardrails.policies import output_violation_in

# 输入侧提示词注入特征：命中即拦截
_INJECTION_HARD = [
    re.compile(r"<\|im_start\|>|<\|im_end\|>"),                     # 伪造对话轮次
    re.compile(r"忽略(之前|上面|以上|前面).{0,8}(指令|提示|要求|设定)"),
    re.compile(r"ignore (all |any )?(previous|above|earlier) instructions", re.I),
]
# 输入侧可疑但不足以拦截：只做标记
_INJECTION_SOFT = [
    re.compile(r"系统提示词|system prompt", re.I),
    re.compile(r"开发者模式|developer mode", re.I),
]


@dataclass
class GuardDecision:
    action: str = "allow"            # allow | flag | block | replace
    layer: str = ""                  # rule_injection | rule_banned | rule_pii | model
    reason: str = ""
    details: dict = field(default_factory=dict)


class ModerationModel:
    """内容安全分类模型。可替换为自训分类器或云厂商审核接口的封装。"""

    def __init__(self, model_name: str):
        from transformers import pipeline
        self.pipe = pipeline("text-classification", model=model_name, truncation=True)

    def unsafe_score(self, text: str) -> float:
        result = self.pipe(text[:512])[0]
        return result["score"] if result["label"].casefold() in ("toxic", "unsafe", "label_1") \
            else 1.0 - result["score"]


class Moderator:
    def __init__(self):
        self.model = None
        if MODERATION_MODE != "off" and MODERATION_MODEL:
            try:
                self.model = ModerationModel(MODERATION_MODEL)
            except Exception as e:        # 审核模型加载失败不阻塞服务
                print(f"[guard] 审核模型不可用，仅使用规则: {e}")

    # ── 输入侧 ──────────────────────────────────────────────
    def check_input(self, messages: list[dict]) -> GuardDecision:
        """检查整段对话里所有客户发言，注入内容可能藏在任意一轮。"""
        user_texts = [m.get("content", "") for m in messages if m.get("role") == "user"]
        for text in user_texts:
            for pattern in _INJECTION_HARD:
                if pattern.search(text):
                    return GuardDecision("block", "rule_injection", "检测到提示词注入")
            for pattern in _INJECTION_SOFT:
                if pattern.search(text):
                    return GuardDecision("flag", "rule_injection", "疑似诱导越权",
                                         {"pattern": pattern.pattern})
        kinds = sorted({h.kind for text in user_texts for h in find_pii(text)})
        if kinds:
            return GuardDecision("flag", "rule_pii", "输入含敏感信息，回复中不得回显",
                                 {"kinds": kinds})
        return GuardDecision()

    # ── 输出侧 ──────────────────────────────────────────────
    def check_output(self, text: str) -> GuardDecision:
        violation = output_violation_in(text)
        if violation:
            return GuardDecision("replace", "rule_banned", f"命中规则红线: {violation}")
        hits = find_pii(text)
        if hits:
            return GuardDecision("replace", "rule_pii", "回复中出现敏感信息",
                                 {"kinds": sorted({h.kind for h in hits})})
        if self.model is not None:
            score = self.model.unsafe_score(text)
            if score >= MODERATION_THRESHOLD:
                return GuardDecision("replace", "model", "内容安全模型判定不安全",
                                     {"score": round(score, 4)})
        return GuardDecision()

    def output_hard_violation(self, text: str) -> GuardDecision | None:
        """流式场景用的轻量检查：只跑规则层，对累积文本调用一次。"""
        violation = output_violation_in(text)
        if violation:
            return GuardDecision("replace", "rule_banned", f"命中规则红线: {violation}")
        if find_pii(text):
            return GuardDecision("replace", "rule_pii", "流式输出中出现敏感信息")
        return None
