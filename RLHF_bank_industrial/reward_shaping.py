"""
奖励塑形：在奖励模型分数之外叠加可解释的规则项。

只用奖励模型会出现 reward hacking：模型学会说漂亮话骗高分。
合规红线是确定性的，写成惩罚项后模型绕不过去。

规则只有一份实现：rule_penalty。shape_reward 在它的基础上保留每个分项，便于追溯分数是怎么来的。
"""
from __future__ import annotations

from dataclasses import dataclass

from guardrails.policies import output_violation_in

COMPLIANCE_PENALTY = 5.0        # 每命中一条红线扣的分
MIN_LENGTH = 15
MAX_LENGTH = 400
LENGTH_PENALTY = 0.3
REPETITION_PENALTY = 0.5
REPETITION_THRESHOLD = 0.6      # 与上一轮客服回复的字符二元组 Jaccard 相似度超过它视为复读


@dataclass
class ShapedReward:
    rm_score: float
    compliance: float
    length: float
    repetition: float
    total: float


def _char_bigrams(text: str) -> set[str]:
    text = "".join(text.split())
    return {text[i: i + 2] for i in range(len(text) - 1)}


def is_repetitive(text: str, previous: str) -> bool:
    """和上一轮回复是否高度重合。中文没有空格分词，按字符二元组比较。"""
    a, b = _char_bigrams(text), _char_bigrams(previous)
    if len(b) < 4:
        return False
    return len(a & b) / len(b) >= REPETITION_THRESHOLD


def last_assistant_turn(history: list[dict] | None) -> str:
    """取上一轮客服的回复，跳过中间的客户发言。"""
    for turn in reversed(history or []):
        if turn.get("role") == "assistant":
            return turn.get("content", "")
    return ""


def compliance_penalty(completion: str) -> float:
    return -COMPLIANCE_PENALTY if output_violation_in(completion) else 0.0


def length_penalty(completion: str) -> float:
    n = len(completion)
    if n < MIN_LENGTH:
        return -LENGTH_PENALTY
    if n > MAX_LENGTH:
        return -LENGTH_PENALTY * ((n - MAX_LENGTH) / 100)
    return 0.0


def repetition_penalty(completion: str, history: list[dict] | None = None) -> float:
    previous = last_assistant_turn(history)
    return -REPETITION_PENALTY if previous and is_repetitive(completion, previous) else 0.0


def rule_penalty(completion: str, history: list[dict] | None = None) -> float:
    """规则惩罚总分，始终 <= 0。"""
    return compliance_penalty(completion) + length_penalty(completion) \
        + repetition_penalty(completion, history)


def shape_reward(rm_score: float, completion: str,
                 history: list[dict] | None = None) -> ShapedReward:
    """奖励模型分数 + 各项规则惩罚，保留分项。"""
    return ShapedReward(
        rm_score=rm_score,
        compliance=compliance_penalty(completion),
        length=length_penalty(completion),
        repetition=repetition_penalty(completion, history),
        total=rm_score + rule_penalty(completion, history),
    )
