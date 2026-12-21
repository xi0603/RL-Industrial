# -*- coding: utf-8 -*-
"""
奖励函数：可解释的加权组合，替代原项目"人工随手打分"。

奖励 = 任务完成度(人工评分) + 合规惩罚(红线) + 长度惩罚 + 重复惩罚

工业要点：
1. 合规红线是硬约束——一旦触发，直接大负分，压过任何任务分
2. 各项可单独开关、可调权重，方便消融实验
3. 返回 breakdown，可追溯"这一分是怎么来的"
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

from marketing_agent.config.settings import settings


@dataclass
class RewardBreakdown:
    task: float = 0.0
    safety: float = 0.0
    length: float = 0.0
    repetition: float = 0.0
    total: float = 0.0
    violations: tuple[str, ...] = ()

    def to_dict(self):
        return asdict(self)


def check_compliance(text: str) -> list[str]:
    """检查合规红线：命中即返回违规词列表。"""
    return [term for term in settings.banned_terms if term in text]


def compute_reward(
    human_score: float,          # 人工/裁判给的 1-5 分
    generated_text: str,
    history: list[dict[str, str]],
) -> RewardBreakdown:
    bd = RewardBreakdown()

    # ① 任务完成度：把 1-5 映射到 [-1, 1] 再加权
    bd.task = settings.reward_task_completion * ((human_score - 3) / 2.0)

    # ② 合规红线（硬约束）
    violations = check_compliance(generated_text)
    bd.violations = tuple(violations)
    bd.safety = settings.reward_safety_violation * len(violations)

    # ③ 长度惩罚：过短(<20字)或过长(>300字)都扣
    n = len(generated_text)
    if n < 20:
        bd.length = settings.reward_length_penalty
    elif n > 300:
        bd.length = settings.reward_length_penalty * ((n - 300) / 100)

    # ④ 重复惩罚：与上一轮客服回复比较（不是与客户提问比较）
    previous = next((t["content"] for t in reversed(history) if t.get("role") == "assistant"), "")
    if previous and _is_repetitive(generated_text, previous):
        bd.repetition = settings.reward_repetition_penalty

    bd.total = bd.task + bd.safety + bd.length + bd.repetition
    return bd


def _is_repetitive(new_text: str, old_text: str) -> bool:
    """简单重复检测：新回复与上一轮高度重合。"""
    if not new_text or not old_text:
        return False
    """中文按字符二元组比较，重合度超过阈值视为复读。"""
    def bigrams(text):
        text = "".join(text.split())
        return {text[i:i + 2] for i in range(len(text) - 1)}
    b = bigrams(old_text)
    if len(b) < 4:
        return False
    return len(bigrams(new_text) & b) / len(b) > 0.6
