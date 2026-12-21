# -*- coding: utf-8 -*-
"""
训练数据加载与校验。

推荐格式（多轮对话，一条记录 = 一次完整对话）：
{
  "turns": [
    {"role": "user", "content": "客户提问"},
    {"role": "assistant", "content": "客服回复", "action": 3, "human_score": 4.0},
    {"role": "user", "content": "客户追问"},
    {"role": "assistant", "content": "客服回复", "action": 7, "human_score": 5.0}
  ]
}

每个 assistant 轮次产出一条 transition：
  state      = 该轮客服开口前的对话上下文
  next_state = 该轮客服回复加入后的上下文
  done       = 仅当这是整段对话的最后一轮
中间轮次 done=False，Bellman 目标 r + gamma * Q(s') 才有真正的多步含义。
全部 done=True 会让离线 DQN 退化成对奖励的有监督回归。

兼容旧的单轮格式：{"history": [...], "action", "response", "human_score"}，视为一轮即结束。
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

from marketing_agent.config.settings import settings
from marketing_agent.utils.state_encoder import StateEncoder
from marketing_agent.rewards.reward import compute_reward

LEGACY_FIELDS = {"history", "action", "response", "human_score"}


def _valid_action_score(action, score) -> bool:
    try:
        return 0 <= int(action) < settings.n_strategies and 1.0 <= float(score) <= 5.0
    except (TypeError, ValueError):
        return False


def validate_record(item: dict) -> tuple[bool, str]:
    """校验一条对话记录，返回 (是否有效, 原因)。"""
    if "turns" in item:
        turns = item["turns"]
        if not isinstance(turns, list) or len(turns) < 2:
            return False, "turns 为空或不足一轮"
        has_scored = False
        for t in turns:
            if t.get("role") == "assistant":
                if not _valid_action_score(t.get("action"), t.get("human_score")):
                    return False, f"assistant 轮次的 action/human_score 非法: {t}"
                has_scored = True
        return (True, "") if has_scored else (False, "没有任何带评分的 assistant 轮次")

    if LEGACY_FIELDS.issubset(item):
        if not isinstance(item["history"], list) or not item["history"]:
            return False, "history 为空"
        if not _valid_action_score(item["action"], item["human_score"]):
            return False, "action 或 human_score 越界"
        return True, ""
    return False, "既不是 turns 格式也不是 history 格式"


def _to_turns(item: dict) -> list[dict]:
    """旧格式统一转换成 turns 格式。"""
    if "turns" in item:
        return item["turns"]
    history = item["history"]
    # 旧格式里 response 是本轮客服回复，history 里通常只有客户的话
    turns = [t for t in history if t.get("role") != "assistant"]
    turns.append({"role": "assistant", "content": item["response"],
                  "action": item["action"], "human_score": item["human_score"]})
    return turns


class TransitionDataset:
    """把对话记录转成 (state, action, reward, next_state, done) 五元组。"""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.encoder = StateEncoder()
        self.items: list[list[dict]] = []      # 每个元素是一段对话的 turns
        self.skipped = 0
        self._load()

    def _load(self):
        if not self.path.exists():
            raise FileNotFoundError(f"训练数据不存在: {self.path}")
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    self.skipped += 1
                    continue
                ok, _ = validate_record(item)
                if not ok:
                    self.skipped += 1
                    continue
                self.items.append(_to_turns(item))
        print(f"[data] 加载 {len(self.items)} 段对话，跳过 {self.skipped} 条")

    def __len__(self):
        return len(self.items)

    def transitions(self) -> Iterator[dict]:
        """产出可直接塞进 replay buffer 的 transition。"""
        for turns in self.items:
            # 终止状态定在最后一个客服轮次：以客户发言结尾的对话也有一条终止 transition
            last_idx = max(i for i, t in enumerate(turns) if t.get("role") == "assistant")
            for i, turn in enumerate(turns):
                if turn.get("role") != "assistant":
                    continue
                context_before = turns[:i]
                state = self.encoder.encode_dialogue(context_before)
                next_state = self.encoder.encode_dialogue(turns[: i + 1])
                bd = compute_reward(
                    human_score=float(turn["human_score"]),
                    generated_text=turn.get("content", ""),
                    history=context_before,
                )
                yield {
                    "state": state,
                    "action": int(turn["action"]),
                    "reward": float(bd.total),
                    "next_state": next_state,
                    "done": i == last_idx,       # 只有整段对话的最后一轮才是终止
                    "reward_breakdown": bd.to_dict(),
                }

    def split(self, train_ratio: float = 0.8, seed: int | None = None):
        """按对话（不是按 transition）划分训练/留出集，防止同一对话泄漏到两边。"""
        rng = random.Random(seed if seed is not None else settings.seed)
        indices = list(range(len(self.items)))
        rng.shuffle(indices)
        n_train = max(1, int(len(indices) * train_ratio))
        train_ids, val_ids = set(indices[:n_train]), indices[n_train:]
        return train_ids, set(val_ids)

    def transitions_for(self, ids: set[int]) -> list[dict]:
        """只对指定对话产出 transition，配合 split 使用。"""
        saved = self.items
        try:
            self.items = [saved[i] for i in sorted(ids)]
            return list(self.transitions())
        finally:
            self.items = saved
