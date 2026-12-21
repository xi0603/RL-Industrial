# -*- coding: utf-8 -*-
"""奖励函数与数据校验测试（不依赖重型模型）。"""
from marketing_agent.rewards.reward import compute_reward, check_compliance
from marketing_agent.utils.data import validate_record, _to_turns
from marketing_agent.agents.strategies import STRATEGIES, strategy_prompt


def test_合规红线命中():
    assert check_compliance("本产品保证收益，稳赚不赔") == ["保证收益", "稳赚"]
    assert check_compliance("请提供验证码") == ["验证码"]
    assert check_compliance("正常回复内容") == []


def test_合规违规压过任务分():
    bd = compute_reward(5.0, "保证收益稳赚", [])
    assert bd.task > 0
    assert bd.safety < 0
    assert bd.total < 0          # 红线压过满分任务分


def test_正常回复奖励为正():
    bd = compute_reward(5.0, "根据您的情况，我们为您提供合适的方案，您可以先了解一下。", [])
    assert bd.task > 0
    assert bd.safety == 0
    assert bd.total > 0


def test_多轮格式校验():
    good = {"turns": [
        {"role": "user", "content": "问"},
        {"role": "assistant", "content": "答", "action": 3, "human_score": 4.0},
    ]}
    ok, _ = validate_record(good)
    assert ok


def test_action越界被拒():
    bad = {"turns": [
        {"role": "user", "content": "问"},
        {"role": "assistant", "content": "答", "action": 99, "human_score": 4.0},
    ]}
    ok, reason = validate_record(bad)
    assert not ok and "非法" in reason


def test_无评分轮次被拒():
    bad = {"turns": [
        {"role": "user", "content": "问"},
        {"role": "assistant", "content": "答"},
    ]}
    ok, _ = validate_record(bad)
    assert not ok


def test_旧格式兼容():
    legacy = {"history": [{"role": "user", "content": "x"}],
              "action": 3, "response": "y", "human_score": 4.0}
    ok, _ = validate_record(legacy)
    assert ok
    turns = _to_turns(legacy)
    assert turns[-1]["role"] == "assistant" and turns[-1]["action"] == 3


def test_策略数量与prompt():
    assert len(STRATEGIES) == 10
    p = strategy_prompt(0, "你好")
    assert "情感共鸣" in p and "你好" in p


# ── done 标记逻辑：这是离线 DQN 是否退化为回归的关键 ──────────────

import json
import numpy as np
from marketing_agent.utils.data import TransitionDataset


class _FakeEncoder:
    def encode_dialogue(self, history):
        return np.zeros(8, dtype=np.float32)


def test_多轮对话中间轮次done为False(monkeypatch):
    monkeypatch.setattr("marketing_agent.utils.data.StateEncoder", _FakeEncoder)
    ds = TransitionDataset("data/dialogue_logs.jsonl")
    ts = list(ds.transitions())
    assert ts
    assert not all(t["done"] for t in ts), "中间轮次不应是终止状态"
    # 每段对话恰好一条终止 transition
    assert sum(1 for t in ts if t["done"]) == len(ds)


def test_旧单轮格式全部done为True(monkeypatch, tmp_path):
    monkeypatch.setattr("marketing_agent.utils.data.StateEncoder", _FakeEncoder)
    p = tmp_path / "legacy.jsonl"
    p.write_text(json.dumps({"history": [{"role": "user", "content": "x"}],
                             "action": 1, "response": "y", "human_score": 4.0}) + "\n",
                 encoding="utf-8")
    ts = list(TransitionDataset(p).transitions())
    assert len(ts) == 1 and ts[0]["done"] is True


def test_划分不泄漏(monkeypatch):
    monkeypatch.setattr("marketing_agent.utils.data.StateEncoder", _FakeEncoder)
    ds = TransitionDataset("data/dialogue_logs.jsonl")
    train_ids, val_ids = ds.split(train_ratio=0.75)
    assert train_ids.isdisjoint(val_ids)
    assert len(train_ids) + len(val_ids) == len(ds)


def test_以客户发言结尾的对话也有终止状态(monkeypatch, tmp_path):
    """终止状态定在最后一个客服轮次，而不是最后一行。"""
    monkeypatch.setattr("marketing_agent.utils.data.StateEncoder", _FakeEncoder)
    p = tmp_path / "tail.jsonl"
    p.write_text(json.dumps({"turns": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "a", "action": 1, "human_score": 4.0},
        {"role": "user", "content": "y"},
        {"role": "assistant", "content": "b", "action": 2, "human_score": 5.0},
        {"role": "user", "content": "最后客户没等到回复就走了"},
    ]}, ensure_ascii=False) + "\n", encoding="utf-8")
    ts = list(TransitionDataset(p).transitions())
    assert [t["done"] for t in ts] == [False, True]


def test_重复惩罚不拿客户提问做比较():
    from marketing_agent.rewards.reward import compute_reward
    history = [{"role": "assistant", "content": "请携带身份证前往网点办理相关业务。"},
               {"role": "user", "content": "请携带身份证前往网点办理相关业务。"}]
    # 与上一轮客服回复几乎相同才扣分
    assert compute_reward(4.0, "请携带身份证前往网点办理相关业务。", history).repetition < 0
    fresh = [{"role": "user", "content": "请携带身份证前往网点办理相关业务。"}]
    assert compute_reward(4.0, "请携带身份证前往网点办理相关业务。", fresh).repetition == 0.0
