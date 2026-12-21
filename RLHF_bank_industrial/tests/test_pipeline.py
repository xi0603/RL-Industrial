"""CPU 数据管线集成测试：冒烟数据 → 清洗 → 样本构造（含留出集切分）→ 评测集构建。"""
import json

import pytest

import prepare_data
from data_pipeline import build_dataset
from evaluation import build_evalset
from prompting import build_prompt, extract_question

PAIRS = [
    ("我的银行卡被冻结了怎么办", "请携带本人身份证前往任意网点办理解冻，具体以柜台审核为准。"),
    ("手机银行一直提示登录失败", "请检查网络后重试，如仍无法登录可拨打客服热线协助处理。"),
    ("跨行转账一般多久能到账", "同行转账一般实时到账，跨行转账到账时间以收款行为准。"),
    ("信用卡额度突然被降低了", "信用卡额度由系统综合评估，您可以通过手机银行申请调整。"),
    ("想提前还房贷需要什么手续", "请携带借款合同和身份证到贷款经办行申请提前还款。"),
    ("定期存款提前支取利息怎么算", "定期存款提前支取按支取日活期利率计息，具体以网点为准。"),
    ("忘记登录密码了怎么办", "请在登录页点击找回密码，通过预留手机验证身份后重置。"),
    ("账户被扣了一笔不明费用", "请通过官方 App 查询交易明细，如有疑问拨打客服热线核实。"),
    ("新办的银行卡怎么激活", "请携带身份证和银行卡到网点或通过官方 App 办理激活。"),
    ("怎么开通账户短信提醒", "可以通过手机银行或网点申请开通短信通知服务。"),
]


def _write_raw(path):
    with open(path, "w", encoding="utf-8") as f:
        for i, (customer, agent) in enumerate(PAIRS):
            f.write(json.dumps({
                "customer": customer,
                "agent": agent,
                "rejected": "这个我不清楚，您自己看着办吧。",
                "chosen_a": 1,
                "chosen_b": 1 if i % 4 else 0,
            }, ensure_ascii=False) + "\n")


def test_prompt_roundtrip():
    prompt = build_prompt("银行卡怎么解冻")
    assert extract_question(prompt) == "银行卡怎么解冻"
    assert extract_question("不是 ChatML 的文本") == ""


def test_split_holdout_keeps_same_question_together():
    raw = [{"customer": f"问题{i}", "agent": "a"} for i in range(10)]
    raw.append({"customer": "问题0", "agent": "b"})      # 同一问题的第二条样本
    train, holdout = prepare_data.split_holdout(raw, 0.2, 42)
    train_questions = {r["customer"] for r in train}
    holdout_questions = {r["customer"] for r in holdout}
    assert train_questions.isdisjoint(holdout_questions)
    assert len(holdout) >= 1
    assert sum(1 for r in train + holdout if r["customer"] == "问题0") == 2


def test_pipeline_end_to_end_and_eval_isolation(tmp_path, monkeypatch):
    raw = tmp_path / "raw.jsonl"
    cleaned = tmp_path / "cleaned.jsonl"
    sft = tmp_path / "sft.jsonl"
    pref = tmp_path / "pref.jsonl"
    prompts = tmp_path / "train_prompts.jsonl"
    eval_pool = tmp_path / "eval_pool.jsonl"
    evalset = tmp_path / "eval_set.jsonl"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_raw(raw)

    monkeypatch.setattr(build_dataset, "RAW_DATA", str(raw))
    monkeypatch.setattr(build_dataset, "CLEANED_DATA", str(cleaned))
    monkeypatch.setattr(build_dataset, "DATASET_CARD_PATH", str(tmp_path / "card.json"))

    stats = build_dataset.build(str(raw), str(cleaned))
    assert stats["raw"] == 10 and stats["after_quality_gate"] == 10
    assert stats["after_dedup"] == 10
    assert stats["inter_annotator_kappa"] is not None

    monkeypatch.setattr(prepare_data, "CLEANED_DATA", str(cleaned))
    monkeypatch.setattr(prepare_data, "SFT_DATA", str(sft))
    monkeypatch.setattr(prepare_data, "PREF_DATA", str(pref))
    monkeypatch.setattr(prepare_data, "PROMPT_DATA", str(prompts))
    monkeypatch.setattr(prepare_data, "EVAL_POOL_DATA", str(eval_pool))
    monkeypatch.setattr(prepare_data, "DATA_DIR", data_dir)
    monkeypatch.setattr(prepare_data, "EVAL_HOLDOUT_RATIO", 0.2)
    monkeypatch.setattr(prepare_data, "ensure_dirs", lambda: None)
    prepare_data.main(False)

    def _read(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    train_rows, pool_rows = _read(prompts), _read(eval_pool)
    assert len(train_rows) == 8 and len(pool_rows) == 2
    assert len(_read(sft)) == 8 and len(_read(pref)) == 8

    train_q = {extract_question(r["prompt"]) for r in train_rows}
    pool_q = {extract_question(r["prompt"]) for r in pool_rows}
    assert train_q.isdisjoint(pool_q), "评测题不得出现在训练 prompt 中"

    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["synthetic_count"] == 0 and meta["prompts_eval_pool"] == 2

    monkeypatch.setattr(build_evalset, "EVAL_POOL_DATA", str(eval_pool))
    monkeypatch.setattr(build_evalset, "EVALSET_PATH", str(evalset))
    result = build_evalset.build_eval_set(size=4)
    assert result["total"] == 2 and result["unique_pool"] == 2
    eval_questions = {row["question"] for row in _read(evalset)}
    assert eval_questions == pool_q


def test_evalset_refuses_to_fall_back_to_training_prompts(tmp_path, monkeypatch):
    monkeypatch.setattr(build_evalset, "EVAL_POOL_DATA", str(tmp_path / "missing.jsonl"))
    monkeypatch.setattr(build_evalset, "EVALSET_PATH", str(tmp_path / "eval_set.jsonl"))
    with pytest.raises(SystemExit):
        build_evalset.build_eval_set()


def test_smoke_data_survives_dedup(tmp_path, monkeypatch):
    from scripts import make_smoke_data

    raw = tmp_path / "smoke_raw.jsonl"
    monkeypatch.setattr(make_smoke_data, "RAW_DATA", str(raw))
    monkeypatch.setattr(make_smoke_data, "ensure_dirs", lambda: None)
    make_smoke_data.main(32)

    stats = build_dataset.build(str(raw), str(tmp_path / "cleaned.jsonl"))
    assert stats["after_quality_gate"] == 32
    assert stats["after_dedup"] == 32, "冒烟数据不应被去重误杀，否则流水线样本不足"
