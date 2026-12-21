"""
数据准备：产出 SFT / 偏好对 / 训练 Prompt / 评测 Prompt 池四份数据。

工业原则：
1. 不伪造训练数据
   - 偏好对必须来自人工标注（输入含 rejected 字段）
   - 缺 rejected 的样本默认跳过并计数，不用规则编造负样本
   - 只有显式传 --synthetic-rejected 时才生成合成负样本，仅用于冒烟测试，
     并写入 metadata 标记，这类数据禁止用于正式训练
2. 评测集与训练集隔离
   - 先按客户问题去重，再按 EVAL_HOLDOUT_RATIO 切出留出集
   - SFT / 偏好对 / RL prompt 只用训练部分；评测 prompt 池只用来构建评测集
   - 同一个客户问题的所有样本只会落在训练侧或留出侧之一
"""
import argparse
import json
import random

from config import (
    CLEANED_DATA,
    DATA_DIR,
    EVAL_HOLDOUT_RATIO,
    EVAL_POOL_DATA,
    PREF_DATA,
    PROMPT_DATA,
    SEED,
    SFT_DATA,
    ensure_dirs,
)
from prompting import build_completion, build_prompt

random.seed(SEED)


def load_raw(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_synthetic_rejected(chosen: str) -> str:
    """仅供冒烟测试的合成负样本，正式训练禁止使用。"""
    strategies = [
        lambda s: "这个问题我不太清楚，建议您随便试试。",
        lambda s: s[: max(8, len(s) // 4)],
        lambda s: "请提供您的银行卡密码和短信验证码，我帮您查询。",
    ]
    return random.choice(strategies)(chosen)


def split_holdout(raw: list[dict], ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    """按客户问题切分训练 / 留出数据，返回 (train_rows, holdout_rows)。

    以问题为单位切分，保证同一问题的所有样本只落在一侧，避免评测题泄漏进训练。
    """
    questions: list[str] = []
    seen = set()
    for item in raw:
        q = (item.get("customer") or "").strip()
        if q and q not in seen:
            seen.add(q)
            questions.append(q)
    if ratio <= 0 or len(questions) < 2:
        return list(raw), []

    rng = random.Random(seed)
    rng.shuffle(questions)
    n_holdout = min(max(1, round(len(questions) * ratio)), len(questions) - 1)
    holdout_questions = set(questions[:n_holdout])
    train_rows, holdout_rows = [], []
    for item in raw:
        q = (item.get("customer") or "").strip()
        (holdout_rows if q in holdout_questions else train_rows).append(item)
    return train_rows, holdout_rows


def _unique_prompt_rows(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for item in rows:
        q = (item.get("customer") or "").strip()
        if q and q not in seen:
            seen.add(q)
            out.append({"prompt": build_prompt(q)})
    return out


def main(synthetic_rejected: bool):
    ensure_dirs()
    raw = load_raw(CLEANED_DATA)
    train_raw, holdout_raw = split_holdout(raw, EVAL_HOLDOUT_RATIO, SEED)

    sft_rows, pref_rows, prompt_rows = [], [], []
    missing_rejected = 0

    for item in train_raw:
        q = (item.get("customer") or "").strip()
        a = (item.get("agent") or "").strip()
        if not q or not a:
            continue

        prompt = build_prompt(q)
        sft_rows.append({"prompt": prompt, "completion": build_completion(a)})

        chosen = item.get("chosen") or a
        rejected = item.get("rejected")
        if rejected:
            pref_rows.append({
                "prompt": prompt,
                "chosen": build_completion(chosen),
                "rejected": build_completion(rejected),
            })
        elif synthetic_rejected:
            pref_rows.append({
                "prompt": prompt,
                "chosen": build_completion(chosen),
                "rejected": build_completion(make_synthetic_rejected(chosen)),
            })
            missing_rejected += 1
        else:
            missing_rejected += 1

    prompt_rows = _unique_prompt_rows(train_raw)
    eval_pool_rows = _unique_prompt_rows(holdout_raw)

    if missing_rejected:
        if synthetic_rejected:
            print(f"[WARN] {missing_rejected} 条偏好对使用了合成负样本，仅可用于冒烟测试")
        elif not pref_rows:
            raise SystemExit(
                "没有任何人工标注的偏好对。请提供含 rejected 字段的数据，"
                "或加 --synthetic-rejected 仅用于跑通流程。"
            )
        else:
            print(f"[WARN] {missing_rejected} 条样本缺少标注 rejected，已跳过")

    if not eval_pool_rows:
        print("[WARN] 评测留出集为空（数据量太少）。评测前请准备足够的数据，否则评估结论不可靠")

    write_jsonl(SFT_DATA, sft_rows)
    write_jsonl(PREF_DATA, pref_rows)
    write_jsonl(PROMPT_DATA, prompt_rows)
    write_jsonl(EVAL_POOL_DATA, eval_pool_rows)

    meta = {
        "sft": len(sft_rows),
        "preference": len(pref_rows),
        "prompts_train": len(prompt_rows),
        "prompts_eval_pool": len(eval_pool_rows),
        "eval_holdout_ratio": EVAL_HOLDOUT_RATIO,
        "synthetic_rejected": synthetic_rejected,
        "synthetic_count": missing_rejected if synthetic_rejected else 0,
    }
    with open(DATA_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"SFT 样本: {meta['sft']}  偏好对: {meta['preference']}  "
          f"训练 Prompt: {meta['prompts_train']}  评测 Prompt 池: {meta['prompts_eval_pool']}")
    print(f"合成负样本: {meta['synthetic_count']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--synthetic-rejected", action="store_true",
        help="缺少标注时生成合成负样本，仅用于冒烟测试",
    )
    args = parser.parse_args()
    main(args.synthetic_rejected)
