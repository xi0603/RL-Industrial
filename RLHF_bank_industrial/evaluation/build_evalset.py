"""
评测集构建：从留出的评测 prompt 池去重后按业务类别分层抽样，保证各类问题都有覆盖。

评测题只来自 EVAL_POOL_DATA（prepare_data 按问题留出的部分），
与训练用的 PROMPT_DATA 严格隔离，避免在训练题上评测。

只在线上流量里随机抽题，会让常见问题占满评测集，冷门业务的问题永远测不到。
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 支持直接运行脚本

from config import EVAL_POOL_DATA, EVALSET_PATH, EVALSET_SIZE
from prompting import extract_question

# 按关键词把问题归到业务类别，顺序即优先级
CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("账户与登录", ("登录", "冻结", "解锁", "密码错误", "账户")),
    ("转账汇款", ("转账", "到账", "汇款", "跨行", "限额")),
    ("贷款", ("贷款", "还贷", "利率", "提前还款", "房贷", "月供")),
    ("信用卡", ("信用卡", "额度", "账单", "分期", "还款日")),
    ("理财与存款", ("理财", "存款", "定期", "利息")),
)


def _normalize(text: str) -> str:
    return re.sub(r"[\s，。？?！!、,.]+", "", text).lower()


def _fingerprint(text: str) -> str:
    return hashlib.md5(_normalize(text).encode("utf-8")).hexdigest()


def classify(question: str) -> str:
    for name, keywords in CATEGORIES:
        if any(k in question for k in keywords):
            return name
    return "其他"


def build_eval_set(size: int = EVALSET_SIZE, seed: int = 42) -> dict:
    """从留出的评测 prompt 池构建评测集，返回各层抽样统计。"""
    pool_path = Path(EVAL_POOL_DATA)
    if not pool_path.exists():
        raise SystemExit(
            f"评测 prompt 池不存在: {pool_path}。请先运行 python prepare_data.py；"
            "评测集必须来自与训练集隔离的留出数据，不会从训练 prompt 中抽取。"
        )
    with open(pool_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    questions = [q for q in (extract_question(r.get("prompt", "")) for r in rows) if q]

    seen: set[str] = set()
    unique: list[str] = []
    for q in questions:
        fp = _fingerprint(q)
        if fp not in seen:
            seen.add(fp)
            unique.append(q)

    if not unique:
        raise SystemExit(f"评测 prompt 池为空: {pool_path}")

    groups: dict[str, list[str]] = defaultdict(list)
    for q in unique:
        groups[classify(q)].append(q)

    rng = random.Random(seed)
    # 按各类别占比分配名额；冷门类别至少给 5 条，保证有覆盖
    quota = {name: max(5, round(size * len(qs) / len(unique))) for name, qs in groups.items()}
    sampled = []
    for name, qs in groups.items():
        sampled += [{"category": name, "question": q}
                    for q in rng.sample(qs, min(quota[name], len(qs)))]
    rng.shuffle(sampled)

    Path(EVALSET_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(EVALSET_PATH, "w", encoding="utf-8") as f:
        for row in sampled:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = defaultdict(int)
    for row in sampled:
        stats[row["category"]] += 1
    return {"total": len(sampled), "unique_pool": len(unique), "per_category": dict(stats)}


if __name__ == "__main__":
    print(json.dumps(build_eval_set(), ensure_ascii=False, indent=2))
    print(f"评测集已写入 {EVALSET_PATH}")
