"""
数据管线：脱敏 → 质量门禁 → 去重 → 标注一致性检查 → 落盘并生成数据卡。

输入是原始日志，输出是清洗后的数据文件，交给 prepare_data.py 构造训练样本。
每一步都记录样本数量，产出 dataset_card.json，任何一份训练集都能追溯它是怎么来的。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 支持直接运行脚本

from config import CLEANED_DATA, DATASET_CARD_PATH, RAW_DATA
from guardrails.pii import mask_pii
from guardrails.policies import hard_promise_in

SHINGLE_K = 5          # 字符 k-gram
N_PERMUTATIONS = 128
N_BANDS = 16
NEAR_DUP_THRESHOLD = 0.9
MIN_QUERY_LENGTH = 3
MIN_ANSWER_LENGTH = 5
MAX_ANSWER_LENGTH = 2000


def quality_gate(item: dict) -> str | None:
    """返回不通过原因；通过返回 None。"""
    q = (item.get("customer") or "").strip()
    a = (item.get("agent") or "").strip()
    if len(q) < MIN_QUERY_LENGTH or len(a) < MIN_ANSWER_LENGTH:
        return "过短"
    if len(a) > MAX_ANSWER_LENGTH:
        return "过长"
    if hard_promise_in(a):
        return "客服话术含违规承诺"
    return None


def _shingles(text: str) -> set[str]:
    text = re.sub(r"\s+", "", text)
    return {text[i: i + SHINGLE_K] for i in range(max(1, len(text) - SHINGLE_K + 1))}


def _unit_hash(shingle: str, seed: int) -> int:
    """带密钥的 blake2b：不同密钥给出相互独立的哈希，构成标准哈希族。"""
    key = seed.to_bytes(2, "big")
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), key=key, digest_size=8).digest(),
                          "big")


def _minhash(shingles: set[str]) -> list[int]:
    return [min(_unit_hash(s, seed) for s in shingles) for seed in range(N_PERMUTATIONS)]


def _bands(signature: list[int]) -> list[tuple]:
    rows = N_PERMUTATIONS // N_BANDS
    return [tuple(signature[i * rows:(i + 1) * rows]) for i in range(N_BANDS)]


class NearDeduper:
    """MinHash + LSH 近似去重。两段文本 k-gram Jaccard 相似度高于阈值时视为重复。"""

    def __init__(self):
        self.buckets: dict[tuple, list[int]] = defaultdict(list)
        self.signatures: list[list[int]] = []

    def is_duplicate(self, text: str) -> bool:
        sig = _minhash(_shingles(text))
        candidates = set()
        for band in _bands(sig):
            candidates.update(self.buckets[band])
        for idx in candidates:
            similarity = sum(
                x == y for x, y in zip(sig, self.signatures[idx], strict=False)
            ) / len(sig)
            if similarity >= NEAR_DUP_THRESHOLD:
                return True
        for band in _bands(sig):
            self.buckets[band].append(len(self.signatures))
        self.signatures.append(sig)
        return False


def cohens_kappa(annotator_a: list[int], annotator_b: list[int]) -> float:
    """两位标注员对同一批偏好对的选择一致性。低于 0.4 说明标注规范不清晰。"""
    n = len(annotator_a)
    if n == 0:
        return 0.0
    observed = sum(a == b for a, b in zip(annotator_a, annotator_b, strict=False)) / n
    pa = sum(annotator_a) / n
    pb = sum(annotator_b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def build(raw_path: str = RAW_DATA, out_path: str = CLEANED_DATA) -> dict:
    with open(raw_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    stats = {"raw": len(rows)}

    # 1. 脱敏 + 质量门禁
    kept = []
    for row in rows:
        for key in ("customer", "agent", "chosen", "rejected"):
            if row.get(key):
                row[key], _ = mask_pii(row[key])
        if quality_gate(row) is None:
            kept.append(row)
    stats["after_quality_gate"] = len(kept)

    # 2. 精确去重 + 近似去重
    seen_hashes: set[str] = set()
    deduper = NearDeduper()
    deduped = []
    for row in kept:
        key = hashlib.blake2b(re.sub(r"\s+", "", row["customer"]).encode("utf-8")).hexdigest()
        if key in seen_hashes or deduper.is_duplicate(row["customer"] + row["agent"]):
            continue
        seen_hashes.add(key)
        deduped.append(row)
    stats["after_dedup"] = len(deduped)

    # 3. 标注一致性
    paired = [r for r in deduped if "chosen_a" in r and "chosen_b" in r]
    stats["inter_annotator_kappa"] = (
        round(cohens_kappa([int(r["chosen_a"]) for r in paired],
                           [int(r["chosen_b"]) for r in paired]), 4) if paired else None
    )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in deduped:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 4. 数据卡：来源文件哈希 + 各阶段数量，作为训练的血缘依据
    stats["source_sha256"] = hashlib.sha256(Path(raw_path).read_bytes()).hexdigest()
    stats["output_sha256"] = hashlib.sha256(Path(out_path).read_bytes()).hexdigest()
    with open(DATASET_CARD_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
