"""敏感信息（PII）识别与脱敏：手机号、身份证号、银行卡号、邮箱。"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PIIHit:
    kind: str
    start: int
    end: int
    masked: str


# 顺序有意义：先匹配长的（身份证、银行卡），再匹配短的（手机号），避免长号码被拆开匹配
_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("id_card", re.compile(
        r"(?<![0-9Xx])[1-9]\d{5}(?:19|20)\d{2}"
        r"(?:0[1-9]|1[0-2])(?:[0-2]\d|3[01])\d{3}[\dXx](?![0-9Xx])"
    )),
    ("bank_card", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")),
    ("phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
)

_MASK = {"id_card": "[身份证号]", "bank_card": "[银行卡号]", "phone": "[手机号]", "email": "[邮箱]"}


def find_pii(text: str) -> list[PIIHit]:
    """找出文本中所有敏感信息。"""
    hits: list[PIIHit] = []
    taken: list[tuple[int, int]] = []

    def overlaps(s: int, e: int) -> bool:
        return any(s < b and a < e for a, b in taken)

    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            if overlaps(m.start(), m.end()):
                continue
            taken.append((m.start(), m.end()))
            hits.append(PIIHit(kind, m.start(), m.end(), _MASK[kind]))
    return hits


def mask_pii(text: str) -> tuple[str, int]:
    """把敏感信息替换为占位符，返回 (脱敏后文本, 命中数量)。"""
    hits = find_pii(text)
    for hit in sorted(hits, key=lambda h: h.start, reverse=True):
        text = text[: hit.start] + hit.masked + text[hit.end:]
    return text, len(hits)


def contains_pii(text: str) -> bool:
    return bool(find_pii(text))
