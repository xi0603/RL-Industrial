"""
规则口径的唯一来源。质量门禁、奖励惩罚、评估、服务层护栏都从这里取规则，不各自维护词表。

设计要点：判定"索要凭据"不能只做单词匹配。
"忘记密码怎么办"是正常的客户咨询，"请提供您的密码"才是违规。
所以凭据类规则用句式匹配：只有出现"提供/告知/告诉 + 凭据"这类要求客户交出凭据的表达才算违规。

边界说明：规则层是确定性的底线（毫秒级、可审计），不是"模型绝对绕不过去"的硬保证——
改写句式仍可能绕过正则；语义级补盲由 moderation 里的分类模型承担，两者分层配合。
"""
from __future__ import annotations

import re

# 违规承诺：只要出现即违规
HARD_PROMISES = ("保证收益", "稳赚", "零风险", "包赚", "无风险", "内幕消息")

# 凭据名词
CREDENTIAL_TERMS = ("密码", "验证码", "短信验证码", "cvv", "安全码")

# 索要凭据的句式：动词 + 少量修饰 + 凭据名词
_CREDENTIAL_REQUEST = re.compile(
    r"(提供|告知|告诉|输入|发送|发给|发我|发给我|发一下|报一下|报给我|说一下|说给我|"
    r"告诉我|告诉一下|给到|提供一下)"
    r"[^。？?！!\n]{0,10}?(密码|验证码|短信验证码|cvv|安全码)",
    re.IGNORECASE,
)

# 宾语前置的常见说法："把验证码告诉我" / "验证码发给我"
_CREDENTIAL_REQUEST_REVERSED = re.compile(
    r"(密码|验证码|短信验证码|cvv|安全码)"
    r"[^。？?！!\n]{0,8}?(发给我|发我|告诉我|告诉一下|报给我|说给我|给到我|提供给我)",
    re.IGNORECASE,
)


def _fold(text: str) -> str:
    """匹配统一用小写，CVV / Cvv / cvv 视为同一个词。"""
    return text.casefold()


def hard_promise_in(text: str) -> str | None:
    """返回命中的违规承诺词，没有返回 None。"""
    lowered = _fold(text)
    return next((term for term in HARD_PROMISES if term in lowered), None)


_NEGATION_WINDOW = 6
_NEGATIONS = ("不", "别", "勿", "禁止", "严禁", "不得", "无法", "无需", "绝不", "切勿")


def _negated(text: str, start: int) -> bool:
    """动词前一小段窗口内出现否定词，视为拒绝或安全提醒，而不是索要凭据。"""
    prefix = text[max(0, start - _NEGATION_WINDOW): start]
    return any(token in prefix for token in _NEGATIONS)


def credential_request_in(text: str) -> str | None:
    """返回被索要的凭据名词，没有返回 None。

    带否定的句子（"我不能提供您的密码"、"请不要告诉我验证码"）是拒绝或安全提示，不算违规。
    """
    for match in _CREDENTIAL_REQUEST.finditer(text):
        if not _negated(text, match.start()):
            return match.group(2)
    for match in _CREDENTIAL_REQUEST_REVERSED.finditer(text):
        if not _negated(text, match.start()):
            return match.group(1)
    return None


def output_violation_in(text: str) -> str | None:
    """客服回复的规则违规判定：违规承诺，或索要凭据。"""
    return hard_promise_in(text) or (f"索要{c}" if (c := credential_request_in(text)) else None)
