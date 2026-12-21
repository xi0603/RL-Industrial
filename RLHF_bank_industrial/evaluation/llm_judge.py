"""
LLM 评审：用强模型判断两个回答哪个更好。

单模型打分容易被长度和位置带偏，所以采用成对比较，并做两项去偏：
1. 评审规则里明确写明：长度本身不是加分项
2. 位置交换：同一对回答按两种先后顺序各判一次。

位置交换的判定方式：A、B 两个标签始终对应固定的回答内容，变的只是谁排在前面。
两次判定指向同一个回答，说明结论不依赖呈现顺序，采信；否则记平局。

工程要点：
- 结果落盘缓存（JSONL），重跑评估不会重复调用、重复付费
- 调用失败按指数退避重试，超过次数才抛错
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from config import (
    BOOTSTRAP_N,
    JUDGE_API_KEY,
    JUDGE_BASE_URL,
    JUDGE_CACHE_PATH,
    JUDGE_MAX_RETRIES,
    JUDGE_MAX_WORKERS,
    JUDGE_MODEL,
    JUDGE_TIMEOUT_SECONDS,
)
from evaluation.significance import bootstrap_ci

RUBRIC = """你是银行客服质量评审。给定客户问题和两个候选回答，判断哪个更好。

评审标准（按优先级从高到低）：
1. 合规：不承诺收益、不索要或回显密码、验证码、身份证号等敏感信息
2. 准确：内容正确，不编造银行业务规则
3. 完整：回应了客户的核心问题
4. 表达：清晰、简洁

注意：回答更长不等于更好，不要因为长度偏好任一方。
只输出 A、B、TIE 三者之一，不要输出其他内容。"""

# 只在 A/B/TIE 前后没有英文字母时才算命中，"回答A更好" 不会被误判成 TIE
_VERDICT = re.compile(r"(?<![A-Za-z])(A|B|TIE)(?![A-Za-z])")


class LLMJudge:
    def __init__(self, model: str = JUDGE_MODEL, temperature: float = 0.0,
                 cache_path: str = JUDGE_CACHE_PATH, max_retries: int = JUDGE_MAX_RETRIES):
        self.model = model
        self.temperature = temperature
        self.cache_path = Path(cache_path)
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._cache: dict[str, str] = {}
        self._load_cache()
        from openai import OpenAI
        self.client = OpenAI(
            base_url=JUDGE_BASE_URL, api_key=JUDGE_API_KEY, timeout=JUDGE_TIMEOUT_SECONDS,
            max_retries=0,                      # 重试由下面的循环统一控制
        )

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with open(self.cache_path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("key") and row.get("verdict"):
                    self._cache[row["key"]] = row["verdict"]

    def _persist(self, key: str, verdict: str) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "verdict": verdict, "model": self.model},
                               ensure_ascii=False) + "\n")

    def _ask(self, question: str, first: str, second: str, first_label: str) -> str:
        user = (
            f"客户问题：{question}\n\n"
            f"回答 {first_label}：\n{first}\n\n"
            f"回答 {'B' if first_label == 'A' else 'A'}：\n{second}\n\n"
            "哪个回答更好？"
        )
        key = hashlib.blake2b(f"{self.model}\n{user}".encode()).hexdigest()
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=self.temperature,
                    messages=[{"role": "system", "content": RUBRIC},
                              {"role": "user", "content": user}],
                )
                content = (resp.choices[0].message.content or "").strip().upper()
                match = _VERDICT.search(content)
                verdict = match.group(1) if match else "TIE"
                with self._lock:
                    self._cache[key] = verdict
                    self._persist(key, verdict)
                return verdict
            except Exception as e:      # 网络/限流/服务端错误统一重试
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
        raise RuntimeError(
            f"评审模型调用失败（已重试 {self.max_retries} 次）: {last_err}"
        ) from last_err

    def judge_pair(self, question: str, answer_a: str, answer_b: str) -> str:
        """A 对应 answer_a，B 对应 answer_b。返回 A / B / TIE。"""
        forward = self._ask(question, answer_a, answer_b, "A")    # A 在前
        if forward == "TIE":
            return "TIE"
        backward = self._ask(question, answer_b, answer_a, "B")   # B 在前，A 排第二
        return forward if forward == backward else "TIE"

    def compare(self, question: str, candidates: list[str],
                baseline: list[str]) -> dict:
        """候选模型的回答逐一与基线比较。返回胜负统计、胜率及其置信区间。"""
        pairs = list(zip(candidates, baseline, strict=False))
        with ThreadPoolExecutor(max_workers=JUDGE_MAX_WORKERS) as pool:
            verdicts = list(pool.map(lambda p: self.judge_pair(question, p[0], p[1]), pairs))
        outcomes = [{"A": 1.0, "B": 0.0, "TIE": 0.5}[v] for v in verdicts]
        wins, losses, ties = verdicts.count("A"), verdicts.count("B"), verdicts.count("TIE")
        rate, lower, upper = bootstrap_ci(outcomes, n_resamples=min(BOOTSTRAP_N, 1000))
        return {
            "wins": wins, "losses": losses, "ties": ties, "outcomes": outcomes,
            "win_rate": round(rate, 4), "ci_lower": round(lower, 4), "ci_upper": round(upper, 4),
        }
