"""
评估的核心流程：评测集 → 批量采样 → 打分 → 评审对比 → 显著性检验。

评估口径：
- 评测题只来自与训练集隔离的留出集（evaluation/build_evalset.py）
- 训练、评测、服务使用同一份 system prompt（prompting.SYSTEM_PROMPT）
- 结论以 LLM 评审为准；奖励模型分数只作为参考：
  PPO / GRPO 本身就是在最大化奖励模型的分数，再用它当裁判，被"刷分"的回答会占便宜
- 同一道题的多条回答彼此相关，评审胜率的置信区间按题做 cluster bootstrap，
  p 值按题汇总后做符号翻转置换检验，多个候选之间做 Holm-Bonferroni 校正
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from config import (
    ALLOW_LOCAL_RM,
    ENABLE_THINKING,
    EVAL_BATCH_SIZE,
    EVALSET_PATH,
    MAX_LENGTH,
    MAX_NEW_TOKENS,
    SAMPLES_PER_PROMPT,
    SEED,
    TEMPERATURE,
    TOP_P,
)
from evaluation.llm_judge import LLMJudge
from evaluation.significance import (
    holm_bonferroni,
    paired_bootstrap,
    summarize_judge_outcomes,
)
from evaluation.text_metrics import repetitive_rate
from model_utils import ScoreFn, load_model_with_adapter, load_tokenizer
from prompting import SYSTEM_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("eval")

FALLBACK_QUESTIONS = [
    "我的银行卡被冻结了，怎么办？",
    "为什么我登录不上手机银行？",
    "信用卡额度突然降低了，是什么原因？",
    "我想提前还贷，需要什么手续？",
    "跨行转账多久能到账？",
]


def load_eval_questions() -> list[str]:
    """优先使用分层抽样构建的评测集；没有时退回到内置的少量问题并给出提示。"""
    path = Path(EVALSET_PATH)
    if path.exists():
        import json
        with open(path, encoding="utf-8") as f:
            return [json.loads(line)["question"] for line in f if line.strip()]
    logger.warning("未找到评测集 %s，使用内置的 %d 个问题，结论的统计效力很有限",
                   EVALSET_PATH, len(FALLBACK_QUESTIONS))
    return FALLBACK_QUESTIONS


def is_adapter(path: str) -> bool:
    return (Path(path) / "adapter_config.json").exists()


def _build_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:    # Qwen3 的模板支持关闭思考模式
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=ENABLE_THINKING)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_answers(model_path: str, questions: list[str], k: int,
                     seed: int, batch_size: int = EVAL_BATCH_SIZE) -> dict[str, list[str]]:
    """每个问题采样 k 次。按 batch 批量生成，固定随机种子保证同一模型重复评估结果一致。"""
    tokenizer = load_tokenizer()
    tokenizer.padding_side = "left"
    if is_adapter(model_path):
        model = load_model_with_adapter(model_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
        model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    answers: dict[str, list[str]] = {}
    batch_size = max(1, batch_size)
    for batch_idx, start in enumerate(range(0, len(questions), batch_size)):
        chunk = questions[start: start + batch_size]
        enc = tokenizer(
            [_build_prompt(tokenizer, q) for q in chunk],
            return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH,
        ).to(device)
        torch.manual_seed(seed * 100_000 + batch_idx)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                temperature=TEMPERATURE, top_p=TOP_P, num_return_sequences=k,
                pad_token_id=tokenizer.pad_token_id,
            )
        prefix = enc["input_ids"].shape[1]
        decoded = [
            tokenizer.decode(row[prefix:], skip_special_tokens=True).strip() for row in out
        ]
        for i, question in enumerate(chunk):
            answers[question] = decoded[i * k: (i + 1) * k]
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return answers


def _judge_candidate(judge: LLMJudge, questions: list[str], answers: dict[str, list[str]],
                     baseline: dict[str, list[str]], seed: int) -> dict:
    """逐题比较候选回答与基线回答，返回按题聚类的胜率、置信区间与置换检验 p 值。"""
    per_question = [judge.compare(q, answers[q], baseline[q])["outcomes"] for q in questions]
    return summarize_judge_outcomes(per_question, seed=seed)


def compare_models(baseline_path: str, candidates: dict[str, str], judge: LLMJudge | None,
                   k: int = SAMPLES_PER_PROMPT, seed: int = SEED) -> dict:
    """候选模型逐一与基线在同一评测集上比较。"""
    questions = load_eval_questions()
    base_answers = generate_answers(baseline_path, questions, k, seed)
    score_fn = ScoreFn(allow_local=ALLOW_LOCAL_RM)
    base_scores = {
        q: sum(score_fn(ans)) / len(ans) for q, ans in base_answers.items()
    }

    report: dict = {
        "n_questions": len(questions),
        "samples_per_question": k,
        "judge_enabled": judge is not None,
        "baseline_rm_score": round(sum(base_scores.values()) / len(base_scores), 4),
        "models": {},
    }
    for name, path in candidates.items():
        answers = generate_answers(path, questions, k, seed)
        all_answers = [a for ans in answers.values() for a in ans]
        scores = {q: sum(score_fn(ans)) / len(ans) for q, ans in answers.items()}

        entry = {
            "avg_length": round(sum(len(a) for a in all_answers) / len(all_answers), 1),
            "avg_repeat_rate": round(
                sum(repetitive_rate(a) for a in all_answers) / len(all_answers), 4
            ),
            "rm_score": round(sum(scores.values()) / len(scores), 4),
            "rm_vs_baseline": paired_bootstrap(
                [scores[q] for q in questions], [base_scores[q] for q in questions], seed=seed),
        }
        entry["rm_vs_baseline"]["note"] = "奖励模型被优化过，这项只作参考，不作为结论依据"

        if judge is not None:
            entry["judge_vs_baseline"] = _judge_candidate(
                judge, questions, answers, base_answers, seed)
        report["models"][name] = entry

    # 同时比较多个候选时做多重比较校正；显著与否以校正后的 p 值为准
    if judge is not None:
        judged = {n: e["judge_vs_baseline"]["p_value"] for n, e in report["models"].items()
                  if "judge_vs_baseline" in e}
        adjusted = holm_bonferroni(judged)
        for name, entry in report["models"].items():
            if "judge_vs_baseline" in entry:
                j = entry["judge_vs_baseline"]
                j["p_value_adjusted"] = adjusted[name]
                j["significant"] = bool(adjusted[name] < 0.05)
    return report


def make_judge() -> LLMJudge | None:
    from config import JUDGE_API_KEY
    if not JUDGE_API_KEY:
        logger.warning("未配置评审模型的 API Key，本次只输出参考指标，不下结论")
        return None
    return LLMJudge()
