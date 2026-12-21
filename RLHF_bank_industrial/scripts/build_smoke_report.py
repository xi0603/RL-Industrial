"""把一次训练 + 评估产出的指标文件汇总成 Markdown 报告。

用法：
    python scripts/build_smoke_report.py                 # 输出到 logs/smoke_report.md

读取（存在哪些读哪些，缺失的标为未运行）：
- logs/sft_metrics.json / logs/reward_model_metrics.json /
  logs/grpo_metrics.json / logs/ppo_metrics.json
- logs/rm_eval_report.json
- logs/eval_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 支持直接运行脚本

from config import LOG_DIR


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _pct(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1%}"


def _metrics_table(metrics: dict) -> list[str]:
    if not metrics:
        return ["> 没有数值指标"]
    rows = ["| 指标 | 值 |", "|---|---|"]
    rows += [f"| {key} | {_fmt(value)} |" for key, value in sorted(metrics.items())]
    return rows


def build_report(log_dir: Path) -> str:
    sft = _load(log_dir / "sft_metrics.json")
    rm_eval = _load(log_dir / "rm_eval_report.json")
    rm_metrics = _load(log_dir / "reward_model_metrics.json")
    grpo = _load(log_dir / "grpo_metrics.json")
    ppo = _load(log_dir / "ppo_metrics.json")
    eval_report = _load(log_dir / "eval_report.json")

    lines = [
        "# 训练与评估报告",
        "",
        f"生成时间（UTC）: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
    ]

    lines += ["## 1. SFT", ""]
    if sft:
        lines += _metrics_table(sft.get("metrics", {})) + [""]
    else:
        lines += ["> 未找到 sft_metrics.json（该阶段未运行）", ""]

    lines += ["## 2. 奖励模型", ""]
    if rm_eval:
        lines += [
            "| 指标 | 值 |", "|---|---|",
            f"| eval_accuracy | {_fmt(rm_eval.get('eval_accuracy'))} |",
            f"| eval_loss | {_fmt(rm_eval.get('eval_loss'))} |",
            f"| mean_margin | {_fmt(rm_eval.get('mean_margin'))} |",
            "",
        ]
    elif rm_metrics:
        lines += _metrics_table(rm_metrics.get("metrics", {})) + [""]
    else:
        lines += ["> 未找到 rm_eval_report.json / reward_model_metrics.json（该阶段未运行）", ""]

    lines += ["## 3. 对齐训练", ""]
    for name, payload in (("GRPO", grpo), ("PPO", ppo)):
        lines += [f"### {name}", ""]
        if payload:
            lines += _metrics_table(payload.get("metrics", {})) + [""]
        else:
            lines += [f"> 未找到 {name.lower()}_metrics.json（该阶段未运行）", ""]

    lines += ["## 4. 评估（相对 SFT 基线）", ""]
    if not eval_report:
        lines += ["> 未找到 eval_report.json（该阶段未运行）", ""]
    else:
        lines += [
            f"- 评测题数: {eval_report.get('n_questions')}，每题采样: "
            f"{eval_report.get('samples_per_question')}",
            f"- 评审模型启用: {_fmt(bool(eval_report.get('judge_enabled')))}",
            f"- 基线 RM 参考分: {_fmt(eval_report.get('baseline_rm_score'))}",
            "",
            "| 模型 | LLM 评审胜率 | 95% CI（按题聚类） | 置换检验 p | "
            "Holm 校正 p | 显著 | RM 参考分 |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, entry in (eval_report.get("models") or {}).items():
            judged = entry.get("judge_vs_baseline") or {}
            lines.append(
                f"| {name} | {_pct(judged.get('win_rate'))} | "
                f"{_pct(judged.get('ci_lower'))} ~ {_pct(judged.get('ci_upper'))} | "
                f"{_fmt(judged.get('p_value'))} | {_fmt(judged.get('p_value_adjusted'))} | "
                f"{_fmt(bool(judged.get('significant')))} | {_fmt(entry.get('rm_score'))} |"
            )
        lines += [
            "",
            "> 说明：胜率 0.5 表示与基线持平；p 值为按题均值做的符号翻转置换检验，"
            "显著性以 Holm 校正后的 p 值为准。",
            "",
        ]
    return "\n".join(lines)


def main(out: str | None = None):
    log_dir = Path(LOG_DIR)
    report = build_report(log_dir)
    path = Path(out) if out else log_dir / "smoke_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n报告已写入: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None, help="输出路径，默认 logs/smoke_report.md")
    main(parser.parse_args().out)
