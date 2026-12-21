"""训练指标落盘：把 Trainer 的 log_history 摘要成 JSON，供报告脚本汇总。"""
from __future__ import annotations

import json
from pathlib import Path

from config import LOG_DIR


def summarize_history(history: list[dict] | None) -> dict[str, float]:
    """把 HF Trainer 的 log_history 压成一份最终指标。

    后出现的记录覆盖先出现的同名字段，只保留数值项；空历史返回空字典。
    """
    summary: dict[str, float] = {}
    for entry in history or []:
        if not isinstance(entry, dict):
            continue
        for key, value in entry.items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                summary[key] = float(value)
    return summary


def write_stage_metrics(stage: str, history: list[dict] | None,
                        extra: dict | None = None) -> Path:
    """写入 logs/<stage>_metrics.json，返回文件路径。"""
    payload: dict = {"stage": stage, "metrics": summarize_history(history)}
    if extra:
        payload.update(extra)
    path = Path(LOG_DIR) / f"{stage}_metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
