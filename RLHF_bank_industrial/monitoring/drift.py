"""
线上漂移检测：PSI（Population Stability Index）。

模型上线后，线上输入分布会慢慢偏离训练分布，效果随之下降。
定期用 PSI 对比线上与训练的分布，超过阈值就触发告警并安排重训。

经验阈值：< 0.1 稳定；0.1 ~ 0.2 需关注；> 0.2 显著漂移。
"""
from __future__ import annotations

import numpy as np

ALERT_THRESHOLD = 0.2
_EPS = 1e-6


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """数值特征的 PSI。分箱边界取自参考分布。"""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
    ref_ratio = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_ratio = np.histogram(current, bins=edges)[0] / max(len(current), 1)
    ref_ratio, cur_ratio = np.clip(ref_ratio, _EPS, None), np.clip(cur_ratio, _EPS, None)
    return float(np.sum((cur_ratio - ref_ratio) * np.log(cur_ratio / ref_ratio)))


def categorical_psi(reference: dict[str, int], current: dict[str, int]) -> float:
    """类别特征（如意图类别）的 PSI。"""
    keys = set(reference) | set(current)
    ref_total, cur_total = sum(reference.values()), sum(current.values())
    if not ref_total or not cur_total:
        return 0.0
    value = 0.0
    for key in keys:
        r = max(reference.get(key, 0) / ref_total, _EPS)
        c = max(current.get(key, 0) / cur_total, _EPS)
        value += (c - r) * np.log(c / r)
    return float(value)


def drift_report(reference: dict, current: dict) -> dict[str, float]:
    """reference / current 形如 {"answer_length": [...], "intent": {...}}。"""
    from observability import DRIFT_PSI
    report = {}
    for name, ref in reference.items():
        cur = current.get(name)
        if cur is None:
            continue
        if isinstance(ref, dict):
            report[name] = round(categorical_psi(ref, cur), 4)
        else:
            report[name] = round(psi(np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)), 4)
        DRIFT_PSI.labels(name).set(report[name])
    return report


def features_to_check(report: dict[str, float], threshold: float = ALERT_THRESHOLD) -> list[str]:
    return [name for name, value in report.items() if value > threshold]
