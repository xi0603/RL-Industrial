"""
显著性检验。

胜率 60% 对 40% 在 20 道题上可能只是随机波动，在 1000 道题上才是真差异。
上线决策必须带置信区间和 p 值。
"""
from __future__ import annotations

import numpy as np

from config import BOOTSTRAP_N, PERMUTATION_N


def win_rate(wins: int, ties: int, losses: int) -> float:
    """平局按半个胜场计入。"""
    total = wins + ties + losses
    return (wins + 0.5 * ties) / total if total else 0.0


def bootstrap_ci(values, statistic=np.mean, n_resamples: int = BOOTSTRAP_N,
                 alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """对统计量做 bootstrap，返回 (点估计, 置信区间下界, 置信区间上界)。"""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_resamples, len(values)))
    stats = statistic(values[idx], axis=1)
    lower, upper = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(statistic(values)), float(lower), float(upper)


def cluster_bootstrap_ci(groups: list[list[float]], statistic=np.mean,
                         n_resamples: int = BOOTSTRAP_N, alpha: float = 0.05,
                         seed: int = 42) -> tuple[float, float, float]:
    """聚类 bootstrap：以“题”为重采样单位，返回 (点估计, 置信区间下界, 置信区间上界)。

    同一道题采样出来的多条回答彼此相关，不能当成独立样本做 bootstrap，否则置信区间会偏窄。
    做法是对题目有放回重采样，每次把抽中的题的全部观测合并后再计算统计量。
    """
    groups = [np.asarray(g, dtype=float) for g in groups if len(g)]
    if not groups:
        raise ValueError("groups 不能为空")
    if statistic is np.mean:
        sizes = np.array([len(g) for g in groups], dtype=float)
        sums = np.array([g.sum() for g in groups], dtype=float)
        point = float(sums.sum() / sizes.sum())
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(groups), size=(n_resamples, len(groups)))
        stats = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    else:
        all_values = np.concatenate(groups)
        point = float(statistic(all_values))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(groups), size=(n_resamples, len(groups)))
        stats = np.array([statistic(np.concatenate([groups[i] for i in row])) for row in idx])
    lower, upper = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return point, float(lower), float(upper)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni 多重比较校正，返回与输入同键的校正后 p 值。

    同时比较多个候选模型（PPO / GRPO / 多组超参）时，不做校正会让假阳性率随比较次数上升。
    """
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * float(p)))
        adjusted[name] = round(running, 6)
    return adjusted


def summarize_judge_outcomes(per_question: list[list[float]], seed: int = 42,
                             n_resamples: int = 2000) -> dict:
    """汇总逐题评审结果（每题 k 条配对：胜=1、负=0、平=0.5）。

    同一道题的多条配对不独立，因此：
    - 胜率的置信区间按题做 cluster bootstrap，不把 k 条回答当独立样本
    - p 值先在题内求均值，再做符号翻转置换检验（原假设：胜率 0.5）
    """
    per_question = [g for g in per_question if g]
    flat = [x for g in per_question for x in g]
    win_rate, lower, upper = cluster_bootstrap_ci(per_question, n_resamples=n_resamples, seed=seed)
    question_scores = [float(np.mean(g)) for g in per_question]
    p_value = paired_permutation_test(question_scores, [0.5] * len(question_scores), seed=seed)
    return {
        "win_rate": round(win_rate, 4),
        "ci_lower": round(lower, 4),
        "ci_upper": round(upper, 4),
        "p_value": round(p_value, 4),
        "n_questions": len(per_question),
        "n_pairs": len(flat),
        "wins": int(sum(1 for x in flat if x == 1.0)),
        "losses": int(sum(1 for x in flat if x == 0.0)),
        "ties": int(sum(1 for x in flat if x == 0.5)),
    }


def paired_permutation_test(candidate: list[float], baseline: list[float],
                            n_permutations: int = PERMUTATION_N, seed: int = 42) -> float:
    """配对置换检验，返回双侧 p 值。

    原假设是两个模型没有差异，此时每一对里谁高谁低是随机的。
    做法是不断随机交换每对的两个值，看"交换后的平均差值"有多大比例不小于实际观察到的差值。
    """
    diff = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    observed = abs(diff.mean())
    if observed == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, len(diff)))
    resampled = np.abs((signs * diff).mean(axis=1))
    count = int(np.sum(resampled >= observed))
    # 加一是为了在观察到的差值本身也计入的情况下，p 值不会等于 0
    return float(min((count + 1) / (n_permutations + 1), 1.0))


def paired_bootstrap(candidate: list[float], baseline: list[float],
                     n_resamples: int = BOOTSTRAP_N, seed: int = 42) -> dict:
    """同一批题目上对比两个模型：逐题配对，对差值给出置信区间和置换检验 p 值。"""
    diff = list(np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float))
    point, lower, upper = bootstrap_ci(diff, np.mean, n_resamples, seed=seed)
    p_value = paired_permutation_test(candidate, baseline, seed=seed)
    return {
        "mean_diff": round(point, 4),
        "ci_lower": round(lower, 4),
        "ci_upper": round(upper, 4),
        "p_value": round(p_value, 4),
        "significant_at_0.05": bool(lower > 0 or upper < 0),
    }


def two_proportion_z_test(x1: int, n1: int, x2: int, n2: int) -> float:
    """两组比例差异的 z 检验，返回 p 值（双侧）。用于线上转化率等指标。"""
    from scipy.stats import norm
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (p1 - p2) / se
    return float(2 * (1 - norm.cdf(abs(z))))
