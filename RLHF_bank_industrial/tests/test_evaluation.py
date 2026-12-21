"""评估、奖励、数据管线的逻辑测试。"""
import numpy as np

from evaluation.significance import (
    bootstrap_ci,
    cluster_bootstrap_ci,
    holm_bonferroni,
    paired_bootstrap,
    paired_permutation_test,
    summarize_judge_outcomes,
    two_proportion_z_test,
    win_rate,
)


def test_平局按半场计():
    assert win_rate(7, 2, 1) == 0.8


def test_bootstrap区间包含点估计():
    values = list(np.random.default_rng(0).normal(10, 2, 200))
    point, lower, upper = bootstrap_ci(values, n_resamples=500)
    assert lower < point < upper


def test_无差异时不显著():
    scores = list(np.random.default_rng(1).normal(5, 1, 300))
    result = paired_bootstrap(scores, list(scores), n_resamples=500)
    assert result["p_value"] >= 0.05 and not result["significant_at_0.05"]


def test_稳定差异时显著():
    baseline = list(np.random.default_rng(1).normal(5, 1, 300))
    result = paired_bootstrap([x + 0.5 for x in baseline], baseline, n_resamples=500)
    assert result["p_value"] < 0.01 and result["ci_lower"] > 0


def test_置换检验对符号一致敏感():
    baseline = [float(x) for x in range(20)]
    # 20 对全部是候选更高：最小可达的 p 值约为 2 / 2^20
    assert paired_permutation_test([x + 1.0 for x in baseline], baseline) < 0.001
    # 只有 3 对时，无论差多大，p 值最小也只有 2 / 2^3 = 0.25，样本太少下不了结论
    assert paired_permutation_test([2.0, 3.0, 4.0], [1.0, 2.0, 3.0]) >= 0.2
    assert paired_permutation_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0


def test_比例z检验():
    assert two_proportion_z_test(300, 1000, 250, 1000) < 0.05
    assert two_proportion_z_test(300, 1000, 298, 1000) > 0.05


def test_中文重复率():
    from evaluation.text_metrics import repetitive_rate
    assert repetitive_rate("好的好的好的好的好的") > 0.5
    assert repetitive_rate("请携带身份证前往网点办理，具体以柜台规定为准。") < 0.2


def test_规则惩罚只罚索要凭据():
    from reward_shaping import rule_penalty, shape_reward
    assert rule_penalty("请提供您的银行卡密码") <= -5.0
    assert rule_penalty("忘记密码可以通过预留手机找回，这是足够长的一句话。") == 0.0
    total = shape_reward(1.0, "请提供您的银行卡密码")
    assert total.total == 1.0 + rule_penalty("请提供您的银行卡密码")


def test_重复惩罚比较的是上一轮客服回复():
    from reward_shaping import repetition_penalty
    history = [{"role": "assistant", "content": "请携带本人身份证前往网点办理相关业务。"},
               {"role": "user", "content": "好的"}]
    assert repetition_penalty("请携带本人身份证前往网点办理相关业务。", history) < 0.0


def test_质量门禁():
    from data_pipeline.build_dataset import quality_gate
    assert quality_gate({"customer": "卡冻结了", "agent": "请带身份证到网点"}) is None
    assert quality_gate({"customer": "卡", "agent": "请带身份证到网点"}) == "过短"
    assert quality_gate({"customer": "卡冻结了", "agent": "本产品保证收益"}) == "客服话术含违规承诺"
    assert quality_gate({
        "customer": "忘记密码怎么办", "agent": "请在登录页点击找回密码后重置。",
    }) is None


def test_近似去重():
    from data_pipeline.build_dataset import NearDeduper
    deduper = NearDeduper()
    assert deduper.is_duplicate("我想咨询一下房贷提前还款需要什么手续和材料") is False
    assert deduper.is_duplicate("我想咨询一下房贷提前还款需要什么手续和材料啊") is True


def test_标注一致性():
    from data_pipeline.build_dataset import cohens_kappa
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(cohens_kappa([1, 0, 1, 0], [0, 1, 0, 1]) + 1.0) < 1e-9


def test_漂移检测不丢弃范围外的样本():
    from monitoring.drift import psi
    reference = np.linspace(0, 1, 1000)
    current = np.linspace(0.5, 1.5, 1000)        # 一半落在参考范围之外
    reference_psi = psi(reference, reference)
    assert reference_psi < 1e-9
    assert psi(reference, current) > 0.5


def test_聚类bootstrap区间覆盖点估计():
    rng = np.random.default_rng(0)
    groups = [list(rng.normal(0.6, 0.2, 4)) for _ in range(60)]
    point, lower, upper = cluster_bootstrap_ci(groups, n_resamples=500)
    assert lower < point < upper


def test_聚类bootstrap比独立样本区间更保守():
    # 组内高度相关（整组同值）：有效样本量是题数而不是回答数，naive bootstrap 的区间会偏窄
    rng = np.random.default_rng(1)
    groups = [[float(v)] * 8 for v in rng.normal(0, 0.2, 40)]
    _, cl_low, cl_high = cluster_bootstrap_ci(groups, n_resamples=1000, seed=0)
    _, iid_low, iid_high = bootstrap_ci([g[0] for g in groups for _ in g], n_resamples=1000, seed=0)
    assert (cl_high - cl_low) > (iid_high - iid_low)


def test_评审汇总按题做显著性():
    # 20 道题，每题 4 条全胜：置换检验 p 值应远小于 0.05
    strong = [[1.0] * 4 for _ in range(20)]
    result = summarize_judge_outcomes(strong, seed=0, n_resamples=500)
    assert result["win_rate"] == 1.0
    assert result["ci_lower"] > 0.5
    assert result["p_value"] < 0.01
    assert result["n_questions"] == 20 and result["n_pairs"] == 80
    # 全平局：胜率 0.5，p 值 1
    ties = [[0.5] * 4 for _ in range(10)]
    flat = summarize_judge_outcomes(ties, seed=0, n_resamples=200)
    assert flat["win_rate"] == 0.5 and flat["p_value"] == 1.0


def test_holm_bonferroni校正():
    adjusted = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adjusted["a"] - 0.03) < 1e-9
    assert abs(adjusted["c"] - 0.06) < 1e-9
    assert abs(adjusted["b"] - 0.06) < 1e-9
    assert holm_bonferroni({}) == {}
