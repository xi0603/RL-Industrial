"""
实验对比：扫描 outputs/ 下的每组实验，加上默认的 PPO / GRPO 模型，统一与 SFT 基线比较。

结论由数据决定，不预先假定哪种算法更好。
"""
import argparse
import json
from pathlib import Path

from config import (
    GRPO_MODEL_PATH,
    LOG_DIR,
    OUTPUT_DIR,
    PPO_MODEL_PATH,
    SFT_MODEL_PATH,
    ensure_dirs,
)
from evaluation.run_eval import compare_models, is_adapter, make_judge


def discover_candidates() -> dict[str, str]:
    """每个含 LoRA 适配器的输出目录算一组实验，目录名作为实验名。"""
    candidates = {}
    for path in sorted(Path(OUTPUT_DIR).iterdir()) if Path(OUTPUT_DIR).exists() else []:
        if path.is_dir() and is_adapter(path):
            candidates[path.name] = str(path)
    for name, path in (("PPO", PPO_MODEL_PATH), ("GRPO", GRPO_MODEL_PATH)):
        if Path(path).exists() and name not in candidates:
            candidates[name] = path
    return candidates


def conclude(report: dict) -> str:
    judged = {n: e["judge_vs_baseline"] for n, e in report["models"].items()
              if "judge_vs_baseline" in e}
    significant = {n: j for n, j in judged.items() if j["significant"]}
    if not judged:
        return "评审模型未启用，本次只有参考指标，不能给出优劣结论"
    if not significant:
        return "没有任何候选模型相对基线的差异在统计上显著"
    better = {n: j for n, j in significant.items() if j["win_rate"] > 0.5}
    worse = [n for n in significant if n not in better]
    if not better:
        return f"以下模型相对基线显著变差: {', '.join(worse)}"
    best = max(better, key=lambda n: better[n]["win_rate"])
    message = f"相对基线有显著提升的模型: {', '.join(better)}；其中评审胜率最高的是 {best}"
    if worse:
        message += f"；显著变差的模型: {', '.join(worse)}"
    return message


def main(extra: list[str]):
    ensure_dirs()
    candidates = discover_candidates()
    for item in extra:          # 形如 name=path
        name, path = item.split("=", 1)
        candidates[name] = path
    if not candidates:
        raise SystemExit("outputs/ 下没有实验结果，请先运行 scripts/sweep_grpo.sh")
    report = compare_models(SFT_MODEL_PATH, candidates, make_judge())
    report["conclusion"] = conclude(report)

    out = Path(LOG_DIR) / "comparison_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"对比了 {len(candidates)} 组实验，共 {report['n_questions']} 个评测问题")
    for name, entry in report["models"].items():
        judged = entry.get("judge_vs_baseline")
        line = (f"评审胜率 {judged['win_rate']:.1%}（Holm 校正 p={judged['p_value_adjusted']:.4f}）"
                if judged else "评审未启用")
        print(f"  {name}: {line}  奖励模型参考分 {entry['rm_score']}")
    print(f"结论: {report['conclusion']}")
    print(f"完整报告: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("extra", nargs="*", help="额外指定的实验，形如 name=模型目录")
    main(parser.parse_args().extra)
