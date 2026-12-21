"""评估入口：PPO、GRPO 两个模型与 SFT 基线比较，报告写入 logs/eval_report.json。"""
import json
from pathlib import Path

from config import (
    GRPO_MODEL_PATH,
    LOG_DIR,
    PPO_MODEL_PATH,
    SFT_MODEL_PATH,
    ensure_dirs,
)
from evaluation.run_eval import compare_models, make_judge


def main():
    ensure_dirs()
    candidates = {name: path for name, path in
                  (("PPO", PPO_MODEL_PATH), ("GRPO", GRPO_MODEL_PATH)) if Path(path).exists()}
    if not candidates:
        raise SystemExit("没有找到训练好的候选模型，请先完成 PPO 或 GRPO 训练")
    report = compare_models(SFT_MODEL_PATH, candidates, make_judge())

    out = Path(LOG_DIR) / "eval_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"评测问题数: {report['n_questions']}  每题采样: {report['samples_per_question']}  "
          f"评审模型: {'已启用' if report['judge_enabled'] else '未启用'}")
    for name, entry in report["models"].items():
        judged = entry.get("judge_vs_baseline")
        verdict = (
            f"评审胜率 {judged['win_rate']:.1%}（按题聚类 95% CI {judged['ci_lower']:.1%} ~ "
            f"{judged['ci_upper']:.1%}，Holm 校正 p={judged['p_value_adjusted']:.4f}，"
            f"{'显著' if judged['significant'] else '不显著'}）"
        ) if judged else "评审未启用"
        print(f"{name}: {verdict}  奖励模型参考分 {entry['rm_score']}")
    print(f"完整报告: {out}")


if __name__ == "__main__":
    main()
