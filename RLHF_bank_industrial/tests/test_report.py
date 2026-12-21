"""指标落盘与报告汇总测试。"""
import json

from run_metrics import summarize_history, write_stage_metrics
from scripts.build_smoke_report import build_report


def test_指标摘要取最后一次出现的数值():
    history = [
        {"loss": 1.5, "epoch": 0.5, "note": "非数值"},
        {"loss": 1.2, "eval_loss": 1.3, "epoch": 1.0, "flag": True},
    ]
    summary = summarize_history(history)
    assert summary["loss"] == 1.2
    assert summary["eval_loss"] == 1.3
    assert "note" not in summary and "flag" not in summary
    assert summarize_history(None) == {}


def test_写阶段指标文件(tmp_path, monkeypatch):
    monkeypatch.setattr("run_metrics.LOG_DIR", str(tmp_path))
    path = write_stage_metrics("sft", [{"loss": 0.8}], {"base_model": "demo"})
    assert path == tmp_path / "sft_metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {"stage": "sft", "metrics": {"loss": 0.8}, "base_model": "demo"}


def test_报告汇总读取全部指标并给出评估表(tmp_path):
    (tmp_path / "sft_metrics.json").write_text(
        json.dumps({"stage": "sft", "metrics": {"train_loss": 0.5, "eval_loss": 0.6}}),
        encoding="utf-8",
    )
    (tmp_path / "rm_eval_report.json").write_text(
        json.dumps({"eval_accuracy": 0.8, "eval_loss": 0.4, "mean_margin": 1.2}),
        encoding="utf-8",
    )
    (tmp_path / "grpo_metrics.json").write_text(
        json.dumps({"stage": "grpo", "metrics": {"reward": 1.5, "kl": 0.02}}),
        encoding="utf-8",
    )
    (tmp_path / "eval_report.json").write_text(
        json.dumps({
            "n_questions": 12, "samples_per_question": 4,
            "judge_enabled": True, "baseline_rm_score": 0.5,
            "models": {"GRPO": {
                "rm_score": 0.7,
                "judge_vs_baseline": {
                    "win_rate": 0.62, "ci_lower": 0.51, "ci_upper": 0.73,
                    "p_value": 0.03, "p_value_adjusted": 0.03, "significant": True,
                },
            }},
        }),
        encoding="utf-8",
    )
    report = build_report(tmp_path)
    assert "train_loss" in report and "0.5" in report
    assert "mean_margin" in report
    assert "| GRPO |" in report
    assert "62.0%" in report and "0.03" in report
    assert "未找到 sft_metrics" not in report and "未找到 eval_report" not in report
    assert "未找到 ppo_metrics.json" in report      # 本次没跑 PPO，应明确提示


def test_报告对未运行的阶段给出明确提示(tmp_path):
    report = build_report(tmp_path)
    assert "sft_metrics.json（该阶段未运行）" in report
    assert "eval_report.json（该阶段未运行）" in report
