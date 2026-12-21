"""
模型注册与血缘。

每次训练登记三样东西：用哪份数据（文件哈希）、用什么配置（参数哈希）、哪个代码版本（git sha）。
线上模型出问题时，可以反查它是由哪份数据和哪组参数训练出来的。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI


def file_sha256(path: str | Path) -> str:
    """流式计算文件哈希，避免把大文件整体读进内存。"""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_fingerprint(params: dict) -> str:
    return hashlib.sha256(
        json.dumps(params, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_run(stage: str, params: dict, metrics: dict, artifacts: list[str] = (),
            dataset_path: str | None = None) -> dict:
    """登记一次训练。模型目录上传一次并注册为模型版本，其余文件作为普通附件。"""
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name=f"{stage}-{int(time.time())}") as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                            if isinstance(v, int | float)})
        model_dir = next((Path(a) for a in artifacts if Path(a).is_dir()), None)
        for artifact in artifacts:
            path = Path(artifact)
            if path == model_dir:
                continue                                  # 模型目录在下面统一处理
            if path.is_file():
                mlflow.log_artifact(str(path))
        tags = {
            "stage": stage,
            "git_sha": git_sha(),
            "config_sha256": config_fingerprint(params),
        }
        if dataset_path:
            tags["dataset_sha256"] = file_sha256(dataset_path)
        mlflow.set_tags(tags)      # MLflow tag 只接受字符串，缺失的键不传
        version = None
        if model_dir is not None:
            mlflow.log_artifacts(str(model_dir), artifact_path="model")
            version = mlflow.register_model(
                f"runs:/{run.info.run_id}/model", f"bank-{stage}").version
        return {"run_id": run.info.run_id, "model_version": version}


def log_run_safe(stage: str, params: dict, metrics: dict, artifacts: list[str] = (),
                 dataset_path: str | None = None) -> dict | None:
    """训练脚本统一用这个入口。登记服务不可用时只记录告警，不让一次训练因为登记失败而中断。"""
    import logging
    try:
        return log_run(stage, params, metrics, artifacts, dataset_path)
    except Exception as e:
        logging.getLogger(stage).warning("模型登记失败，训练产物仍已保存到本地: %s", e)
        return None


def promote(model_name: str, version: str, alias: str):
    """把某个模型版本晋级到指定别名：staging / production。回滚时把别名指回旧版本即可。"""
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.MlflowClient().set_registered_model_alias(model_name, alias, version)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--artifact", required=True, help="模型目录")
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()
    print(log_run_safe(args.stage, {"artifact": args.artifact}, {}, [args.artifact], args.dataset))
