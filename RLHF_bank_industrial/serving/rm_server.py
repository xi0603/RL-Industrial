"""
奖励模型打分服务。

奖励模型与主模型同规模，放进每个训练进程会占满显存。所以把它单独部署在一台机器上，
训练进程通过 HTTP 调用。配置 RM_SERVER_URL 后训练与评估都会走这个服务。

启动：python serving/rm_server.py
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 支持直接运行脚本

import torch
from fastapi import FastAPI
from pydantic import BaseModel

from config import MAX_LENGTH, ensure_dirs
from model_utils import load_reward_model, load_tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rm_server")

ensure_dirs()
app = FastAPI(title="Reward Model Server", version="1.0")

model = load_reward_model()
tokenizer = load_tokenizer()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


class ScoreRequest(BaseModel):
    texts: list[str]


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    enc = tokenizer(req.texts, return_tensors="pt", padding=True, truncation=True,
                    max_length=MAX_LENGTH).to(device)
    with torch.no_grad():
        scores = model(**enc).logits.squeeze(-1).float()
    return {"scores": scores.tolist()}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    logger.info("奖励模型服务启动，占用设备 %s", device)
    uvicorn.run(app, host="0.0.0.0", port=8002)
