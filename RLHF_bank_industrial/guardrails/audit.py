"""审计日志：只追加写入，记录每个请求的护栏判定，供合规审查与问题回溯。"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

from config import AUDIT_LOG_PATH
from guardrails.pii import mask_pii


class AuditLog:
    def __init__(self, path: str = AUDIT_LOG_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: str, request_id: str, decision=None, **fields):
        """写一条审计记录。字符串字段先脱敏再落盘，日志里不保存明文敏感信息。"""
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "request_id": request_id,
            "decision": asdict(decision) if is_dataclass(decision) else decision,
        }
        for key, value in fields.items():
            row[key] = mask_pii(value)[0] if isinstance(value, str) else value
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
