"""测试公共设置：项目根目录加入导入路径；单测不连接 OTLP 采集器。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
