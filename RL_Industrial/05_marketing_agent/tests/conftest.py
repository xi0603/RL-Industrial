# -*- coding: utf-8 -*-
"""测试公共设置：把项目根目录加入导入路径，支持在本目录直接运行 pytest tests/。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
