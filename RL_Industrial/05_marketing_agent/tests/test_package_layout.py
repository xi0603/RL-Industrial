# -*- coding: utf-8 -*-
"""打包/导入安全测试：子模块统一放在唯一包名 marketing_agent 下，
不会因为第三方环境里存在同名的 config.py / environment.py 而被遮蔽。"""
import importlib
import importlib.util


def test_核心子模块都以正规包导入():
    pkg = importlib.import_module("marketing_agent")
    assert pkg.__file__ is not None          # 正规包，不是命名空间包
    for name in (
        "marketing_agent.config.settings",
        "marketing_agent.agents.strategies",
        "marketing_agent.rewards.reward",
        "marketing_agent.utils.data",
        "marketing_agent.utils.state_encoder",
        "marketing_agent.llm.client",
    ):
        mod = importlib.import_module(name)
        assert mod.__file__.endswith(".py")


def test_第三方同名模块不会遮蔽本地包(tmp_path, monkeypatch):
    # 模拟 anaconda 等环境里有同名的 environment.py / config.py
    (tmp_path / "environment.py").write_text("SHADOWED = True\n", encoding="utf-8")
    (tmp_path / "config.py").write_text("SHADOWED = True\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    strategies = importlib.import_module("marketing_agent.agents.strategies")
    assert "STRATEGIES" in vars(strategies)
    settings_mod = importlib.import_module("marketing_agent.config.settings")
    assert hasattr(settings_mod, "settings")


def test_没有遗留的_environment_包():
    assert importlib.util.find_spec("marketing_agent.environment") is None
