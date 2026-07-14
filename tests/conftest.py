"""pytest conftest: 注入 pkg_resources shim 兼容 setuptools >= 67。"""
import sys


# 在 conftest.py 中尝试导入 pkg_resources，如果缺失则注入 shim
try:
    import pkg_resources  # noqa: F401
except ImportError:
    import types

    pkg_resources_mod = types.ModuleType("pkg_resources")
    pkg_resources_mod.__version__ = "0.0.0"

    def declare_namespace(name: str) -> None:
        pass

    pkg_resources_mod.declare_namespace = declare_namespace
    sys.modules["pkg_resources"] = pkg_resources_mod