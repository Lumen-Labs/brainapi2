from __future__ import annotations

import importlib.util
import sys
import types

from brainapi_plugin_sdk.context import PluginContext


def install_core_aliases() -> None:
    if "src" in sys.modules and not getattr(sys.modules["src"], "_brainapi_alias", False):
        return
    if "src" not in sys.modules and importlib.util.find_spec("src") is not None:
        return
    names = ("src", "src.core", "src.core.plugins")
    for name in names:
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []
            module._brainapi_alias = True
            sys.modules[name] = module
    context_module = types.ModuleType("src.core.plugins.context")
    context_module.PluginContext = PluginContext
    sys.modules["src.core.plugins.context"] = context_module
    sys.modules["src.core.plugins"].context = context_module
