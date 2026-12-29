from __future__ import annotations

import os
import threading
import time
from typing import Callable, Optional

SCOPE_BRAIN = "brain"
SCOPE_DEPLOYMENT = "deployment"

DEFAULT_CACHE_TTL_SECONDS = 15.0

EnabledLookup = Callable[[str], Optional[list[str]]]


def opt_in_required() -> bool:
    return os.getenv("PLUGIN_BRAIN_OPT_IN", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _ttl_from_env() -> float:
    raw = os.getenv("PLUGIN_GATE_CACHE_TTL", "").strip()
    if not raw:
        return DEFAULT_CACHE_TTL_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_CACHE_TTL_SECONDS


class PluginNotEnabledError(PermissionError):
    code = "PLUGIN_NOT_ENABLED"

    def __init__(self, brain_id: str, plugin: str):
        self.brain_id = brain_id
        self.plugin = plugin
        super().__init__(f"Plugin '{plugin}' is not enabled for this brain.")

    def detail(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": str(self),
            "plugin": self.plugin,
            "resolution": "Enable the plugin for this brain from the dashboard or the system API.",
        }


def _default_lookup(brain_id: str) -> Optional[list[str]]:
    from src.core.instances import data_adapter

    brain = data_adapter.get_brain(name_key=brain_id)
    if brain is None:
        return None
    return list(getattr(brain, "enabled_plugins", None) or [])


class PluginGate:
    def __init__(
        self,
        lookup: Optional[EnabledLookup] = None,
        ttl_seconds: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        required: Optional[Callable[[], bool]] = None,
    ):
        self._lookup = lookup
        self._ttl = ttl_seconds
        self._clock = clock
        self._required = required or opt_in_required
        self._cache: dict[str, tuple[float, frozenset[str]]] = {}
        self._scopes: dict[str, str] = {}
        self._lock = threading.Lock()

    @property
    def ttl_seconds(self) -> float:
        return self._ttl if self._ttl is not None else _ttl_from_env()

    def set_lookup(self, lookup: Optional[EnabledLookup]) -> None:
        self._lookup = lookup
        self.invalidate()

    def required(self) -> bool:
        return bool(self._required())

    def register_plugin(self, name: str, scope: str = SCOPE_BRAIN) -> None:
        self._scopes[name] = scope if scope in (SCOPE_BRAIN, SCOPE_DEPLOYMENT) else SCOPE_BRAIN

    def scope_of(self, name: str) -> str:
        return self._scopes.get(name, SCOPE_BRAIN)

    def reset(self) -> None:
        self._scopes.clear()
        self.invalidate()

    def invalidate(self, brain_id: Optional[str] = None) -> None:
        with self._lock:
            if brain_id is None:
                self._cache.clear()
            else:
                self._cache.pop(brain_id, None)

    def enabled_for(self, brain_id: str) -> frozenset[str]:
        now = self._clock()
        with self._lock:
            cached = self._cache.get(brain_id)
            if cached and cached[0] > now:
                return cached[1]
        lookup = self._lookup or _default_lookup
        try:
            names = lookup(brain_id)
        except Exception:
            return frozenset()
        enabled = frozenset(names or [])
        ttl = self.ttl_seconds
        if ttl > 0:
            with self._lock:
                self._cache[brain_id] = (now + ttl, enabled)
        return enabled

    def is_enabled(self, brain_id: Optional[str], plugin: Optional[str]) -> bool:
        if not self.required():
            return True
        if not plugin:
            return False
        if self.scope_of(plugin) == SCOPE_DEPLOYMENT:
            return True
        if not brain_id:
            return False
        return plugin in self.enabled_for(brain_id)

    def require(self, brain_id: Optional[str], plugin: Optional[str]) -> None:
        if not self.is_enabled(brain_id, plugin):
            raise PluginNotEnabledError(str(brain_id), str(plugin))


plugin_gate = PluginGate()
