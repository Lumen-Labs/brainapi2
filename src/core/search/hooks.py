from __future__ import annotations

import threading
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

from src.core.search.graph_channels import CORE_CHANNELS

RERANK_MAX_K = 10
CATALOG_RERANK_MAX_K = 50
CATALOG_RETRIEVE_MIN_K = 50
CATALOG_RETRIEVE_MAX_K = 200


def retrieve_k_for_mode(mode: str | None, k: int) -> int:
    if (mode or "default") == "catalog":
        return min(CATALOG_RETRIEVE_MAX_K, max(int(k), CATALOG_RETRIEVE_MIN_K))
    return int(k)


def rerank_max_k_for_mode(mode: str | None) -> int:
    if (mode or "default") == "catalog":
        return CATALOG_RERANK_MAX_K
    return RERANK_MAX_K


RetrieveFn = Callable[
    [str, str, int],
    tuple[list[str], dict[str, float], dict[str, str]],
]
RerankFn = Callable[[str, list[dict[str, Any]], int], list[dict[str, Any]]]


class SearchPluginError(ValueError):
    pass


class HookConflictError(SearchPluginError):
    code = "hook_conflict"


@dataclass(frozen=True)
class HookBinding:
    fn: Callable
    owner: Optional[str]


@dataclass(frozen=True)
class SearchHookSnapshot:
    retrievers: Mapping[str, HookBinding]
    rerankers: Mapping[str, HookBinding]


_EMPTY = SearchHookSnapshot(MappingProxyType({}), MappingProxyType({}))
_snapshot = _EMPTY
_lock = threading.Lock()


def search_hooks() -> SearchHookSnapshot:
    return _snapshot


def reset_search_plugins() -> None:
    global _snapshot
    with _lock:
        _snapshot = _EMPTY


def _publish(retrievers: dict[str, HookBinding], rerankers: dict[str, HookBinding]) -> None:
    global _snapshot
    _snapshot = SearchHookSnapshot(
        MappingProxyType(dict(retrievers)),
        MappingProxyType(dict(rerankers)),
    )


def _register(
    kind: str,
    table: Mapping[str, HookBinding],
    name: str,
    fn: Callable,
    plugin: Optional[str],
) -> dict[str, HookBinding]:
    key = _clean_name(name)
    if not key:
        raise SearchPluginError(f"{kind} name is required.")
    existing = table.get(key)
    if existing is not None and existing.owner != plugin:
        owner = existing.owner or "an in-process plugin"
        raise HookConflictError(f"hook_conflict: {kind} '{key}' is already registered by {owner}.")
    updated = dict(table)
    updated[key] = HookBinding(fn=fn, owner=plugin)
    return updated


def register_search_retriever(
    name: str, fn: RetrieveFn, plugin: Optional[str] = None
) -> None:
    with _lock:
        current = _snapshot
        retrievers = _register("retriever", current.retrievers, name, fn, plugin)
        _publish(retrievers, dict(current.rerankers))


def register_search_reranker(
    name: str, fn: RerankFn, plugin: Optional[str] = None
) -> None:
    with _lock:
        current = _snapshot
        rerankers = _register("reranker", current.rerankers, name, fn, plugin)
        _publish(dict(current.retrievers), rerankers)


def unregister_search_hooks(plugin: str) -> None:
    with _lock:
        current = _snapshot
        retrievers = {
            name: binding
            for name, binding in current.retrievers.items()
            if binding.owner != plugin
        }
        rerankers = {
            name: binding
            for name, binding in current.rerankers.items()
            if binding.owner != plugin
        }
        _publish(retrievers, rerankers)


def retriever_owner(name: str) -> Optional[str]:
    binding = _snapshot.retrievers.get(_clean_name(name))
    return None if binding is None else binding.owner


def reranker_owner(name: str) -> Optional[str]:
    binding = _snapshot.rerankers.get(_clean_name(name))
    return None if binding is None else binding.owner


def get_search_retriever(name: str) -> Optional[RetrieveFn]:
    binding = _snapshot.retrievers.get(_clean_name(name))
    return None if binding is None else binding.fn


def get_search_reranker(name: str) -> Optional[RerankFn]:
    binding = _snapshot.rerankers.get(_clean_name(name))
    return None if binding is None else binding.fn


def listed_retrievers() -> list[str]:
    return sorted(_snapshot.retrievers)


def listed_rerankers() -> list[str]:
    return sorted(_snapshot.rerankers)


def _clean_name(name: str) -> str:
    return str(name or "").strip().lower()


def parse_rerank(value: Optional[str]) -> Optional[str]:
    raw = (value or "").strip()
    if not raw or raw.lower() == "none":
        return None
    lowered = raw.lower()
    if lowered == "linear":
        raise SearchPluginError(
            "rerank=linear is not implemented. Use none or plugin:<name>."
        )
    if not lowered.startswith("plugin:"):
        raise SearchPluginError(
            f"Invalid rerank={raw!r}. Expected none or plugin:<name>."
        )
    name = _clean_name(raw.split(":", 1)[1])
    if not name:
        raise SearchPluginError("rerank=plugin: requires a plugin name.")
    return name


def parse_plugin_channels(
    channels: Optional[list[str]], snapshot: Optional[SearchHookSnapshot] = None
) -> list[str]:
    hooks = snapshot or _snapshot
    names: list[str] = []
    for item in channels or []:
        raw = str(item or "").strip()
        if not raw:
            continue
        lowered = raw.lower()
        if lowered in CORE_CHANNELS:
            continue
        if lowered.startswith("plugin:"):
            name = _clean_name(raw.split(":", 1)[1])
            if not name:
                raise SearchPluginError("channels plugin: requires a plugin name.")
            names.append(name)
            continue
        if lowered in hooks.retrievers:
            names.append(lowered)
            continue
        raise SearchPluginError(f"Unknown search channel {raw!r}.")
    return names


def resolve_reranker(
    value: Optional[str], snapshot: Optional[SearchHookSnapshot] = None
) -> Optional[RerankFn]:
    binding = resolve_rerank_binding(value, snapshot)
    return None if binding is None else binding.fn


def resolve_rerank_binding(
    value: Optional[str], snapshot: Optional[SearchHookSnapshot] = None
) -> Optional[HookBinding]:
    name = parse_rerank(value)
    if name is None:
        return None
    hooks = snapshot or _snapshot
    binding = hooks.rerankers.get(name)
    if binding is None:
        available = ", ".join(sorted(hooks.rerankers)) or "(none loaded)"
        raise SearchPluginError(
            f"Unknown search rerank plugin {name!r}. Loaded: {available}."
        )
    return binding


def resolve_retrievers(
    channels: Optional[list[str]], snapshot: Optional[SearchHookSnapshot] = None
) -> list[tuple[str, RetrieveFn]]:
    return [(name, binding.fn) for name, binding in resolve_retriever_bindings(channels, snapshot)]


def resolve_retriever_bindings(
    channels: Optional[list[str]], snapshot: Optional[SearchHookSnapshot] = None
) -> list[tuple[str, HookBinding]]:
    hooks = snapshot or _snapshot
    resolved: list[tuple[str, HookBinding]] = []
    for name in parse_plugin_channels(channels, hooks):
        binding = hooks.retrievers.get(name)
        if binding is None:
            available = ", ".join(sorted(hooks.retrievers)) or "(none loaded)"
            raise SearchPluginError(
                f"Unknown search retriever plugin {name!r}. Loaded: {available}."
            )
        resolved.append((name, binding))
    return resolved
