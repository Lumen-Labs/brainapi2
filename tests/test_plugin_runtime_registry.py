from __future__ import annotations

import threading

import pytest

from src.core.plugins.gate import plugin_gate
from src.core.plugins.sandbox import (
    SandboxDispatcher,
    SandboxPlugin,
    activate_sandbox_plugin,
    deactivate_sandbox_plugin,
    sandbox_registry,
)
from src.core.search.hooks import (
    HookConflictError,
    get_search_reranker,
    register_search_reranker,
    reranker_owner,
    reset_search_plugins,
    resolve_rerank_binding,
    search_hooks,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    sandbox_registry.reset()
    reset_search_plugins()
    plugin_gate.reset()
    yield
    sandbox_registry.reset()
    reset_search_plugins()
    plugin_gate.reset()


def _plugin(name: str, reranker: str) -> SandboxPlugin:
    return SandboxPlugin(
        name=name,
        url=f"http://plugin-host-{name}:8080",
        permissions=("data:read",),
        rerankers=(reranker,),
    )


def test_runtime_register_and_unregister():
    dispatcher = SandboxDispatcher(registry=sandbox_registry, host_secret="secret")
    activate_sandbox_plugin(dispatcher, _plugin("alpha", "rank-a"))

    assert sandbox_registry.get("alpha") is not None
    assert get_search_reranker("rank-a") is not None
    assert reranker_owner("rank-a") == "alpha"

    assert deactivate_sandbox_plugin("alpha") is True
    assert sandbox_registry.get("alpha") is None
    assert get_search_reranker("rank-a") is None
    assert reranker_owner("rank-a") is None


def test_duplicate_hook_is_rejected_without_overwrite():
    dispatcher = SandboxDispatcher(registry=sandbox_registry, host_secret="secret")
    register_search_reranker("shared", lambda query, candidates, k: candidates, plugin="local")
    original = get_search_reranker("shared")

    with pytest.raises(HookConflictError, match="hook_conflict"):
        activate_sandbox_plugin(dispatcher, _plugin("beta", "shared"))

    assert sandbox_registry.get("beta") is None
    assert get_search_reranker("shared") is original
    assert reranker_owner("shared") == "local"


def test_second_sandbox_plugin_cannot_take_an_owned_hook():
    dispatcher = SandboxDispatcher(registry=sandbox_registry, host_secret="secret")
    activate_sandbox_plugin(dispatcher, _plugin("alpha", "shared"))
    first = get_search_reranker("shared")

    with pytest.raises(HookConflictError, match="hook_conflict"):
        activate_sandbox_plugin(dispatcher, _plugin("beta", "shared"))

    assert get_search_reranker("shared") is first
    assert reranker_owner("shared") == "alpha"
    assert sandbox_registry.get("beta") is None


def test_search_resolves_hook_and_owner_from_one_snapshot():
    dispatcher = SandboxDispatcher(registry=sandbox_registry, host_secret="secret")
    activate_sandbox_plugin(dispatcher, _plugin("alpha", "rank-a"))
    hooks = search_hooks()
    binding = resolve_rerank_binding("plugin:rank-a", hooks)

    assert binding is not None
    assert binding.owner == "alpha"
    assert binding.fn is hooks.rerankers["rank-a"].fn

    deactivate_sandbox_plugin("alpha")
    stale = resolve_rerank_binding("plugin:rank-a", hooks)
    assert stale is not None
    assert stale.owner == "alpha"
    assert search_hooks().rerankers.get("rank-a") is None


def test_searches_see_a_consistent_hook_during_add_and_remove():
    dispatcher = SandboxDispatcher(registry=sandbox_registry, host_secret="secret")
    errors: list[str] = []
    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            hooks = search_hooks()
            binding = hooks.rerankers.get("rank-a")
            if binding is None:
                continue
            if binding.owner != "alpha" or binding.fn is not hooks.rerankers["rank-a"].fn:
                errors.append("hook and owner diverged")
                return

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        for _ in range(50):
            activate_sandbox_plugin(dispatcher, _plugin("alpha", "rank-a"))
            deactivate_sandbox_plugin("alpha")
    finally:
        stop.set()
        thread.join(timeout=2)

    assert errors == []
    assert sandbox_registry.get("alpha") is None
