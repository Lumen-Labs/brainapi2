from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core.plugins.capability import CapabilityService
from src.core.plugins.gate import plugin_gate
from src.core.plugins.sandbox import (
    SandboxDispatcher,
    SandboxPlugin,
    derive_host_secret,
    manifest_identity_error,
    sandbox_registry,
)
from src.core.plugins.sandbox_state import SandboxReconciler
from src.core.search.hooks import get_search_reranker, reset_search_plugins


MASTER = "m" * 40


class RecordingDispatcher(SandboxDispatcher):
    def __init__(self, manifest: dict):
        super().__init__(registry=sandbox_registry, host_secret=MASTER)
        self.manifest = manifest
        self.secrets: list[str] = []

    def fetch_manifest(self, name: str, url: str, instance: str = "") -> dict:
        self.secrets.append(self.secret_for(instance=instance))
        return dict(self.manifest)


@pytest.fixture(autouse=True)
def _clean():
    sandbox_registry.reset()
    reset_search_plugins()
    plugin_gate.reset()
    yield
    sandbox_registry.reset()
    reset_search_plugins()
    plugin_gate.reset()


def _approved() -> dict:
    return {
        "plugin": "search-rerank",
        "version": "0.1.1",
        "permissions": ["vector:read"],
        "rerankers": ["cross-encoder"],
        "retrievers": [],
        "has_routes": False,
    }


def _write(path: Path, generation: int, **overrides) -> None:
    plugin = {
        "name": "search-rerank",
        "version": "0.1.1",
        "instance": "ph-search-rerank-aaaaaaaaaaaa",
        "permissions": ["vector:read"],
        "hooks": {"rerankers": ["cross-encoder"], "retrievers": []},
        "has_routes": False,
        "since_generation": generation,
    }
    plugin.update(overrides)
    path.write_text(
        json.dumps({"schema": 1, "generation": generation, "plugins": [plugin]}),
        encoding="utf-8",
    )


def _reconciler(tmp_path: Path, dispatcher: RecordingDispatcher) -> SandboxReconciler:
    state = tmp_path / "state"
    state.mkdir()
    return SandboxReconciler(
        dispatcher=dispatcher,
        desired_file=state / "desired.json",
        report_dir=tmp_path / "status",
    )


def test_derived_secret_differs_per_instance():
    first = derive_host_secret(MASTER, "ph-search-rerank-aaaaaaaaaaaa")
    second = derive_host_secret(MASTER, "ph-search-rerank-bbbbbbbbbbbb")
    assert first != MASTER
    assert first != second
    assert derive_host_secret(MASTER, "") == MASTER


def test_matching_host_is_activated_with_derived_secret(tmp_path):
    dispatcher = RecordingDispatcher(_approved())
    reconciler = _reconciler(tmp_path, dispatcher)
    _write(reconciler.desired_file, 1)

    reconciler.apply_once()

    plugin = sandbox_registry.get("search-rerank")
    assert plugin is not None
    assert plugin.instance == "ph-search-rerank-aaaaaaaaaaaa"
    assert plugin.permissions == ("vector:read",)
    assert dispatcher.secrets == [derive_host_secret(MASTER, plugin.instance)]
    assert reconciler.snapshot()["plugins"]["search-rerank"] == "active"


@pytest.mark.parametrize(
    "manifest,fragment",
    [
        ({**_approved(), "plugin": "other"}, "name"),
        ({**_approved(), "version": "9.9.9"}, "version"),
        ({**_approved(), "rerankers": ["other"]}, "rerankers"),
        ({**_approved(), "permissions": ["vector:read", "data:read"]}, "permissions"),
    ],
)
def test_mismatched_host_is_rejected(tmp_path, manifest, fragment):
    dispatcher = RecordingDispatcher(manifest)
    reconciler = _reconciler(tmp_path, dispatcher)
    _write(reconciler.desired_file, 1)

    reconciler.apply_once()

    assert sandbox_registry.get("search-rerank") is None
    assert get_search_reranker("cross-encoder") is None
    assert reconciler.snapshot()["plugins"]["search-rerank"] == "failed"
    assert fragment in reconciler.snapshot()["plugin_errors"]["search-rerank"]


def test_capability_token_names_the_plugin_instance():
    service = CapabilityService(b"k" * 40)
    token = service.issue(
        brain="brain-a",
        plugin="search-rerank",
        scopes=["vector:read"],
        instance="ph-search-rerank-aaaaaaaaaaaa",
    )
    claims = service.verify(token)
    assert claims.instance == "ph-search-rerank-aaaaaaaaaaaa"
    assert claims.plugin == "search-rerank"


def test_retired_instance_keeps_permissions_until_dropped():
    plugin = SandboxPlugin(
        name="search-rerank",
        url="http://ph-search-rerank-aaaaaaaaaaaa:8080",
        permissions=("vector:read",),
        instance="ph-search-rerank-aaaaaaaaaaaa",
    )
    sandbox_registry.register(plugin)
    sandbox_registry.unregister(plugin.name)
    sandbox_registry.retire(plugin)

    assert sandbox_registry.get(plugin.name) is None
    assert sandbox_registry.permissions_of(plugin.name, plugin.instance) == frozenset({"vector:read"})
    sandbox_registry.drop_retired(plugin.instance)
    assert sandbox_registry.permissions_of(plugin.name, plugin.instance) == frozenset()


def test_identity_helper_accepts_a_subset_of_approved_permissions():
    plugin = SandboxPlugin(
        name="search-rerank",
        url="http://host:8080",
        version="0.1.1",
        permissions=("vector:read", "data:read"),
        rerankers=("cross-encoder",),
    )
    manifest = _approved()
    assert manifest_identity_error(plugin, manifest) is None
