from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from src.core.plugins.gate import plugin_gate
from src.core.plugins.sandbox import SandboxDispatcher, SandboxError, sandbox_registry
from src.core.plugins.sandbox_state import (
    SandboxReconciler,
    content_hash,
    desired_path,
    wait_for_generation,
)
from src.core.search.hooks import get_search_reranker, reset_search_plugins

ROOT = Path(__file__).resolve().parents[1]


class FakeDispatcher(SandboxDispatcher):
    def __init__(self, ready: bool = True):
        super().__init__(registry=sandbox_registry, host_secret="secret")
        self.ready = ready
        self.fetches = 0

    def fetch_manifest(self, name: str, url: str, instance: str = "") -> dict:
        self.fetches += 1
        if not self.ready:
            raise SandboxError(f"Could not read manifest for '{name}': ConnectError")
        return {
            "plugin": name,
            "version": "0.1.1",
            "permissions": ["vector:read"],
            "rerankers": ["cross-encoder"],
            "retrievers": [],
            "has_routes": False,
        }


@pytest.fixture(autouse=True)
def _clean():
    sandbox_registry.reset()
    reset_search_plugins()
    plugin_gate.reset()
    yield
    sandbox_registry.reset()
    reset_search_plugins()
    plugin_gate.reset()


def _desired(generation: int, instance: str = "ph-search-rerank-aaaaaaaaaaaa") -> dict:
    return {
        "schema": 1,
        "generation": generation,
        "operation_id": f"op-{generation}",
        "plugins": [
            {
                "name": "search-rerank",
                "version": "0.1.1",
                "archive_sha256": "a" * 64,
                "image_digest": "sha256:" + "b" * 64,
                "instance": instance,
                "permissions": ["vector:read"],
                "hooks": {"rerankers": ["cross-encoder"], "retrievers": []},
                "has_routes": False,
                "since_generation": generation,
            }
        ],
    }


def _write(path: Path, payload: dict) -> bytes:
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return raw


def _reconciler(tmp_path: Path, dispatcher: FakeDispatcher) -> SandboxReconciler:
    state = tmp_path / "state"
    state.mkdir()
    return SandboxReconciler(
        dispatcher=dispatcher,
        desired_file=state / "desired.json",
        report_dir=tmp_path / "status",
        poll_seconds=0.05,
    )


def test_desired_file_activates_plugin_and_reports_generation(tmp_path):
    dispatcher = FakeDispatcher()
    reconciler = _reconciler(tmp_path, dispatcher)
    raw = _write(reconciler.desired_file, _desired(3))

    reconciler.apply_once()

    assert sandbox_registry.get("search-rerank") is not None
    assert get_search_reranker("cross-encoder") is not None
    report = json.loads((reconciler.report_dir / f"{os.getpid()}.json").read_text())
    assert report["generation"] == 3
    assert report["content_hash"] == content_hash(raw)
    assert report["plugins"]["search-rerank"] == "active"


def test_invalid_or_older_generation_keeps_last_good_state(tmp_path):
    dispatcher = FakeDispatcher()
    reconciler = _reconciler(tmp_path, dispatcher)
    _write(reconciler.desired_file, _desired(4))
    reconciler.apply_once()

    reconciler.desired_file.write_text("{not-json", encoding="utf-8")
    reconciler.apply_once()
    assert sandbox_registry.get("search-rerank") is not None
    assert reconciler.snapshot()["generation"] == 4
    assert reconciler.snapshot()["error"]

    _write(reconciler.desired_file, _desired(2))
    reconciler.apply_once()
    assert reconciler.snapshot()["generation"] == 4
    assert "rejected generation 2" in reconciler.snapshot()["error"]

    changed = _desired(4)
    changed["plugins"][0]["version"] = "9.9.9"
    _write(reconciler.desired_file, changed)
    reconciler.apply_once()
    assert sandbox_registry.get("search-rerank").version == "0.1.1"
    assert "different content" in reconciler.snapshot()["error"]


def test_unready_host_is_retried_until_active(tmp_path):
    dispatcher = FakeDispatcher(ready=False)
    reconciler = _reconciler(tmp_path, dispatcher)
    now = {"value": 100.0}
    reconciler.clock = lambda: now["value"]
    _write(reconciler.desired_file, _desired(1))

    reconciler.apply_once()
    assert reconciler.snapshot()["plugins"]["search-rerank"] == "pending"
    assert get_search_reranker("cross-encoder") is not None

    dispatcher.ready = True
    now["value"] = 102.0
    reconciler.apply_once()
    assert reconciler.snapshot()["plugins"]["search-rerank"] == "active"
    assert dispatcher.fetches >= 2


def test_removed_plugin_is_unregistered(tmp_path):
    dispatcher = FakeDispatcher()
    reconciler = _reconciler(tmp_path, dispatcher)
    _write(reconciler.desired_file, _desired(1))
    reconciler.apply_once()

    _write(reconciler.desired_file, {"schema": 1, "generation": 2, "plugins": []})
    reconciler.apply_once()

    assert sandbox_registry.get("search-rerank") is None
    assert get_search_reranker("cross-encoder") is None
    assert reconciler.snapshot()["generation"] == 2


def test_wait_requires_every_live_process(tmp_path):
    status = tmp_path / "status"
    status.mkdir()
    payload = {
        "pid": os.getpid(),
        "generation": 7,
        "content_hash": "abc",
        "plugins": {"search-rerank": "active"},
    }
    (status / f"{os.getpid()}.json").write_text(json.dumps(payload), encoding="utf-8")
    stale = dict(payload, pid=999999, generation=6)
    (status / "999999.json").write_text(json.dumps(stale), encoding="utf-8")

    ok = wait_for_generation(7, content_hash_value="abc", plugin="search-rerank", timeout=0.2, directory=status)
    assert ok["ok"] is True

    behind = dict(payload, generation=6)
    (status / f"{os.getpid()}.json").write_text(json.dumps(behind), encoding="utf-8")
    failed = wait_for_generation(7, timeout=0.2, directory=status)
    assert failed["ok"] is False


def test_env_hosts_still_apply_when_no_desired_file(monkeypatch, tmp_path):
    from src.core.plugins.sandbox import discover_sandbox_plugins

    monkeypatch.setenv("PLUGIN_SANDBOX_STATE_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("PLUGIN_SANDBOX_HOSTS", "demo=http://plugin-host-demo:8080")
    assert not desired_path().is_file()

    dispatcher = FakeDispatcher()
    names = discover_sandbox_plugins(
        dispatcher,
        {"demo": {"url": "http://plugin-host-demo:8080", "rerankers": ["demo-rank"]}},
    )
    assert names == ["demo"]
    assert sandbox_registry.get("demo") is not None


def test_restart_restores_the_same_generation(tmp_path):
    dispatcher = FakeDispatcher()
    reconciler = _reconciler(tmp_path, dispatcher)
    _write(reconciler.desired_file, _desired(5))
    reconciler.start()
    reconciler.stop()
    sandbox_registry.reset()
    reset_search_plugins()

    restarted = SandboxReconciler(
        dispatcher=FakeDispatcher(),
        desired_file=reconciler.desired_file,
        report_dir=reconciler.report_dir,
    )
    restarted.apply_once()
    assert restarted.snapshot()["generation"] == 5
    assert restarted.snapshot()["plugins"]["search-rerank"] == "active"
    assert sandbox_registry.get("search-rerank") is not None


def test_four_processes_confirm_a_generation(tmp_path):
    state = tmp_path / "state"
    status = tmp_path / "status"
    state.mkdir()
    status.mkdir()
    raw = _write(state / "desired.json", _desired(8))
    script = textwrap.dedent(
        """
        import os, sys, time
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        from src.core.plugins.sandbox import SandboxDispatcher, sandbox_registry
        from src.core.plugins.sandbox_state import SandboxReconciler

        class Ready(SandboxDispatcher):
            def fetch_manifest(self, name, url, instance=""):
                return {
                    "plugin": name,
                    "version": "0.1.1",
                    "permissions": ["vector:read"],
                    "rerankers": ["cross-encoder"],
                    "retrievers": [],
                    "has_routes": False,
                }

        reconciler = SandboxReconciler(
            dispatcher=Ready(registry=sandbox_registry, host_secret="secret"),
            desired_file=Path(sys.argv[2]),
            report_dir=Path(sys.argv[3]),
            poll_seconds=0.05,
        )
        reconciler.start()
        stop = Path(sys.argv[4])
        while not stop.exists():
            time.sleep(0.05)
        reconciler.stop()
        """
    )
    stop = tmp_path / "stop"
    workers = []
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    try:
        for _ in range(4):
            workers.append(
                subprocess.Popen(
                    [sys.executable, "-c", script, str(ROOT), str(state / "desired.json"), str(status), str(stop)],
                    env=env,
                )
            )
        result = wait_for_generation(
            8,
            content_hash_value=content_hash(raw),
            plugin="search-rerank",
            timeout=10,
            directory=status,
        )
        assert result["ok"] is True
        assert len(result["processes"]) == 4

        _write(state / "desired.json", _desired(9, instance="ph-search-rerank-bbbbbbbbbbbb"))
        deadline = time.time() + 10
        updated = {"ok": False}
        while time.time() < deadline:
            updated = wait_for_generation(9, plugin="search-rerank", timeout=0.3, directory=status)
            if updated["ok"]:
                break
        assert updated["ok"] is True
        assert len(updated["processes"]) == 4
    finally:
        stop.write_text("stop", encoding="utf-8")
        for worker in workers:
            worker.wait(timeout=5)
