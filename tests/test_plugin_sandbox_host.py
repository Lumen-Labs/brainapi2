from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from brainapi_plugin_sdk.context import PluginContext, SandboxUnsupportedError
from brainapi_plugin_sdk.host import HostConfig, create_host_app

ROOT = Path(__file__).resolve().parents[1]
RERANK_DIR = ROOT / "tests" / "fixtures" / "search-rerank"
SECRET = "s3cret"


def _clear_plugin_modules() -> None:
    for name in list(sys.modules):
        if name in {"search_rerank_impl", "search_rerank_routes", "main"} or name.startswith("brainapi_sandboxed_"):
            sys.modules.pop(name, None)
    plugin_dir = str(RERANK_DIR)
    while plugin_dir in sys.path:
        sys.path.remove(plugin_dir)
    sys.path_importer_cache.pop(plugin_dir, None)


@pytest.fixture()
def host():
    _clear_plugin_modules()
    app = create_host_app(HostConfig(plugin_dir=RERANK_DIR, host_secret=SECRET))
    import search_rerank_impl as rerank

    rerank.set_predict(lambda pairs: [float(len(text)) for _, text in pairs])
    yield TestClient(app), rerank
    rerank.set_predict(None)
    _clear_plugin_modules()


def _auth():
    return {"X-Host-Secret": SECRET}


def _invoke(client, **overrides):
    body = {
        "kind": "rerank",
        "name": "cross-encoder",
        "token": "tok",
        "args": {
            "query": "q",
            "k": 3,
            "candidates": [
                {"id": "a", "text": "xx", "score": 0.1},
                {"id": "b", "text": "xxxxxx", "score": 0.2},
                {"id": "c", "text": "xxxx", "score": 0.3},
            ],
        },
    }
    body.update(overrides)
    return client.post("/invoke", json=body, headers=_auth())


def test_manifest_reports_hooks_and_routes(host):
    client, _ = host
    data = client.get("/manifest", headers=_auth()).json()
    assert data["plugin"] == "search-rerank"
    assert data["rerankers"] == ["cross-encoder"]
    assert data["retrievers"] == []
    assert data["has_routes"] is True


def test_rerank_orders_candidates(host):
    client, _ = host
    response = _invoke(client)
    assert response.status_code == 200
    assert [row["id"] for row in response.json()["result"]] == ["b", "c", "a"]


def test_bad_secret_is_rejected(host):
    client, _ = host
    response = client.post("/invoke", json={"kind": "rerank", "name": "x", "token": "t"}, headers={"X-Host-Secret": "nope"})
    assert response.status_code == 401
    assert client.get("/manifest").status_code == 401


def test_unknown_hook_is_404(host):
    client, _ = host
    assert _invoke(client, name="missing").status_code == 404


def test_candidate_cap_is_enforced(host):
    client, _ = host
    many = [{"id": str(i), "text": "t", "score": 0.0} for i in range(500)]
    response = _invoke(client, args={"query": "q", "k": 3, "candidates": many})
    assert response.status_code == 422


def test_plugin_failure_maps_to_502(host):
    client, rerank = host
    rerank.set_predict(lambda pairs: (_ for _ in ()).throw(ValueError("boom")))
    response = _invoke(client)
    assert response.status_code == 502
    assert "boom" not in response.text


def test_timeout_maps_to_504():
    _clear_plugin_modules()
    app = create_host_app(HostConfig(plugin_dir=RERANK_DIR, host_secret=SECRET, call_timeout=0.2))
    import search_rerank_impl as rerank

    def slow(pairs):
        time.sleep(1.0)
        return [0.0 for _ in pairs]

    rerank.set_predict(slow)
    try:
        started = time.monotonic()
        response = _invoke(TestClient(app))
        assert response.status_code == 504
        assert time.monotonic() - started < 0.9
    finally:
        rerank.set_predict(None)
        _clear_plugin_modules()


def test_route_proxy_serves_plugin_routes(host):
    client, _ = host
    response = client.get("/plugin/search-rerank/health", headers=_auth())
    assert response.status_code == 200
    assert response.json()["plugin"] == "search-rerank"
    assert client.get("/plugin/nope", headers=_auth()).status_code == 404
    assert client.get("/plugin/search-rerank/health").status_code == 401


def test_secret_is_required_unless_insecure():
    with pytest.raises(RuntimeError):
        create_host_app(HostConfig(plugin_dir=RERANK_DIR))


def test_unsupported_surfaces_raise():
    context = PluginContext("demo", None)
    with pytest.raises(SandboxUnsupportedError):
        context.register_mcp_tool(name="x")
    with pytest.raises(SandboxUnsupportedError):
        context.add_middleware(object)
    with pytest.raises(SandboxUnsupportedError):
        context.on_event("startup")
    with pytest.raises(SandboxUnsupportedError):
        context.adapters.llm_large.anything


def test_health_reports_warming_until_the_reranker_has_loaded():
    import threading

    _clear_plugin_modules()
    gate = threading.Event()
    sys.path.insert(0, str(RERANK_DIR))
    import search_rerank_impl as rerank

    calls = []

    def slow_load(pairs):
        calls.append(len(pairs))
        gate.wait(2.0)
        return [0.0 for _ in pairs]

    rerank.set_predict(slow_load)
    try:
        app = create_host_app(HostConfig(plugin_dir=RERANK_DIR, host_secret=SECRET, warmup=True))
        client = TestClient(app)
        deadline = time.monotonic() + 2.0
        while not calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.get("/healthz").status_code == 503
        gate.set()
        deadline = time.monotonic() + 2.0
        while client.get("/healthz").status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.get("/healthz").status_code == 200
        assert calls == [2]
    finally:
        gate.set()
        rerank.set_predict(None)
        _clear_plugin_modules()


def test_warmup_failures_do_not_keep_the_host_unhealthy():
    _clear_plugin_modules()
    sys.path.insert(0, str(RERANK_DIR))
    import search_rerank_impl as rerank

    rerank.set_predict(lambda pairs: (_ for _ in ()).throw(RuntimeError("no model")))
    try:
        app = create_host_app(HostConfig(plugin_dir=RERANK_DIR, host_secret=SECRET, warmup=True))
        client = TestClient(app)
        deadline = time.monotonic() + 2.0
        while client.get("/healthz").status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.get("/healthz").status_code == 200
    finally:
        rerank.set_predict(None)
        _clear_plugin_modules()


def test_cpu_limit_reads_the_cgroup_quota(tmp_path):
    from brainapi_plugin_sdk.host import cpu_limit

    quota = tmp_path / "cpu.max"
    quota.write_text("100000 100000\n")
    assert cpu_limit(str(quota)) == 1
    quota.write_text("150000 100000\n")
    assert cpu_limit(str(quota)) == 2
    quota.write_text("max 100000\n")
    assert cpu_limit(str(quota)) >= 1
    assert cpu_limit(str(tmp_path / "missing")) >= 1


def test_native_thread_env_defaults_without_overriding(monkeypatch):
    from brainapi_plugin_sdk.host import THREAD_ENV_VARS, limit_native_threads

    for name in THREAD_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    limit_native_threads()
    import os

    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert int(os.environ["MKL_NUM_THREADS"]) >= 1
