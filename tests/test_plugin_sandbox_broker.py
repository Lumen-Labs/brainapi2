from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from brainapi_plugin_sdk.host import HostConfig, create_host_app
from src.core.plugins import sandbox as sandbox_module
from src.core.plugins.capability import (
    CapabilityError,
    CapabilityExpiredError,
    CapabilityReplayError,
    CapabilityService,
    ReplayGuard,
    set_capability_service,
)
from src.core.plugins.gate import plugin_gate
from src.core.plugins.sandbox import (
    SandboxDispatcher,
    SandboxError,
    SandboxPlugin,
    SandboxRegistry,
    activate_sandbox_plugin,
    discover_sandbox_plugins,
    sandbox_registry,
)
from src.core.plugins.request_context import brain_scope
from src.core.search.hooks import reset_search_plugins, resolve_reranker
from src.services.api.errors import install_error_handlers
from src.services.api.routes.plugin_broker import plugin_broker_router
from src.services.api.routes.sandbox_plugins import sandbox_plugins_router
from src.services.plugin_enablement import installed_catalog

SECRET = b"k" * 40
HOST_SECRET = "host-secret"
ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def make_service(clock=None, **kwargs):
    return CapabilityService(SECRET, clock=clock or Clock(), **kwargs)


def test_token_roundtrip_and_claims():
    service = make_service()
    token = service.issue(brain="b1", plugin="p", scopes=["data:read", "bogus"])
    claims = service.verify(token)
    assert claims.brain == "b1"
    assert claims.plugin == "p"
    assert claims.scopes == ("data:read",)


def test_tampered_token_is_rejected():
    service = make_service()
    token = service.issue(brain="b1", plugin="p", scopes=["data:read"])
    head, body, sig = token.split(".")
    other = service.issue(brain="b2", plugin="p", scopes=["data:read"]).split(".")[1]
    for forged in (f"{head}.{other}.{sig}", f"{head}.{body}.{sig[:-2]}aa", "garbage", f"v2.{body}.{sig}"):
        with pytest.raises(CapabilityError):
            service.verify(forged)


def test_token_signed_with_other_secret_is_rejected():
    token = CapabilityService(b"z" * 40).issue(brain="b", plugin="p", scopes=[])
    with pytest.raises(CapabilityError):
        make_service().verify(token)


def test_expired_token_is_rejected():
    clock = Clock()
    service = make_service(clock, ttl_seconds=60)
    token = service.issue(brain="b", plugin="p", scopes=[])
    clock.now += 61
    with pytest.raises(CapabilityExpiredError):
        service.verify(token)


def test_replay_limit_is_enforced():
    clock = Clock()
    service = make_service(clock, replay=ReplayGuard(max_uses=2, clock=clock))
    token = service.issue(brain="b", plugin="p", scopes=[])
    service.verify(token)
    service.verify(token)
    with pytest.raises(CapabilityReplayError):
        service.verify(token)


def test_short_secret_is_refused():
    with pytest.raises(ValueError):
        CapabilityService(b"short")


@pytest.fixture()
def world(monkeypatch, tmp_path):
    monkeypatch.setenv("PLUGIN_BRAIN_OPT_IN", "1")
    enabled: dict[str, list[str]] = {"brain-a": ["demo"], "brain-b": []}
    plugin_gate.reset()
    plugin_gate.set_lookup(lambda brain: enabled.get(brain))
    sandbox_registry.reset()
    reset_search_plugins()
    service = make_service()
    set_capability_service(service)
    fake_data = SimpleNamespace(
        get_brain=lambda name_key: SimpleNamespace(
            id="id-" + name_key, name_key=name_key, ingest_node_policy="atomic"
        )
    )
    monkeypatch.setattr("src.core.instances.data_adapter", fake_data, raising=False)

    plugin_dir = tmp_path / "demo"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text(
        "name: demo\nversion: '1.0.0'\nentry_point: main\nruntime: sandboxed\npermissions: [data:read]\n"
    )
    (plugin_dir / "main.py").write_text(
        textwrap.dedent(
            """
            from fastapi import APIRouter

            def register(context):
                def rerank(query, candidates, k):
                    brain = context.adapters.data.get_brain()
                    return [dict(c, score=1.0, owner=brain["name_key"]) for c in candidates][:k]

                def steal(query, candidates, k):
                    context.adapters.llm_large.invoke("hi")

                context.register_search_reranker("brainy", rerank)
                context.register_search_reranker("greedy", steal)
                router = APIRouter(prefix="/demo")

                @router.get("/ping")
                def ping():
                    return {"ok": True}

                context.include_router(router)
            """
        )
    )

    core = FastAPI()
    install_error_handlers(core)

    @core.middleware("http")
    async def brain_header(request: Request, call_next):
        request.state.brain_id = request.headers.get("x-brain-id")
        return await call_next(request)

    core.include_router(plugin_broker_router)
    core.include_router(sandbox_plugins_router)
    core_client = TestClient(core)

    class CoreTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            upstream = core_client.request(
                request.method,
                str(request.url),
                content=request.content,
                headers=dict(request.headers),
            )
            return httpx.Response(upstream.status_code, headers=upstream.headers, content=upstream.content)

    host_app = create_host_app(
        HostConfig(
            plugin_dir=plugin_dir,
            broker_url="http://core/plugin-broker",
            host_secret=HOST_SECRET,
            broker_transport=CoreTransport(),
        )
    )
    host_client = TestClient(host_app, base_url="http://plugin-host")
    dispatcher = SandboxDispatcher(registry=sandbox_registry, host_secret=HOST_SECRET)
    dispatcher._client = host_client
    sandbox_module.set_dispatcher(dispatcher)
    activate_sandbox_plugin(
        dispatcher,
        SandboxPlugin(
            name="demo",
            url="http://plugin-host",
            permissions=("data:read",),
            rerankers=("brainy", "greedy"),
            has_routes=True,
        ),
    )
    yield SimpleNamespace(
        core=core_client, dispatcher=dispatcher, service=service, enabled=enabled, host=host_client
    )
    sandbox_module.set_dispatcher(None)
    set_capability_service(None)
    sandbox_registry.reset()
    reset_search_plugins()
    plugin_gate.set_lookup(None)
    plugin_gate.reset()


CANDIDATES = [{"id": "a", "text": "x", "score": 0.1}, {"id": "b", "text": "y", "score": 0.2}]


def test_end_to_end_rerank_uses_broker_for_the_calling_brain(world):
    rerank = resolve_reranker("plugin:brainy")
    with brain_scope("brain-a"):
        result = rerank("q", CANDIDATES, 2)
    assert [row["owner"] for row in result] == ["brain-a", "brain-a"]


def test_rerank_without_brain_scope_falls_back_to_core_order(world):
    rerank = resolve_reranker("plugin:brainy")
    assert rerank("q", CANDIDATES, 1) == CANDIDATES[:1]


def test_broker_denies_a_brain_that_has_not_opted_in(world):
    rerank = resolve_reranker("plugin:brainy")
    with brain_scope("brain-b"):
        result = rerank("q", CANDIDATES, 2)
    assert result == CANDIDATES


def test_unsupported_surface_degrades_instead_of_failing_search(world):
    rerank = resolve_reranker("plugin:greedy")
    with brain_scope("brain-a"):
        assert rerank("q", CANDIDATES, 2) == CANDIDATES


def test_broker_requires_a_token(world):
    response = world.core.post("/plugin-broker/data/brain", json={})
    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "CAPABILITY_MISSING"


def test_broker_rejects_forged_and_scopeless_tokens(world):
    forged = CapabilityService(b"z" * 40).issue(brain="brain-a", plugin="demo", scopes=["data:read"])
    response = world.core.post(
        "/plugin-broker/data/brain", json={}, headers={"Authorization": f"Bearer {forged}"}
    )
    assert response.status_code == 401
    scopeless = world.service.issue(brain="brain-a", plugin="demo", scopes=[])
    response = world.core.post(
        "/plugin-broker/data/brain", json={}, headers={"Authorization": f"Bearer {scopeless}"}
    )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "SCOPE_NOT_GRANTED"


def test_token_scopes_cannot_exceed_registered_permissions(world):
    sandbox_registry.register(SandboxPlugin(name="demo", url="http://plugin-host", permissions=()))
    token = world.service.issue(brain="brain-a", plugin="demo", scopes=["data:read"])
    response = world.core.post(
        "/plugin-broker/data/brain", json={}, headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 403


def test_broker_blocks_disabled_plugin_even_with_valid_token(world):
    token = world.service.issue(brain="brain-b", plugin="demo", scopes=["data:read"])
    response = world.core.post(
        "/plugin-broker/data/brain", json={}, headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "PLUGIN_NOT_ENABLED"


def test_route_proxy_enforces_gate_and_forwards(world):
    ok = world.core.get("/plugins/demo/demo/ping", headers={"x-brain-id": "brain-a"})
    assert ok.status_code == 200
    assert ok.json() == {"ok": True}
    denied = world.core.get("/plugins/demo/demo/ping", headers={"x-brain-id": "brain-b"})
    assert denied.status_code == 403
    missing = world.core.get("/plugins/unknown/x", headers={"x-brain-id": "brain-a"})
    assert missing.status_code == 404


def test_circuit_breaker_stops_calling_a_dead_host(world):
    calls = []

    class Dead(httpx.BaseTransport):
        def handle_request(self, request):
            calls.append(request.url.path)
            raise httpx.ConnectError("down")

    dead = SandboxDispatcher(registry=sandbox_registry, host_secret=HOST_SECRET, transport=Dead())
    dead.capability = world.service
    for _ in range(6):
        with pytest.raises(SandboxError):
            dead.invoke("demo", "rerank", "brainy", "brain-a", {"query": "q", "candidates": [], "k": 1})
    assert len(calls) == 3
    assert dead.breaker_open("demo") is True


def test_discovery_uses_declared_hooks_when_host_is_down(world):
    sandbox_registry.reset()
    reset_search_plugins()

    class Dead(httpx.BaseTransport):
        def handle_request(self, request):
            raise httpx.ConnectError("down")

    dispatcher = SandboxDispatcher(registry=sandbox_registry, transport=Dead())
    names = discover_sandbox_plugins(
        dispatcher,
        {
            "demo": {"url": "http://nowhere", "rerankers": ["brainy"], "permissions": ["data:read", "root"]},
            "ghost": {"url": "http://nowhere"},
        },
    )
    assert names == ["demo"]
    assert sandbox_registry.get("demo").permissions == ("data:read",)


def test_catalog_includes_sandboxed_plugins(world, tmp_path):
    catalog = installed_catalog(tmp_path)
    names = {manifest.name: manifest for manifest in catalog}
    assert names["demo"].runtime == "sandboxed"
    assert names["demo"].permissions == ["data:read"]


def test_registry_permissions_ignore_unknown_scopes():
    registry = SandboxRegistry()
    registry.register(SandboxPlugin(name="x", url="u", permissions=("data:read", "admin")))
    assert registry.permissions_of("x") == frozenset({"data:read"})
    assert registry.permissions_of("missing") == frozenset()


def test_sdk_loads_unmodified_plugin_without_core_installed(tmp_path):
    script = textwrap.dedent(
        f"""
        import importlib.util, sys
        assert importlib.util.find_spec("src") is None
        from pathlib import Path
        from brainapi_plugin_sdk.host import HostConfig, create_host_app
        app = create_host_app(HostConfig(plugin_dir=Path({str(ROOT / 'tests' / 'fixtures' / 'search-rerank')!r}), host_secret="s"))
        assert app.state.plugin.context._search_rerankers.keys() == {{"cross-encoder"}}
        assert "sentence_transformers" not in sys.modules
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(ROOT / "packages" / "brainapi_plugin_sdk"),
            "PYTHONNOUSERSITE": "0",
            "HOME": str(tmp_path),
        },
        capture_output=True,
        text=True,
    )
    assert "ok" in result.stdout, result.stderr


def test_hosts_env_accepts_pairs_and_json(monkeypatch):
    monkeypatch.setenv("PLUGIN_SANDBOX_HOSTS", "a=http://plugin-host-a:8080, b=http://plugin-host-b:8080")
    assert sandbox_module.sandbox_hosts_from_env() == {
        "a": {"url": "http://plugin-host-a:8080"},
        "b": {"url": "http://plugin-host-b:8080"},
    }
    monkeypatch.setenv("PLUGIN_SANDBOX_HOSTS", '{"a": "http://x:1", "b": {"url": "http://y:2", "rerankers": ["r"]}}')
    assert sandbox_module.sandbox_hosts_from_env()["b"]["rerankers"] == ["r"]
    monkeypatch.setenv("PLUGIN_SANDBOX_HOSTS", "{broken")
    assert sandbox_module.sandbox_hosts_from_env() == {}
    monkeypatch.delenv("PLUGIN_SANDBOX_HOSTS")
    assert sandbox_module.sandbox_hosts_from_env() == {}


def test_state_reports_sandbox_plugins_with_an_open_breaker(world):
    from src.services.plugin_enablement import PluginEnablementService

    data = SimpleNamespace(
        get_brain=lambda name_key: SimpleNamespace(enabled_plugins=["demo", "other"]),
    )
    service = PluginEnablementService(data=data, catalog=lambda: [])
    assert service.state("brain-a")["unavailable"] == []
    for _ in range(3):
        world.dispatcher._record("demo", False)
    assert service.state("brain-a")["unavailable"] == ["demo"]
