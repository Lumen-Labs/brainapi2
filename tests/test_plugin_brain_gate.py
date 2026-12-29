from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.constants.data import Brain, TextChunk
from src.core.plugins.celery_gate import (
    install_celery_gate,
    register_task_owners,
    reset_task_owners,
)
from src.core.plugins.context import PluginContext
from src.core.plugins.gate import (
    PluginGate,
    PluginNotEnabledError,
    plugin_gate,
)
from src.core.plugins.manifest import PluginManifest, parse_manifest
from src.core.search.hooks import reset_search_plugins
from src.services.plugin_enablement import (
    BrainNotFoundForPluginsError,
    InvalidPluginNameError,
    PluginEnablementService,
    PluginNotInstalledError,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make_gate(enabled_by_brain, required=True, ttl=10.0):
    clock = FakeClock()
    calls = []

    def lookup(brain_id):
        calls.append(brain_id)
        value = enabled_by_brain.get(brain_id)
        if isinstance(value, Exception):
            raise value
        return value

    gate = PluginGate(lookup=lookup, ttl_seconds=ttl, clock=clock, required=lambda: required)
    return gate, clock, calls


def test_gate_allows_everything_when_opt_in_is_off():
    gate, _, calls = make_gate({}, required=False)
    assert gate.is_enabled("any", "search-rerank") is True
    assert calls == []


def test_gate_denies_brain_without_opt_in_and_allows_after():
    enabled = {"brain1": []}
    gate, clock, _ = make_gate(enabled)
    assert gate.is_enabled("brain1", "search-rerank") is False
    enabled["brain1"] = ["search-rerank"]
    assert gate.is_enabled("brain1", "search-rerank") is False
    gate.invalidate("brain1")
    assert gate.is_enabled("brain1", "search-rerank") is True
    assert gate.is_enabled("brain1", "other") is False


def test_gate_cache_expires():
    enabled = {"brain1": []}
    gate, clock, calls = make_gate(enabled, ttl=10.0)
    gate.is_enabled("brain1", "p")
    gate.is_enabled("brain1", "p")
    assert calls == ["brain1"]
    clock.now = 11.0
    enabled["brain1"] = ["p"]
    assert gate.is_enabled("brain1", "p") is True
    assert calls == ["brain1", "brain1"]


def test_gate_fails_closed_when_lookup_raises_and_unknown_brain():
    gate, _, _ = make_gate({"boom": RuntimeError("db down"), "ghost": None})
    assert gate.is_enabled("boom", "p") is False
    assert gate.is_enabled("ghost", "p") is False


def test_deployment_scope_plugins_are_always_enabled():
    gate, _, _ = make_gate({"brain1": []})
    gate.register_plugin("infra", "deployment")
    assert gate.is_enabled("brain1", "infra") is True
    gate.register_plugin("feature", "brain")
    assert gate.is_enabled("brain1", "feature") is False


def test_require_raises_structured_error():
    gate, _, _ = make_gate({"brain1": []})
    with pytest.raises(PluginNotEnabledError) as info:
        gate.require("brain1", "search-rerank")
    assert info.value.detail()["code"] == "PLUGIN_NOT_ENABLED"
    assert info.value.detail()["plugin"] == "search-rerank"


def test_missing_brain_context_denies_brain_scoped_plugins_when_opt_in_is_on():
    gate, _, _ = make_gate({})
    assert gate.is_enabled(None, "p") is False
    assert gate.is_enabled("", "p") is False
    gate.register_plugin("infra", "deployment")
    assert gate.is_enabled(None, "infra") is True


def test_opt_in_off_keeps_installed_plugins_available():
    gate, _, calls = make_gate({}, required=False)
    assert gate.is_enabled(None, "p") is True
    assert gate.is_enabled("any-brain", "p") is True
    assert calls == []


@pytest.fixture
def global_gate():
    enabled: dict[str, list[str]] = {}
    plugin_gate.reset()
    plugin_gate.set_lookup(lambda brain_id: enabled.get(brain_id))
    plugin_gate._required = lambda: True
    plugin_gate._ttl = 0.0
    yield enabled
    plugin_gate.set_lookup(None)
    plugin_gate._ttl = None
    plugin_gate._required = __import__(
        "src.core.plugins.gate", fromlist=["opt_in_required"]
    ).opt_in_required
    plugin_gate.reset()
    reset_search_plugins()
    reset_task_owners()


def make_context(app=None, mcp=None):
    return PluginContext(
        adapters=MagicMock(),
        prompts=MagicMock(),
        config=MagicMock(),
        app=app,
        mcp=mcp,
    )


def manifest(name, scope="brain"):
    return PluginManifest(name=name, version="1.0.0", entry_point="main", scope=scope)


def test_plugin_routes_are_gated_per_brain(global_gate):
    from fastapi import APIRouter

    app = FastAPI()

    @app.middleware("http")
    async def brain_header(request, call_next):
        request.state.brain_id = request.headers.get("X-Brain-ID")
        return await call_next(request)

    router = APIRouter(prefix="/demo")

    @router.get("/ping")
    def ping():
        return {"ok": True}

    ctx = make_context(app=app)
    with ctx.bind_plugin(manifest("demo")):
        ctx.include_router(router)

    client = TestClient(app)
    global_gate["a"] = ["demo"]
    global_gate["b"] = []
    assert client.get("/demo/ping", headers={"X-Brain-ID": "a"}).status_code == 200
    denied = client.get("/demo/ping", headers={"X-Brain-ID": "b"})
    assert denied.status_code == 403
    assert denied.json()["detail"]["code"] == "PLUGIN_NOT_ENABLED"


def test_deployment_scoped_plugin_routes_are_not_gated(global_gate):
    from fastapi import APIRouter

    app = FastAPI()
    router = APIRouter(prefix="/infra")

    @router.get("/ping")
    def ping():
        return {"ok": True}

    ctx = make_context(app=app)
    with ctx.bind_plugin(manifest("infra", scope="deployment")):
        ctx.include_router(router)
    global_gate["b"] = []
    assert TestClient(app).get("/infra/ping").status_code == 200


def test_plugin_middleware_is_rejected_when_opt_in_required(global_gate):
    ctx = make_context(app=FastAPI())
    with ctx.bind_plugin(manifest("mw")):
        with pytest.raises(RuntimeError):
            ctx.add_middleware(object)
    with ctx.bind_plugin(manifest("mw", scope="deployment")):
        ctx.add_middleware(MagicMock)


def test_mcp_tools_are_gated_on_brain_id_argument(global_gate):
    registered = {}

    class FakeMcp:
        def tool(self, **kwargs):
            def decorator(fn):
                registered[fn.__name__] = fn
                return fn

            return decorator

    ctx = make_context(mcp=FakeMcp())

    def lookup_tool(brain_id: str, q: str):
        return f"{brain_id}:{q}"

    async def async_tool(brain_id: str):
        return brain_id

    def no_brain_tool(q: str):
        return q

    with ctx.bind_plugin(manifest("mcpplug")):
        ctx.register_mcp_tool(lookup_tool)
        ctx.register_mcp_tool(async_tool)
        ctx.register_mcp_tool(no_brain_tool)

    global_gate["a"] = ["mcpplug"]
    global_gate["b"] = []
    assert registered["lookup_tool"]("a", "x") == "a:x"
    assert registered["lookup_tool"](brain_id="a", q="x") == "a:x"
    with pytest.raises(PluginNotEnabledError):
        registered["lookup_tool"]("b", "x")
    assert asyncio.run(registered["async_tool"]("a")) == "a"
    with pytest.raises(PluginNotEnabledError):
        asyncio.run(registered["async_tool"]("b"))
    with pytest.raises(PluginNotEnabledError):
        registered["no_brain_tool"]("x")


def test_search_hooks_enforce_opt_in(global_gate):
    from fastapi import HTTPException

    from src.core.search.hooks import register_search_reranker
    from src.services.api.constants.requests import SearchRequestBody
    from src.services.api.controllers import search as search_mod

    def rerank(query, candidates, k):
        return candidates[:k]

    ctx = make_context()
    with ctx.bind_plugin(manifest("search-rerank")):
        ctx.register_search_reranker("cross-encoder", rerank)

    global_gate["denied"] = []
    global_gate["allowed"] = ["search-rerank"]
    mock_data = MagicMock()
    mock_data.search_bm25.return_value = [(TextChunk(id="one", text="alpha"), 1.0)]

    async def run(brain):
        return await search_mod.search(
            SearchRequestBody(
                query="alpha",
                k=1,
                rerank="plugin:cross-encoder",
                brain_id=brain,
            )
        )

    with (
        patch.object(search_mod.config, "search_enabled", True),
        patch.object(search_mod.config, "search_use_dense", False),
        patch.object(search_mod.config, "search_use_bm25", True),
        patch.object(search_mod, "embeddings_adapter", MagicMock()),
        patch.object(search_mod, "vector_search", MagicMock()),
        patch.object(search_mod, "data_adapter", mock_data),
    ):
        with pytest.raises(HTTPException) as denied:
            asyncio.run(run("denied"))
        assert denied.value.status_code == 403
        assert denied.value.detail["code"] == "PLUGIN_NOT_ENABLED"
        response = asyncio.run(run("allowed"))
        assert [hit.id for hit in response.hits] == ["one"]


def test_celery_plugin_tasks_are_gated(global_gate):
    from celery import Celery

    app = Celery("gate-test")
    install_celery_gate(app)
    register_task_owners(["plug.work"], "plug")
    plugin_gate.register_plugin("plug", "brain")
    ran = []

    @app.task(bind=True, name="plug.work")
    def work(self, brain_id, payload):
        ran.append((brain_id, payload))
        return payload

    @app.task(name="core.work")
    def core_work(brain_id):
        return brain_id

    global_gate["a"] = ["plug"]
    global_gate["b"] = []
    assert work("a", 1) == 1
    with pytest.raises(PluginNotEnabledError):
        work("b", 2)
    with pytest.raises(PluginNotEnabledError):
        work(payload=3)
    assert ran == [("a", 1)]
    assert core_work("b") == "b"


class FakeData:
    def __init__(self, brains):
        self.brains = {name: Brain(name_key=name, enabled_plugins=list(p)) for name, p in brains.items()}
        self.writes = []

    def get_brain(self, name_key):
        return self.brains.get(name_key)

    def set_brain_enabled_plugins(self, name_key, plugins):
        self.writes.append((name_key, list(plugins)))
        self.brains[name_key].enabled_plugins = list(plugins)
        return self.brains[name_key]


def make_service(brains, installed=("search-rerank",)):
    data = FakeData(brains)
    gate = PluginGate(lookup=lambda b: [], ttl_seconds=0, required=lambda: True)
    service = PluginEnablementService(
        data=data,
        catalog=lambda: [manifest(name) for name in installed],
        gate=gate,
    )
    return service, data


def test_enable_disable_roundtrip_and_idempotency():
    service, data = make_service({"a": []})
    state = service.enable("a", "search-rerank")
    assert state["enabled"] == ["search-rerank"]
    service.enable("a", "search-rerank")
    assert data.writes == [("a", ["search-rerank"])]
    state = service.disable("a", "search-rerank")
    assert state["enabled"] == []
    service.disable("a", "search-rerank")
    assert len(data.writes) == 2


def test_enable_rejects_unknown_brain_plugin_and_bad_names():
    service, _ = make_service({"a": []})
    with pytest.raises(BrainNotFoundForPluginsError):
        service.enable("ghost", "search-rerank")
    with pytest.raises(PluginNotInstalledError):
        service.enable("a", "not-installed")
    with pytest.raises(InvalidPluginNameError):
        service.enable("a", "../etc")


def test_replace_sets_exact_desired_state():
    service, data = make_service({"a": ["old"]}, installed=("x", "y"))
    state = service.replace("a", ["y", "x", "y"])
    assert state["enabled"] == ["x", "y"]
    service.replace("a", ["x", "y"])
    assert len(data.writes) == 1
    with pytest.raises(PluginNotInstalledError):
        service.replace("a", ["x", "missing"])


def test_isolation_between_brains():
    service, data = make_service({"a": [], "b": []})
    service.enable("a", "search-rerank")
    assert data.brains["b"].enabled_plugins == []


def test_manifest_parses_scope_runtime_permissions(tmp_path):
    path = tmp_path / "plugin.yaml"
    path.write_text(
        "name: x\nversion: '1.0.0'\nentry_point: main\nscope: deployment\n"
        "runtime: sandboxed\npermissions: [data:read]\nresources: {memory_mb: 512}\n"
    )
    parsed = parse_manifest(path)
    assert (parsed.scope, parsed.runtime) == ("deployment", "sandboxed")
    assert parsed.permissions == ["data:read"]
    assert parsed.resources == {"memory_mb": 512}
    assert parsed.validate() == []
    parsed.scope = "weird"
    parsed.permissions = ["root:all"]
    errors = parsed.validate()
    assert any("scope" in e for e in errors)
    assert any("permissions" in e for e in errors)


def test_brain_model_defaults_and_backward_compat():
    assert Brain(name_key="a").enabled_plugins == []
    assert Brain.model_validate({"name_key": "a", "pat": "p"}).enabled_plugins == []


def test_system_routes_use_service(monkeypatch, tmp_path):
    from src.services.api.routes import brain_plugins as module

    (tmp_path / "search-rerank").mkdir()
    (tmp_path / "search-rerank" / "plugin.yaml").write_text(
        "name: search-rerank\nversion: '0.1.0'\nentry_point: main\n"
    )
    data = FakeData({"a": []})
    monkeypatch.setattr(module, "data_adapter", data)
    app = FastAPI()
    app.state.plugins_dir = tmp_path
    app.include_router(module.brain_plugins_router)
    client = TestClient(app)

    put = client.put("/system/brains/a/plugins/search-rerank")
    assert put.status_code == 200
    assert put.json()["enabled"] == ["search-rerank"]
    listed = client.get("/system/brains/a/plugins").json()
    assert listed["installed"][0]["name"] == "search-rerank"
    assert listed["unavailable"] == []
    assert client.put("/system/brains/a/plugins/nope").status_code == 404
    assert client.put("/system/brains/ghost/plugins/search-rerank").status_code == 404
    assert client.put("/system/brains/a/plugins/BAD NAME").status_code == 400
    assert client.delete("/system/brains/a/plugins/search-rerank").json()["enabled"] == []
    replaced = client.put("/system/brains/a/plugins", json={"plugins": ["search-rerank"]})
    assert replaced.json()["enabled"] == ["search-rerank"]
