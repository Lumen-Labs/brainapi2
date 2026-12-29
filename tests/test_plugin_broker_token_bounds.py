from __future__ import annotations

import fnmatch
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from src.core.plugins.capability import CapabilityService, set_capability_service
from src.core.plugins.gate import plugin_gate
from src.core.plugins.sandbox import SandboxPlugin, sandbox_registry
from src.core.plugins.storage import PluginStorage, RateLimiter
from src.lib.redis.client import RedisClient
from src.services.api.errors import install_error_handlers
from src.services.api.middlewares.auth import BrainPATMiddleware
from src.services.api.middlewares.brains import BrainMiddleware
from src.services.api.routes import plugin_broker as broker_module
from src.services.api.routes.plugin_broker import plugin_broker_router, set_broker_backends
from src.services.api.routes.sandbox_plugins import sandbox_plugins_router

SECRET = b"k" * 40
ALL_SCOPES = ["data:read", "graph:read", "vector:read", "llm:small", "storage:own"]
BROKER_CALLS = [
    ("POST", "/plugin-broker/data/brain", {"json": {}}),
    ("GET", "/plugin-broker/storage", {}),
    ("GET", "/plugin-broker/storage/k", {}),
    ("PUT", "/plugin-broker/storage/k", {"json": {"value": "v"}}),
    ("DELETE", "/plugin-broker/storage/k", {}),
    ("POST", "/plugin-broker/llm/small", {"json": {"prompt": "hi"}}),
    ("POST", "/plugin-broker/vector/passages", {"json": {"query": "q"}}),
    ("POST", "/plugin-broker/graph/entities", {"json": {"query": "q"}}),
]


class FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.store[key] = value
        return True

    def delete(self, *keys):
        return sum(1 for key in keys if self.store.pop(key, None) is not None)

    def scan_iter(self, match="*", count=100):
        return iter([key for key in list(self.store) if fnmatch.fnmatch(key, match)])

    def hset(self, *args, **kwargs):
        return 1


def make_cache():
    client = RedisClient.__new__(RedisClient)
    client.client = FakeRedis()
    return client


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture()
def broker(monkeypatch):
    monkeypatch.setenv("PLUGIN_BRAIN_OPT_IN", "1")
    enabled = {"brain-a": ["alpha", "beta"], "brain-b": ["alpha"]}
    plugin_gate.reset()
    plugin_gate.set_lookup(lambda brain: enabled.get(brain))
    sandbox_registry.reset()
    sandbox_registry.register(SandboxPlugin(name="alpha", url="http://x", permissions=tuple(ALL_SCOPES)))
    sandbox_registry.register(SandboxPlugin(name="beta", url="http://x", permissions=tuple(ALL_SCOPES)))
    clock = Clock()
    service = CapabilityService(SECRET, ttl_seconds=60, clock=clock)
    set_capability_service(service)
    cache = make_cache()
    set_broker_backends(PluginStorage(cache), RateLimiter(cache, clock=clock))
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(plugin_broker_router)
    client = TestClient(app)
    yield SimpleNamespace(client=client, service=service, clock=clock, enabled=enabled, cache=cache)
    set_broker_backends(None, None)
    set_capability_service(None)
    sandbox_registry.reset()
    plugin_gate.set_lookup(None)
    plugin_gate.reset()


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _call(client, method, path, token=None, **kwargs):
    headers = dict(kwargs.pop("headers", {}))
    if token is not None:
        headers.update(_auth(token))
    return client.request(method, path, headers=headers, **kwargs)


def test_every_broker_route_rejects_missing_expired_and_forged_tokens(broker):
    routes = [route for route in plugin_broker_router.routes if isinstance(route, APIRoute)]
    assert len(routes) == len(BROKER_CALLS)
    valid = broker.service.issue(brain="brain-a", plugin="alpha", scopes=ALL_SCOPES)
    forged = CapabilityService(b"z" * 40).issue(brain="brain-a", plugin="alpha", scopes=ALL_SCOPES)
    head, body, sig = valid.split(".")
    swapped = broker.service.issue(brain="brain-b", plugin="alpha", scopes=ALL_SCOPES).split(".")[1]
    rewritten = f"{head}.{swapped}.{sig}"
    broker.clock.now += 61
    for method, path, kwargs in BROKER_CALLS:
        missing = _call(broker.client, method, path, **kwargs)
        assert missing.status_code == 401, path
        assert missing.json()["detail"]["code"] == "CAPABILITY_MISSING"
        expired = _call(broker.client, method, path, token=valid, **kwargs)
        assert expired.status_code == 401, path
        assert expired.json()["detail"]["code"] == "CAPABILITY_EXPIRED"
        bad_sig = _call(broker.client, method, path, token=forged, **kwargs)
        assert bad_sig.status_code == 401, path
        rewritten_resp = _call(broker.client, method, path, token=rewritten, **kwargs)
        assert rewritten_resp.status_code == 401, path


def test_token_for_one_brain_cannot_read_or_write_another_brain(broker, monkeypatch):
    seen = {}

    def fake_dense(vector_search, vector, brain_id, k, extras_out=None):
        seen["vector"] = brain_id
        return ["c1"], {"c1": 0.1}

    def fake_entities(**kwargs):
        seen["graph"] = kwargs["brain_id"]
        return [SimpleNamespace(id="n1", score=0.9, snippet="s", labels=["Person"])]

    monkeypatch.setattr(
        "src.core.instances.data_adapter",
        SimpleNamespace(
            get_brain=lambda name_key: SimpleNamespace(
                id="id-" + name_key, name_key=name_key, ingest_node_policy="atomic"
            ),
            get_text_chunks_by_ids=lambda ids, flag, brain: (
                seen.update(chunks=brain) or [SimpleNamespace(id="c1", text="one")],
                None,
            ),
        ),
        raising=False,
    )
    monkeypatch.setattr("src.core.search.hybrid.collect_dense_passages", fake_dense)
    monkeypatch.setattr("src.core.search.graph_channels.collect_entity_hits", fake_entities)
    monkeypatch.setattr(broker_module, "_embed", lambda query: [0.1])
    monkeypatch.setattr(broker_module, "_vector_search", lambda: object())
    monkeypatch.setattr(
        "src.core.instances.llm_small_adapter",
        SimpleNamespace(generate_text=lambda prompt, max_tokens=None: "answer"),
        raising=False,
    )

    token_a = broker.service.issue(brain="brain-a", plugin="alpha", scopes=ALL_SCOPES)
    token_b = broker.service.issue(brain="brain-b", plugin="alpha", scopes=ALL_SCOPES)
    assert _call(
        broker.client, "PUT", "/plugin-broker/storage/k", token=token_a, json={"value": "from-a"}
    ).status_code == 200
    assert _call(
        broker.client, "PUT", "/plugin-broker/storage/k", token=token_b, json={"value": "from-b"}
    ).status_code == 200

    stolen = _call(
        broker.client,
        "GET",
        "/plugin-broker/storage/k",
        token=token_a,
        headers={"X-Brain-ID": "brain-b"},
        params={"brain_id": "brain-b", "brain": "brain-b"},
    )
    assert stolen.status_code == 200
    assert stolen.json()["value"] == "from-a"
    brain = _call(
        broker.client,
        "POST",
        "/plugin-broker/data/brain",
        token=token_a,
        json={"brain": "brain-b", "brain_id": "brain-b", "name_key": "brain-b"},
        headers={"X-Brain-ID": "brain-b"},
    )
    assert brain.json()["name_key"] == "brain-a"
    assert _call(
        broker.client,
        "POST",
        "/plugin-broker/vector/passages",
        token=token_a,
        json={"query": "q", "brain_id": "brain-b"},
    ).status_code == 200
    assert seen["vector"] == "brain-a" and seen["chunks"] == "brain-a"
    assert _call(
        broker.client,
        "POST",
        "/plugin-broker/graph/entities",
        token=token_a,
        json={"query": "q", "brain_id": "brain-b"},
    ).status_code == 200
    assert seen["graph"] == "brain-a"
    assert _call(
        broker.client, "GET", "/plugin-broker/storage/k", token=token_b
    ).json()["value"] == "from-b"


def test_token_for_one_plugin_cannot_act_as_another_plugin(broker):
    token_alpha = broker.service.issue(brain="brain-a", plugin="alpha", scopes=ALL_SCOPES)
    token_beta = broker.service.issue(brain="brain-a", plugin="beta", scopes=ALL_SCOPES)
    assert _call(
        broker.client, "PUT", "/plugin-broker/storage/k", token=token_alpha, json={"value": "alpha"}
    ).status_code == 200
    assert _call(
        broker.client, "PUT", "/plugin-broker/storage/k", token=token_beta, json={"value": "beta"}
    ).status_code == 200
    assert _call(broker.client, "GET", "/plugin-broker/storage/k", token=token_alpha).json()["value"] == "alpha"
    assert _call(broker.client, "GET", "/plugin-broker/storage/k", token=token_beta).json()["value"] == "beta"

    head, body, sig = token_alpha.split(".")
    other_body = token_beta.split(".")[1]
    rewritten = _call(
        broker.client,
        "GET",
        "/plugin-broker/storage/k",
        token=f"{head}.{other_body}.{sig}",
    )
    assert rewritten.status_code == 401

    broker.enabled["brain-a"] = ["alpha"]
    plugin_gate.invalidate()
    denied = _call(broker.client, "GET", "/plugin-broker/storage/k", token=token_beta)
    assert denied.status_code == 403
    assert denied.json()["detail"]["code"] == "PLUGIN_NOT_ENABLED"
    assert _call(broker.client, "GET", "/plugin-broker/storage/k", token=token_alpha).status_code == 200


def test_blank_brain_or_plugin_claim_is_rejected(broker):
    blank_brain = broker.service.issue(brain="", plugin="alpha", scopes=ALL_SCOPES)
    blank_plugin = broker.service.issue(brain="brain-a", plugin="", scopes=ALL_SCOPES)
    for token in (blank_brain, blank_plugin):
        response = _call(broker.client, "GET", "/plugin-broker/storage/k", token=token)
        assert response.status_code == 401
        assert response.json()["detail"]["code"] == "CAPABILITY_INVALID"


def test_sandbox_proxy_requires_normal_auth_and_opt_in(monkeypatch):
    monkeypatch.setenv("PLUGIN_BRAIN_OPT_IN", "1")
    enabled = {"braina": ["demo"]}
    plugin_gate.reset()
    plugin_gate.set_lookup(lambda brain: enabled.get(brain))
    sandbox_registry.reset()
    sandbox_registry.register(
        SandboxPlugin(name="demo", url="http://plugin-host", permissions=("data:read",), has_routes=True)
    )
    monkeypatch.setattr(
        "src.services.api.middlewares.brains.data_adapter",
        SimpleNamespace(
            get_brain=lambda name_key: SimpleNamespace(id="id-" + name_key, name_key=name_key),
            create_brain=lambda name_key: SimpleNamespace(id="id-" + name_key, name_key=name_key),
        ),
    )
    monkeypatch.setattr(
        "src.services.api.middlewares.brains.cache_adapter",
        SimpleNamespace(get=lambda key, brain_id: "cached", set=lambda **kwargs: None),
    )
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(sandbox_plugins_router)
    app.add_middleware(BrainPATMiddleware)
    app.add_middleware(BrainMiddleware)
    client = TestClient(app)
    try:
        missing = client.get("/plugins/demo/ping")
        assert missing.status_code == 401
        denied = client.get(
            "/plugins/demo/ping",
            headers={"BrainPAT": "test-token", "X-Brain-ID": "brainb"},
        )
        assert denied.status_code == 403, denied.text
        assert denied.json()["detail"]["code"] == "PLUGIN_NOT_ENABLED"
    finally:
        sandbox_registry.reset()
        plugin_gate.set_lookup(None)
        plugin_gate.reset()


def test_opt_in_flag_off_does_not_block_an_installed_plugin(monkeypatch):
    monkeypatch.delenv("PLUGIN_BRAIN_OPT_IN", raising=False)
    plugin_gate.reset()
    plugin_gate.set_lookup(lambda brain: [])
    try:
        assert plugin_gate.required() is False
        plugin_gate.require("brain-without-enablement", "demo")
    finally:
        plugin_gate.set_lookup(None)
        plugin_gate.reset()


def test_opt_in_flag_on_blocks_a_brain_that_has_not_enabled_the_plugin(monkeypatch):
    monkeypatch.setenv("PLUGIN_BRAIN_OPT_IN", "1")
    plugin_gate.reset()
    plugin_gate.set_lookup(lambda brain: [])
    try:
        assert plugin_gate.required() is True
        with pytest.raises(Exception) as info:
            plugin_gate.require("brain-without-enablement", "demo")
        assert info.value.detail()["code"] == "PLUGIN_NOT_ENABLED"
    finally:
        plugin_gate.set_lookup(None)
        plugin_gate.reset()
