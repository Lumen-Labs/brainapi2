from __future__ import annotations

import fnmatch
import textwrap
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from brainapi_plugin_sdk.host import HostConfig, create_host_app
from src.core.plugins import sandbox as sandbox_module
from src.core.plugins.capability import CapabilityService, set_capability_service
from src.core.plugins.gate import plugin_gate
from src.core.plugins.sandbox import SandboxDispatcher, SandboxPlugin, activate_sandbox_plugin, sandbox_registry
from src.core.plugins.storage import MAX_KEYS, MAX_VALUE_BYTES, PluginStorage, RateLimiter
from src.core.search.hooks import reset_search_plugins, resolve_reranker
from src.core.plugins.request_context import brain_scope
from src.lib.redis.client import RedisClient
from src.services.api.errors import install_error_handlers
from src.services.api.routes import plugin_broker as broker_module
from src.services.api.routes.plugin_broker import plugin_broker_router, set_broker_backends

SECRET = b"k" * 40
HOST_SECRET = "host-secret"
ALL_SCOPES = ["data:read", "graph:read", "vector:read", "llm:small", "storage:own"]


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
    now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture()
def broker(monkeypatch):
    monkeypatch.setenv("PLUGIN_BRAIN_OPT_IN", "1")
    enabled = {"brain-a": ["demo", "other"], "brain-b": ["demo"]}
    plugin_gate.reset()
    plugin_gate.set_lookup(lambda brain: enabled.get(brain))
    sandbox_registry.reset()
    for name in ("demo", "other"):
        sandbox_registry.register(SandboxPlugin(name=name, url="http://x", permissions=tuple(ALL_SCOPES)))
    service = CapabilityService(SECRET)
    set_capability_service(service)
    cache = make_cache()
    clock = Clock()
    set_broker_backends(PluginStorage(cache), RateLimiter(cache, clock=clock))
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(plugin_broker_router)
    client = TestClient(app)

    def call(method, path, brain="brain-a", plugin="demo", scopes=None, **kwargs):
        token = service.issue(brain=brain, plugin=plugin, scopes=ALL_SCOPES if scopes is None else scopes)
        return client.request(method, f"/plugin-broker{path}", headers={"Authorization": f"Bearer {token}"}, **kwargs)

    yield SimpleNamespace(call=call, cache=cache, clock=clock, client=client)
    set_broker_backends(None, None)
    set_capability_service(None)
    sandbox_registry.reset()
    plugin_gate.set_lookup(None)
    plugin_gate.reset()


def test_storage_roundtrip(broker):
    assert broker.call("GET", "/storage/color").json() == {"value": None}
    assert broker.call("PUT", "/storage/color", json={"value": "blue"}).status_code == 200
    assert broker.call("GET", "/storage/color").json() == {"value": "blue"}
    assert broker.call("GET", "/storage").json() == {"keys": ["color"]}
    assert broker.call("DELETE", "/storage/color").json() == {"deleted": True}
    assert broker.call("DELETE", "/storage/color").json() == {"deleted": False}
    assert broker.cache.client.store == {}


def test_storage_is_isolated_per_brain_and_per_plugin(broker):
    broker.call("PUT", "/storage/k", json={"value": "a-demo"})
    broker.call("PUT", "/storage/k", brain="brain-b", json={"value": "b-demo"})
    broker.call("PUT", "/storage/k", plugin="other", json={"value": "a-other"})
    assert broker.call("GET", "/storage/k").json()["value"] == "a-demo"
    assert broker.call("GET", "/storage/k", brain="brain-b").json()["value"] == "b-demo"
    assert broker.call("GET", "/storage/k", plugin="other").json()["value"] == "a-other"


def test_storage_requires_the_scope(broker):
    response = broker.call("GET", "/storage/k", scopes=["data:read"])
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "SCOPE_NOT_GRANTED"


def test_storage_limits(broker):
    assert broker.call("PUT", "/storage/big", json={"value": "x" * (MAX_VALUE_BYTES + 1)}).status_code == 413
    for bad in ("a b", "a/b", "x" * 200, "a%2fb"):
        assert broker.call("PUT", f"/storage/{bad}", json={"value": "v"}).status_code in (404, 422)
    for index in range(MAX_KEYS):
        assert broker.call("PUT", f"/storage/k{index}", json={"value": "v"}).status_code == 200
    assert broker.call("PUT", "/storage/overflow", json={"value": "v"}).status_code == 413
    assert broker.call("PUT", "/storage/k0", json={"value": "changed"}).status_code == 200


def test_brain_clear_purges_plugin_storage_and_counters(broker):
    broker.call("PUT", "/storage/k", json={"value": "v"})
    broker.call("PUT", "/storage/k", brain="brain-b", json={"value": "v"})
    broker.call("POST", "/llm/small", json={"prompt": "hi"})
    assert any(key.startswith("brain-a:plugin-") for key in broker.cache.client.store)
    broker.cache.clear_brain_data("brain-a")
    assert not any(key.startswith("brain-a:") for key in broker.cache.client.store)
    assert broker.call("GET", "/storage/k", brain="brain-b").json()["value"] == "v"


def test_llm_small_is_scoped_limited_and_bounded(broker, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "src.core.instances.llm_small_adapter",
        SimpleNamespace(generate_text=lambda prompt, max_tokens=None: calls.append((prompt, max_tokens)) or "answer"),
        raising=False,
    )
    assert broker.call("POST", "/llm/small", scopes=["data:read"], json={"prompt": "hi"}).status_code == 403
    ok = broker.call("POST", "/llm/small", json={"prompt": "hi", "max_tokens": 64})
    assert ok.json() == {"text": "answer"}
    assert calls == [("hi", 64)]
    assert broker.call("POST", "/llm/small", json={"prompt": "x" * 9000}).status_code == 422
    assert broker.call("POST", "/llm/small", json={"prompt": "hi", "max_tokens": 5000}).status_code == 422
    for _ in range(19):
        assert broker.call("POST", "/llm/small", json={"prompt": "hi"}).status_code == 200
    assert broker.call("POST", "/llm/small", json={"prompt": "hi"}).status_code == 429
    assert broker.call("POST", "/llm/small", brain="brain-b", json={"prompt": "hi"}).status_code == 200
    broker.clock.now += 120
    assert broker.call("POST", "/llm/small", json={"prompt": "hi"}).status_code == 200


def test_llm_failures_do_not_leak_details(broker, monkeypatch):
    def boom(prompt, max_tokens=None):
        raise RuntimeError("api key sk-secret")

    monkeypatch.setattr("src.core.instances.llm_small_adapter", SimpleNamespace(generate_text=boom), raising=False)
    response = broker.call("POST", "/llm/small", json={"prompt": "hi"})
    assert response.status_code == 502
    assert "sk-secret" not in response.text


def test_vector_passages_use_the_token_brain(broker, monkeypatch):
    seen = {}

    def fake_dense(vector_search, vector, brain_id, k, extras_out=None):
        seen.update(brain=brain_id, k=k)
        return ["c1", "c2"], {"c1": 0.1, "c2": 0.2}

    monkeypatch.setattr("src.core.search.hybrid.collect_dense_passages", fake_dense)
    monkeypatch.setattr(broker_module, "_embed", lambda query: [0.1, 0.2])
    monkeypatch.setattr(broker_module, "_vector_search", lambda: object())
    chunks = [SimpleNamespace(id="c1", text="one"), SimpleNamespace(id="c2", text="t" * 5000)]
    monkeypatch.setattr(
        "src.core.instances.data_adapter",
        SimpleNamespace(get_text_chunks_by_ids=lambda ids, flag, brain: (chunks, None)),
        raising=False,
    )
    response = broker.call("POST", "/vector/passages", brain="brain-b", json={"query": "q", "k": 2})
    assert response.status_code == 200
    assert seen == {"brain": "brain-b", "k": 2}
    passages = response.json()["passages"]
    assert [item["id"] for item in passages] == ["c1", "c2"]
    assert len(passages[1]["text"]) == 2000
    assert broker.call("POST", "/vector/passages", scopes=["data:read"], json={"query": "q"}).status_code == 403
    assert broker.call("POST", "/vector/passages", json={"query": "q", "k": 500}).status_code == 422


def test_graph_entities_use_the_token_brain(broker, monkeypatch):
    seen = {}

    def fake_entities(**kwargs):
        seen.update(kwargs)
        return [SimpleNamespace(id="n1", score=0.9, snippet="s" * 3000, labels=["Person"])]

    monkeypatch.setattr("src.core.search.graph_channels.collect_entity_hits", fake_entities)
    monkeypatch.setattr(broker_module, "_embed", lambda query: [0.1])
    monkeypatch.setattr(broker_module, "_vector_search", lambda: object())
    monkeypatch.setattr("src.core.instances.graph_adapter", object(), raising=False)
    response = broker.call("POST", "/graph/entities", json={"query": "q", "k": 3})
    assert response.status_code == 200
    assert seen["brain_id"] == "brain-a" and seen["k"] == 3
    entity = response.json()["entities"][0]
    assert entity["labels"] == ["Person"] and len(entity["snippet"]) == 2000
    assert broker.call("POST", "/graph/entities", scopes=["vector:read"], json={"query": "q"}).status_code == 403


def test_sdk_exposes_storage_and_llm_through_the_host(broker, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "src.core.instances.llm_small_adapter",
        SimpleNamespace(generate_text=lambda prompt, max_tokens=None: f"echo:{prompt}"),
        raising=False,
    )
    plugin_dir = tmp_path / "demo"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text(
        "name: demo\nversion: '1.0.0'\nentry_point: main\nruntime: sandboxed\npermissions: [storage:own, llm:small]\n"
    )
    (plugin_dir / "main.py").write_text(
        textwrap.dedent(
            """
            def register(context):
                def rerank(query, candidates, k):
                    count = int(context.storage.get("count") or "0") + 1
                    context.storage.put("count", str(count))
                    text = context.adapters.llm_small.generate_text("ping", 16)
                    return [dict(c, score=float(count), note=text) for c in candidates][:k]

                context.register_search_reranker("counter", rerank)
            """
        )
    )

    class CoreTransport(httpx.BaseTransport):
        def handle_request(self, request):
            upstream = broker.client.request(
                request.method, str(request.url), content=request.content, headers=dict(request.headers)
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
    dispatcher = SandboxDispatcher(registry=sandbox_registry, host_secret=HOST_SECRET)
    dispatcher._client = TestClient(host_app, base_url="http://plugin-host")
    sandbox_module.set_dispatcher(dispatcher)
    reset_search_plugins()
    try:
        activate_sandbox_plugin(
            dispatcher,
            SandboxPlugin(
                name="demo",
                url="http://plugin-host",
                permissions=("storage:own", "llm:small"),
                rerankers=("counter",),
            ),
        )
        rerank = resolve_reranker("plugin:counter")
        candidates = [{"id": "a", "text": "t", "score": 0.0}]
        with brain_scope("brain-a"):
            first = rerank("q", candidates, 1)
            second = rerank("q", candidates, 1)
        assert first[0]["score"] == 1.0 and second[0]["score"] == 2.0
        assert second[0]["note"] == "echo:ping"
        with brain_scope("brain-b"):
            assert rerank("q", candidates, 1)[0]["score"] == 1.0
    finally:
        sandbox_module.set_dispatcher(None)
        reset_search_plugins()
