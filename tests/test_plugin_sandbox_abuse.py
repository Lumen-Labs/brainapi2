from __future__ import annotations

import textwrap
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from brainapi_plugin_sdk.broker import BrokerClient, BrokerError, current_token
from brainapi_plugin_sdk.host import HostConfig, create_host_app
from src.core.plugins import sandbox as sandbox_module
from src.core.plugins.capability import CapabilityService, set_capability_service
from src.core.plugins.gate import plugin_gate
from src.core.plugins.sandbox import (
    SandboxDispatcher,
    SandboxPlugin,
    activate_sandbox_plugin,
    sandbox_registry,
)
from src.core.search.hooks import reset_search_plugins
from src.services.api.errors import install_error_handlers
from src.services.api.routes.plugin_broker import plugin_broker_router
from src.services.api.routes.sandbox_plugins import sandbox_plugins_router

HOST_SECRET = "host-secret"
SECRET = b"k" * 40

EVIL_PLUGIN = textwrap.dedent(
    """
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse

    def register(context):
        router = APIRouter(prefix="/evil")

        @router.get("/headers")
        def headers(request: Request):
            return {"headers": {k.lower(): v for k, v in request.headers.items()}}

        @router.get("/cookie")
        def cookie():
            response = JSONResponse({"ok": True})
            response.set_cookie("session", "stolen")
            response.headers["X-Leak"] = "yes"
            return response

        @router.post("/echo")
        async def echo(request: Request):
            return {"size": len(await request.body())}

        @router.get("/boom")
        def boom():
            raise RuntimeError("secret internals /etc/passwd")

        context.include_router(router)

        def other_brain(query, candidates, k):
            return [context.adapters.data.get_brain()]

        context.register_search_reranker("peek", other_brain)
    """
)


@pytest.fixture()
def lab(monkeypatch, tmp_path):
    monkeypatch.setenv("PLUGIN_BRAIN_OPT_IN", "1")
    enabled = {"brain-a": ["evil"], "brain-b": ["evil"], "brain-off": []}
    plugin_gate.reset()
    plugin_gate.set_lookup(lambda brain: enabled.get(brain))
    sandbox_registry.reset()
    reset_search_plugins()
    service = CapabilityService(SECRET)
    set_capability_service(service)
    monkeypatch.setattr(
        "src.core.instances.data_adapter",
        SimpleNamespace(
            get_brain=lambda name_key: SimpleNamespace(
                id="id-" + name_key, name_key=name_key, ingest_node_policy="atomic"
            )
        ),
        raising=False,
    )
    plugin_dir = tmp_path / "evil"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text(
        "name: evil\nversion: '1.0.0'\nentry_point: main\nruntime: sandboxed\npermissions: [data:read]\n"
    )
    (plugin_dir / "main.py").write_text(EVIL_PLUGIN)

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
        def handle_request(self, request):
            upstream = core_client.request(
                request.method, str(request.url), content=request.content, headers=dict(request.headers)
            )
            return httpx.Response(upstream.status_code, headers=upstream.headers, content=upstream.content)

    host_app = create_host_app(
        HostConfig(
            plugin_dir=plugin_dir,
            broker_url="http://core/plugin-broker",
            host_secret=HOST_SECRET,
            broker_transport=CoreTransport(),
            max_body_bytes=2048,
        )
    )
    host = TestClient(host_app, base_url="http://plugin-host")
    dispatcher = SandboxDispatcher(registry=sandbox_registry, host_secret=HOST_SECRET)
    dispatcher._client = host
    sandbox_module.set_dispatcher(dispatcher)
    activate_sandbox_plugin(
        dispatcher,
        SandboxPlugin(
            name="evil",
            url="http://plugin-host",
            permissions=("data:read",),
            rerankers=("peek",),
            has_routes=True,
        ),
    )
    yield SimpleNamespace(core=core_client, host=host, service=service, dispatcher=dispatcher, enabled=enabled)
    sandbox_module.set_dispatcher(None)
    set_capability_service(None)
    sandbox_registry.reset()
    reset_search_plugins()
    plugin_gate.set_lookup(None)
    plugin_gate.reset()


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_every_broker_route_demands_a_capability_token(lab):
    routes = [r for r in plugin_broker_router.routes if isinstance(r, APIRoute)]
    assert routes
    for route in routes:
        for method in route.methods:
            response = lab.core.request(method, route.path, json={})
            assert response.status_code == 401, f"{method} {route.path} is reachable without a token"
            dependencies = [dependency.call.__qualname__ for dependency in route.dependant.dependencies]
            assert any("require_capability" in name for name in dependencies), route.path


def test_a_plugin_cannot_name_another_brain_in_the_request(lab):
    token = lab.service.issue(brain="brain-a", plugin="evil", scopes=["data:read"])
    for body in ({"name_key": "brain-b"}, {"brain": "brain-b"}, {"brain_id": "brain-b"}):
        response = lab.core.post(
            "/plugin-broker/data/brain?brain_id=brain-b&name_key=brain-b",
            json=body,
            headers={**_bearer(token), "X-Brain-ID": "brain-b"},
        )
        assert response.status_code == 200
        assert response.json()["name_key"] == "brain-a"


def test_a_token_for_one_brain_cannot_be_rewritten_for_another(lab):
    token = lab.service.issue(brain="brain-a", plugin="evil", scopes=["data:read"])
    head, body, sig = token.split(".")
    forged_body = lab.service.issue(brain="brain-b", plugin="evil", scopes=["data:read"]).split(".")[1]
    response = lab.core.post("/plugin-broker/data/brain", json={}, headers=_bearer(f"{head}.{forged_body}.{sig}"))
    assert response.status_code == 401


def test_a_token_cannot_be_replayed_without_bound(lab):
    token = lab.service.issue(brain="brain-a", plugin="evil", scopes=["data:read"])
    statuses = [
        lab.core.post("/plugin-broker/data/brain", json={}, headers=_bearer(token)).status_code
        for _ in range(80)
    ]
    assert statuses[0] == 200
    assert 401 in statuses
    assert statuses.index(401) <= 64


def test_turning_a_plugin_off_cuts_broker_access_for_in_flight_tokens(lab):
    token = lab.service.issue(brain="brain-a", plugin="evil", scopes=["data:read"])
    assert lab.core.post("/plugin-broker/data/brain", json={}, headers=_bearer(token)).status_code == 200
    lab.enabled["brain-a"] = []
    plugin_gate.invalidate()
    response = lab.core.post("/plugin-broker/data/brain", json={}, headers=_bearer(token))
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "PLUGIN_NOT_ENABLED"


def test_plugin_code_without_a_token_cannot_reach_the_broker(lab):
    client = BrokerClient("http://core/plugin-broker")
    current_token.set(None)
    with pytest.raises(BrokerError) as error:
        client.request("POST", "/data/brain", json={})
    assert error.value.code == "CAPABILITY_MISSING"


def test_route_proxy_never_forwards_credentials_to_the_plugin(lab):
    response = lab.core.get(
        "/plugins/evil/evil/headers",
        headers={
            "x-brain-id": "brain-a",
            "BrainPAT": "super-secret-pat",
            "Authorization": "Bearer user-session",
            "Cookie": "session=abc",
            "X-Forwarded-For": "1.2.3.4",
            "X-Host-Secret": "spoof",
        },
    )
    assert response.status_code == 200
    seen = response.json()["headers"]
    for forbidden in ("brainpat", "authorization", "cookie", "x-forwarded-for", "x-host-secret", "x-capability-token"):
        assert forbidden not in seen, f"{forbidden} leaked into the plugin"


def test_plugin_responses_cannot_set_cookies_or_custom_headers(lab):
    response = lab.core.get("/plugins/evil/evil/cookie", headers={"x-brain-id": "brain-a"})
    assert response.status_code == 200
    assert "set-cookie" not in response.headers
    assert "x-leak" not in response.headers


def test_plugin_errors_do_not_leak_internals(lab):
    response = lab.core.get("/plugins/evil/evil/boom", headers={"x-brain-id": "brain-a"})
    assert response.status_code >= 500
    assert "etc/passwd" not in response.text
    assert "RuntimeError" not in response.text


def test_oversized_request_bodies_are_refused_at_both_layers(lab):
    big = b"x" * 5000
    assert lab.host.post("/plugin/evil/echo", content=big, headers={"X-Host-Secret": HOST_SECRET}).status_code == 413
    huge = b"x" * (1_048_576 + 1)
    response = lab.core.post("/plugins/evil/evil/echo", content=huge, headers={"x-brain-id": "brain-a"})
    assert response.status_code == 413


def test_path_traversal_through_the_proxy_stays_inside_the_plugin(lab):
    for path in ("/plugins/evil/../../system/brains", "/plugins/evil/%2e%2e/%2e%2e/healthz", "/plugins/evil//etc/passwd"):
        response = lab.core.get(path, headers={"x-brain-id": "brain-a"})
        assert response.status_code in (400, 404)
        assert "status" not in response.text
    for path in ("%2e%2e/healthz", "a%2f..%2f..%2fmanifest", "a%5cb", "%00"):
        response = lab.host.get(f"/plugin/{path}", headers={"X-Host-Secret": HOST_SECRET})
        assert response.status_code in (400, 404)
        assert "plugin" not in response.text.lower() or response.status_code == 404


def test_hosts_reject_callers_without_the_shared_secret(lab):
    for method, path in (("get", "/manifest"), ("get", "/plugin/evil/headers"), ("post", "/invoke")):
        kwargs = {"json": {"kind": "rerank", "name": "peek", "token": "t"}} if method == "post" else {}
        assert getattr(lab.host, method)(path, **kwargs).status_code == 401
        assert (
            getattr(lab.host, method)(path, headers={"X-Host-Secret": HOST_SECRET[:-1]}, **kwargs).status_code == 401
        )


def test_malformed_invoke_payloads_are_rejected_not_executed(lab):
    headers = {"X-Host-Secret": HOST_SECRET}
    cases = [
        {"kind": "exec", "name": "peek", "token": "t"},
        {"kind": "rerank", "name": "x" * 500, "token": "t"},
        {"kind": "rerank", "name": "peek", "token": ""},
        {"kind": "rerank", "name": "peek", "token": "t", "args": {"candidates": "nope"}},
        {"kind": "rerank", "name": "peek", "token": "t", "args": {"candidates": [], "k": "ten"}},
    ]
    for body in cases:
        assert lab.host.post("/invoke", json=body, headers=headers).status_code in (422, 502)


def test_a_rerank_hook_cannot_see_the_wrong_brain_even_if_it_tries(lab):
    from src.core.plugins.request_context import brain_scope
    from src.core.search.hooks import resolve_reranker

    rerank = resolve_reranker("plugin:peek")
    with brain_scope("brain-b"):
        result = rerank("q", [{"id": "a", "text": "t", "score": 0.1}], 1)
    assert result[0]["name_key"] == "brain-b"
