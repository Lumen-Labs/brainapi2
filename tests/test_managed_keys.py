"""Direct REST and Streamable HTTP protocol tests with isolated host services."""

import hashlib
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.middleware import Middleware

from src.services import managed_keys
from src.services.api.middlewares.auth import BrainPATMiddleware
from src.services.api.middlewares.brains import BrainMiddleware
from src.services.mcp import scoped

KEY = "bapi_" + "Z" * 43
SECRET = "test-host-secret-" * 3
DIGEST = hashlib.sha256(KEY.encode()).hexdigest()
DIRECT = hashlib.sha256(b"local-only").hexdigest()
HEADERS = {"Authorization": "Bearer " + KEY, "X-Brain-ID": "work"}
MCP = {
    "Authorization": "Bearer " + KEY,
    "Accept": "application/json, text/event-stream",
}


def api():
    app = FastAPI()
    app.add_middleware(BrainPATMiddleware)
    app.add_middleware(BrainMiddleware)

    @app.post("/retrieve/context")
    @app.post("/retrieve/search")
    @app.post("/ingest/")
    async def echo(request: Request, body: dict):
        return {
            "brain": request.state.brain_id,
            "body": body,
            "headers": dict(request.headers),
        }

    @app.get("/tasks/{task}")
    async def read(request: Request, task: str):
        return {"brain": request.state.brain_id, "id": task}

    return app


@pytest.fixture
def host(monkeypatch):
    state = SimpleNamespace(
        allowed=["retrieve"], status=200, calls=[], local=[], rest=[]
    )
    monkeypatch.setenv(
        "BRAINAPI_KEY_AUTH_URL",
        "http://billing-proxy:8080/internal/managed-keys/authorize",
    )
    monkeypatch.setenv("BRAINAPI_KEY_AUTH_SECRET", SECRET)
    monkeypatch.setenv("BRAIN_CREATION_ALLOWED", "true")
    monkeypatch.setenv("DEFAULT_BRAIN_FALLBACK", "true")

    def local(name):
        state.local.append(name)
        return DIRECT

    monkeypatch.setattr(managed_keys, "brain_hash", local)

    async def check(self, url, *, json, headers):
        assert headers == {"X-BrainAPI-Key-Auth": SECRET}
        assert url == "http://billing-proxy:8080/internal/managed-keys/authorize"
        assert json["digest"] == DIGEST
        assert KEY not in str(json)
        op = json["operation"]
        state.calls.append(op)
        if state.status != 200:
            return httpx.Response(state.status)
        if op not in ("list", "inspect"):
            assert json["brain_hash"] == DIRECT
            if json["brain"] != "work":
                return httpx.Response(401)
            if op not in state.allowed:
                return httpx.Response(403)
        return httpx.Response(200, json={"scopes": state.allowed, "brains": ["work"]})

    monkeypatch.setattr(httpx.AsyncClient, "post", check)
    return state


def test_rest_enforces_scope_target_and_rechecks_every_use(host):
    with TestClient(api()) as client:
        for auth in (HEADERS, {"BrainPAT": KEY, "X-Brain-ID": "work"}):
            result = client.post(
                "/retrieve/context", headers=auth, json={"text": "test"}
            )
            assert result.status_code == 200 and result.json()["brain"] == "work"
            assert result.json()["body"] == {"text": "test"}
            assert KEY not in result.text
        assert client.get("/tasks/abc", headers=HEADERS).status_code == 403
        assert (
            client.post(
                "/retrieve/search",
                headers={**HEADERS, "X-Brain-ID": "other"},
                json={"query": "q"},
            ).status_code
            == 401
        )
        host.allowed = ["tasks:read", "ingest"]
        assert client.get("/tasks/id-1", headers=HEADERS).status_code == 200
        assert (
            client.post(
                "/ingest/",
                headers=HEADERS,
                json={"data": {"data_type": "text", "text_data": "hi"}},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/retrieve/context", headers=HEADERS, json={"text": "x"}
            ).status_code
            == 403
        )
        for status in (401, 429, 503, 302):
            host.status = status
            result = client.get("/tasks/id-1", headers=HEADERS)
            assert result.status_code == (503 if status == 302 else status)
            assert KEY not in result.text


def test_only_identical_native_mirrored_console_headers_are_accepted(host, monkeypatch):
    monkeypatch.setenv("BRAINPAT_TOKEN", "native-console")
    app = api()

    @app.get("/system/brains-list")
    async def system():
        return []

    with TestClient(app) as client:
        path = "/system/brains-list"
        good = [("BrainPAT", "native-console"), ("Authorization", "Bearer native-console")]
        assert client.get(path, headers=good).status_code == 200
        for headers in [
            good + [good[0]],
            good + [good[1]],
            good + [("X-API-Key", "third")],
            [good[0], ("Authorization", "Bearer different")],
            [good[0], ("Authorization", "Basic native-console")],
            [("BrainPAT", KEY), ("Authorization", "Bearer " + KEY)],
        ]:
            assert client.get(path, headers=headers).status_code == 400
    assert not host.calls


def test_denies_ambient_authority_and_ambiguous_requests(host, monkeypatch):
    with TestClient(api()) as client:
        for path in (
            "/system/brains-list",
            "/tasks/abc/cancel",
            "/meta/login-info",
            "/model/facts",
            "/plugin-broker/",
        ):
            assert client.get(path, headers=HEADERS).status_code == 403
        for extra in (
            {"BrainPAT": KEY},
            {"Task-Identifier": "x"},
            {"X-Usage-Context": "x"},
            {"X-Brain-ID": "system"},
        ):
            result = client.post(
                "/retrieve/context", headers={**HEADERS, **extra}, json={"text": "x"}
            )
            assert result.status_code == 400
        assert client.get("/tasks/t", headers=MCP).status_code == 400
        assert client.get("/tasks/t?brain_id=other", headers=HEADERS).status_code == 400
        assert (
            client.get(
                "/tasks/t", headers=[*HEADERS.items(), ("X-Brain-ID", "other")]
            ).status_code
            == 400
        )
        for data in (
            {"brain_id": "other", "text": "x"},
            {"text": "x", "max_facts": 201},
            {"text": True},
        ):
            assert (
                client.post("/retrieve/context", headers=HEADERS, json=data).status_code
                == 422
            )
        assert (
            client.post(
                "/ingest/",
                headers=HEADERS,
                json={"data": {"data_type": "url", "url": "https://example.test"}},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/retrieve/context", headers=HEADERS, json={"text": "a" * 262145}
            ).status_code
            == 413
        )
        assert not host.calls and not host.local
        monkeypatch.delenv("BRAINAPI_KEY_AUTH_SECRET")
        assert client.get("/tasks/t", headers=HEADERS).status_code == 503


def test_mcp_transport_discovery_scope_isolation_and_revocation(host, monkeypatch):
    @asynccontextmanager
    async def lifespan(app):
        async with scoped.scoped_app.router.lifespan_context(app):
            yield

    app = Starlette(middleware=[Middleware(scoped.ScopedTransport)], lifespan=lifespan)

    async def rest(self, method, url, *, headers, json):
        assert headers == HEADERS
        host.rest.append((method, url, json))
        return httpx.Response(200, json={"ok": True})

    graph = SimpleNamespace(
        _semantic_data=Mock(return_value=[]), _traversal_data=Mock(return_value=[])
    )
    monkeypatch.setitem(sys.modules, "src.services.mcp.main", graph)
    monkeypatch.setattr(httpx.AsyncClient, "request", rest)
    with TestClient(app) as client:

        def rpc(method, params=None, headers=MCP):
            return client.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": method,
                    "params": params or {},
                },
            )

        def call(name, **args):
            response = rpc("tools/call", {"name": name, "arguments": args})
            assert KEY not in response.text and SECRET not in response.text
            return response.json()["result"]

        def discover():
            return {t["name"] for t in rpc("tools/list").json()["result"]["tools"]}

        assert (
            rpc(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "tester", "version": "1"},
                },
            ).status_code
            == 200
        )
        assert discover() == {
            "list_brains",
            "search_semantically",
            "traverse_graph",
            "retrieve_context",
        }
        assert "work" in str(call("list_brains"))
        for tool in (
            "search_memory",
            "unregistered_plugin",
            "ingest_text",
            "get_task_status",
        ):
            assert call(tool, brain_id="work")["isError"]
        assert call("search_semantically", brain_id="other", query="deny")["isError"]
        assert call("traverse_graph", brain_id="other", start_name="deny")["isError"]
        graph._semantic_data.assert_not_called()
        graph._traversal_data.assert_not_called()
        assert not call("search_semantically", brain_id="work", query="allow")[
            "isError"
        ]
        assert not call("traverse_graph", brain_id="work", start_name="allow")[
            "isError"
        ]
        graph._semantic_data.assert_called_once_with("allow", "work")
        assert graph._traversal_data.call_args.args[:3] == ("work", "", "allow")
        assert not host.rest
        assert not call("retrieve_context", brain_id="work", text="test")["isError"]
        host.allowed = ["ingest", "tasks:read"]
        assert call("traverse_graph", brain_id="work", start_name="deny")["isError"]
        assert call("search_semantically", brain_id="work", query="deny")["isError"]
        assert graph._semantic_data.call_count == graph._traversal_data.call_count == 1
        assert discover() == {
            "list_brains",
            "ingest_text",
            "ingest_json",
            "get_task_status",
        }
        assert call("get_task_status", brain_id="work", task_id="../system")["isError"]
        assert not call("get_task_status", brain_id="work", task_id="t")["isError"]
        assert not call("ingest_text", brain_id="work", text="test")["isError"]
        assert not call("ingest_json", brain_id="work", data={"a": 1})["isError"]
        assert [r[1].split(":8080")[1] for r in host.rest] == [
            "/retrieve/context",
            "/tasks/t",
            "/ingest/",
            "/ingest/",
        ]
        assert rpc("tools/list", headers={**MCP, "BrainPAT": KEY}).status_code == 400
        host.status = 401
        assert rpc("tools/list").status_code == 401
        host.status = 503
        assert rpc("tools/list").status_code == 503
