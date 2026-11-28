import os
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

ENV_DEFAULTS = {
    "BRAINPAT_TOKEN": "test-token",
    "MODELS_MODE": "local",
    "EMBEDDINGS_LOCAL_MODEL": "local-model",
    "EMBEDDINGS_SMALL_MODEL": "small-model",
    "EMBEDDING_NODES_DIMENSION": "3",
    "EMBEDDING_TRIPLETS_DIMENSION": "3",
    "EMBEDDING_OBSERVATIONS_DIMENSION": "3",
    "EMBEDDING_DATA_DIMENSION": "3",
    "EMBEDDING_RELATIONSHIPS_DIMENSION": "3",
    "REDIS_HOST": "localhost",
    "REDIS_PORT": "6379",
    "NEO4J_HOST": "localhost",
    "NEO4J_PORT": "7687",
    "NEO4J_USERNAME": "neo4j",
    "NEO4J_PASSWORD": "password",
    "MILVUS_HOST": "localhost",
    "MILVUS_PORT": "19530",
    "MONGO_CONNECTION_STRING": "mongodb://localhost:27017",
    "CELERY_WORKER_CONCURRENCY": "1",
    "OLLAMA_HOST": "localhost",
    "OLLAMA_PORT": "11434",
    "OLLAMA_LLM_SMALL_MODEL": "small",
    "OLLAMA_LLM_LARGE_MODEL": "large",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

from src.services.mcp.errors import McpToolError
from src.services.mcp.prompt import MCP_TOOL_SPECS
from src.services.mcp.public_brains import (
    HUB_SEARCH_LIMIT_DEFAULT,
    HUB_SEARCH_LIMIT_MAX,
    hub_search_params,
    normalize_limit,
    search_public_brains_sync,
)

HUB_PAYLOAD = {
    "items": [
        {
            "slug": "acme-kb",
            "title": "Acme knowledge",
            "description": "Public listing",
            "tags": ["docs"],
            "ownerTeamName": "Acme",
            "href": "/hub/acme-kb",
        }
    ],
    "nextCursor": "cursor-2",
    "extra": "passthrough",
}


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), timeout=5.0)


def test_config_reads_dashboard_url_without_default():
    from src.config import Config

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("DASHBOARD_URL", None)
        cfg = Config()
        assert cfg.dashboard_url in (None, "")
    with patch.dict(os.environ, {"DASHBOARD_URL": "https://hub.example"}, clear=False):
        cfg = Config()
        assert cfg.dashboard_url == "https://hub.example"


def test_default_limit_and_clamp():
    assert normalize_limit(None) == HUB_SEARCH_LIMIT_DEFAULT
    assert normalize_limit("") == HUB_SEARCH_LIMIT_DEFAULT
    assert normalize_limit(20) == 20
    assert normalize_limit(50) == HUB_SEARCH_LIMIT_MAX
    assert normalize_limit(51) == HUB_SEARCH_LIMIT_MAX
    assert normalize_limit(0) == 1
    assert normalize_limit(-4) == 1
    with pytest.raises(McpToolError, match="limit must be an integer"):
        normalize_limit("many")


def test_hub_search_params_omit_empty_optional_fields():
    assert hub_search_params() == {"limit": "20"}
    assert hub_search_params(q=" acme ", tag="docs", cursor="c1", limit=9) == {
        "q": "acme",
        "tag": "docs",
        "cursor": "c1",
        "limit": "9",
    }


def test_search_returns_json_unchanged(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["method"] = request.method
        return httpx.Response(200, json=HUB_PAYLOAD)

    monkeypatch.setenv("DASHBOARD_URL", "https://hub.example")
    result = search_public_brains_sync(
        q="acme",
        tag="docs",
        cursor="c1",
        limit=10,
        client=_client(handler),
    )
    assert result == HUB_PAYLOAD
    assert captured["method"] == "GET"
    assert captured["url"].startswith("https://hub.example/api/hub/search?")
    assert "q=acme" in captured["url"]
    assert "tag=docs" in captured["url"]
    assert "cursor=c1" in captured["url"]
    assert "limit=10" in captured["url"]
    header_names = {name.lower() for name in captured["headers"]}
    assert "authorization" not in header_names
    assert "cookie" not in header_names
    assert "brainpat" not in header_names


def test_search_does_not_forward_credentials(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        return httpx.Response(200, json={"items": [], "nextCursor": None})

    monkeypatch.setenv("DASHBOARD_URL", "https://hub.example")
    monkeypatch.setenv("BRAINPAT_TOKEN", "secret-pat")
    from src.services.mcp.main import auth_token_var

    token = auth_token_var.set("secret-pat")
    try:
        search_public_brains_sync(q="acme", client=_client(handler))
    finally:
        auth_token_var.reset(token)
    header_names = {name.lower() for name in captured["headers"]}
    assert "authorization" not in header_names
    assert "cookie" not in header_names
    assert "brainpat" not in header_names
    assert "secret-pat" not in str(captured["headers"])


def test_missing_dashboard_url(monkeypatch):
    monkeypatch.delenv("DASHBOARD_URL", raising=False)

    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Hub search must not run without DASHBOARD_URL")

    with pytest.raises(McpToolError, match="DASHBOARD_URL is not configured"):
        search_public_brains_sync(client=_client(handler))


def test_invalid_dashboard_url(monkeypatch):
    monkeypatch.setenv("DASHBOARD_URL", "not-a-url")
    with pytest.raises(McpToolError, match="DASHBOARD_URL is invalid"):
        search_public_brains_sync()


def test_dashboard_url_rejects_embedded_credentials(monkeypatch):
    monkeypatch.setenv("DASHBOARD_URL", "https://user:pass@hub.example")
    with pytest.raises(McpToolError, match="must not include credentials"):
        search_public_brains_sync()


def test_non_2xx_is_mcp_error(monkeypatch):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    monkeypatch.setenv("DASHBOARD_URL", "https://hub.example")
    with pytest.raises(McpToolError, match="public brain search failed \\(503\\)"):
        search_public_brains_sync(client=_client(handler))


def test_timeout_is_mcp_error(monkeypatch):
    class TimeoutClient:
        def get(self, *_args, **_kwargs):
            raise httpx.TimeoutException("slow")

    monkeypatch.setenv("DASHBOARD_URL", "https://hub.example")
    with pytest.raises(McpToolError, match="public brain search timed out"):
        search_public_brains_sync(client=TimeoutClient())


def test_invalid_json_is_mcp_error(monkeypatch):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    monkeypatch.setenv("DASHBOARD_URL", "https://hub.example")
    with pytest.raises(McpToolError, match="invalid JSON"):
        search_public_brains_sync(client=_client(handler))


def test_production_client_disables_env_trust(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def get(self, url, params=None, headers=None):
            captured["url"] = url
            captured["params"] = params
            captured["headers"] = headers
            return httpx.Response(200, json={"items": [], "nextCursor": None})

    monkeypatch.setenv("DASHBOARD_URL", "https://hub.example")
    monkeypatch.setattr(httpx, "Client", FakeClient)
    search_public_brains_sync(q="acme")
    assert captured["timeout"] == 5.0
    assert captured["follow_redirects"] is False
    assert captured["trust_env"] is False
    assert captured["headers"] == {"Accept": "application/json"}
    assert captured["url"] == "https://hub.example/api/hub/search"
    assert captured["params"]["q"] == "acme"
    assert captured["params"]["limit"] == "20"


def test_tool_is_documented_and_wired():
    names = [spec["name"] for spec in MCP_TOOL_SPECS]
    assert "search_public_brains" in names
    billed = {
        "brainapi_recall",
        "brainapi_check",
        "search_semantically",
        "traverse_graph",
        "search_memory",
    }
    assert "search_public_brains" not in billed
    spec = next(item for item in MCP_TOOL_SPECS if item["name"] == "search_public_brains")
    assert spec["parameters"]["limit"] == "int 1-50, default 20"
    root = Path(__file__).resolve().parents[1]
    executor = (root / "src/services/mcp/executor.py").read_text(encoding="utf-8")
    main = (root / "src/services/mcp/main.py").read_text(encoding="utf-8")
    assert 'tool_name == "search_public_brains"' in executor
    assert "async def search_public_brains" in main


def test_executor_dispatches_without_billing_side_effects(monkeypatch):
    import asyncio

    from src.services.mcp.executor import execute_mcp_tool

    async def fake_search(**kwargs):
        assert kwargs == {"q": "acme", "tag": "", "cursor": "", "limit": 20}
        return {"items": [], "nextCursor": None}

    monkeypatch.setattr(
        "src.services.mcp.main.search_public_brains", fake_search
    )
    result = asyncio.run(
        execute_mcp_tool("search_public_brains", {"q": "acme"}, brain_pat=None)
    )
    assert result == '{"items": [], "nextCursor": null}'
