from __future__ import annotations

import asyncio
import os
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import psycopg2
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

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

from src.lib.postgresql import data as pgdata
from src.lib.postgresql import _provisioning as provisioning
from src.lib.postgresql._provisioning import PoolTimeout, list_brain_database_names
from src.lib.postgresql.data import PostgreSQLDataClient
from src.services.mcp.errors import (
    DATABASE_BUSY_DETAIL,
    DATABASE_UNAVAILABLE_DETAIL,
    DatabaseOutageMiddleware,
)
from src.services.mcp.utils import guard_brainpat
from src.utils.tokens import pat_matches
from test_mcp_oauth_redis_storage import FakeRedis, _import_mcp_app, make_provider

OUTAGE = "synthetic-db-outage"
SYSTEM_PAT = "test-token"


def _cursor_connection(execute_side_effect=None, fetchall=None):
    cur = MagicMock()
    if execute_side_effect is not None:
        cur.execute.side_effect = execute_side_effect
    else:
        cur.fetchall.return_value = [] if fetchall is None else fetchall
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cur
    conn.cursor.return_value.__exit__.return_value = False
    return conn, cur


def _brains_list_client(*, data_brains_error=None):
    conn, _cur = _cursor_connection(execute_side_effect=data_brains_error)

    @contextmanager
    def system_connection():
        yield conn

    client = PostgreSQLDataClient.__new__(PostgreSQLDataClient)
    client._system_connection = system_connection
    return client


def _pat_verifier(list_client):
    def verify(pat):
        if pat_matches(pat, SYSTEM_PAT):
            return True
        list_client.get_brains_list()
        return False

    return verify


def _pat_auth_client(provider):
    mcp_app = _import_mcp_app()
    mcp_app.oauth_provider = provider
    identity = patch(
        "src.core.auth.scopes.resolve_token_identity",
        return_value=(None, []),
    )
    identity.start()

    async def ok(_request):
        return JSONResponse({"ok": True})

    app = Starlette(
        routes=[Route("/mcp", ok, methods=["GET", "POST"])],
        middleware=[
            Middleware(DatabaseOutageMiddleware),
            Middleware(mcp_app.AuthContextMiddleware),
        ],
    )
    client = TestClient(app, raise_server_exceptions=False)
    client._identity_patch = identity
    return client


def _bearer(token="brain-pat"):
    return {"Authorization": f"Bearer {token}"}


def _assert_unavailable(response):
    assert response.status_code == 503
    assert response.json() == {"detail": DATABASE_UNAVAILABLE_DETAIL}
    assert response.headers.get("retry-after") == "1"
    assert OUTAGE not in response.text
    assert "OperationalError" not in response.text
    assert "Traceback" not in response.text


def test_get_brains_list_propagates_operational_error_from_data_brains_select():
    client = _brains_list_client(
        data_brains_error=psycopg2.OperationalError(OUTAGE),
    )
    with pytest.raises(psycopg2.OperationalError, match=OUTAGE):
        client.get_brains_list()


def test_get_brains_list_propagates_operational_error_from_list_brain_database_names():
    client = _brains_list_client()
    with patch.object(
        pgdata,
        "list_brain_database_names",
        side_effect=psycopg2.OperationalError(OUTAGE),
    ):
        with pytest.raises(psycopg2.OperationalError, match=OUTAGE):
            client.get_brains_list()


def test_list_brain_database_names_propagates_operational_error_from_execute():
    conn, cur = _cursor_connection(execute_side_effect=psycopg2.OperationalError(OUTAGE))

    @contextmanager
    def fake_borrow(_pool):
        yield conn

    with (
        patch.object(provisioning, "borrow", fake_borrow),
        patch.object(provisioning, "_registry") as registry,
    ):
        registry.get.return_value = MagicMock()
        with pytest.raises(psycopg2.OperationalError, match=OUTAGE):
            list_brain_database_names()
    cur.execute.assert_called_once()
    sql_text = cur.execute.call_args.args[0]
    assert "pg_database" in sql_text
    assert "datname" in sql_text


def test_mcp_pat_auth_data_brains_operational_error_returns_503():
    list_client = _brains_list_client(
        data_brains_error=psycopg2.OperationalError(OUTAGE),
    )
    provider = make_provider(FakeRedis(), pat_verifier=_pat_verifier(list_client))
    response = _pat_auth_client(provider).get("/mcp", headers=_bearer())
    _assert_unavailable(response)


def test_mcp_pat_auth_pg_database_operational_error_returns_503():
    list_client = _brains_list_client()
    provider = make_provider(FakeRedis(), pat_verifier=_pat_verifier(list_client))
    with patch.object(
        pgdata,
        "list_brain_database_names",
        side_effect=psycopg2.OperationalError(OUTAGE),
    ):
        response = _pat_auth_client(provider).get("/mcp", headers=_bearer())
    _assert_unavailable(response)


def test_mcp_pat_auth_pool_timeout_returns_503_busy():
    def busy(_pat):
        raise PoolTimeout("connection pool timeout")

    provider = make_provider(FakeRedis(), pat_verifier=busy)
    response = _pat_auth_client(provider).get("/mcp", headers=_bearer())
    assert response.status_code == 503
    assert response.json() == {"detail": DATABASE_BUSY_DETAIL}
    assert response.headers.get("retry-after") == "1"
    assert "PoolTimeout" not in response.text
    assert "Traceback" not in response.text


def test_mcp_pat_auth_outage_is_not_treated_as_valid_token():
    list_client = _brains_list_client(
        data_brains_error=psycopg2.OperationalError(OUTAGE),
    )
    provider = make_provider(FakeRedis(), pat_verifier=_pat_verifier(list_client))
    response = _pat_auth_client(provider).get("/mcp", headers=_bearer())
    assert response.status_code == 503
    assert response.json() != {"ok": True}


def test_load_access_token_does_not_accept_pat_when_brains_list_fails():
    list_client = _brains_list_client(
        data_brains_error=psycopg2.OperationalError(OUTAGE),
    )
    provider = make_provider(FakeRedis(), pat_verifier=_pat_verifier(list_client))
    with pytest.raises(psycopg2.OperationalError, match=OUTAGE):
        asyncio.run(provider.load_access_token("brain-pat"))


def test_mcp_pat_auth_invalid_token_is_not_503():
    list_client = _brains_list_client()
    provider = make_provider(FakeRedis(), pat_verifier=_pat_verifier(list_client))
    with patch.object(pgdata, "list_brain_database_names", return_value=[]):
        response = _pat_auth_client(provider).get(
            "/mcp", headers=_bearer("unknown-pat")
        )
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_mcp_system_pat_skips_brains_list_during_outage():
    list_client = _brains_list_client(
        data_brains_error=psycopg2.OperationalError(OUTAGE),
    )
    provider = make_provider(FakeRedis(), pat_verifier=_pat_verifier(list_client))
    response = _pat_auth_client(provider).get("/mcp", headers=_bearer(SYSTEM_PAT))
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_guard_brainpat_does_not_swallow_operational_error():
    from src.services.mcp import utils as mcp_utils

    with patch.object(
        mcp_utils.data_adapter,
        "get_brain_by_pat",
        side_effect=psycopg2.OperationalError(OUTAGE),
    ):
        with pytest.raises(psycopg2.OperationalError, match=OUTAGE):
            guard_brainpat("brain-pat")


def test_database_outage_middleware_does_not_map_unrelated_errors():
    async def boom(_request):
        raise ValueError("not a database failure")

    app = Starlette(
        routes=[Route("/mcp", boom, methods=["GET"])],
        middleware=[Middleware(DatabaseOutageMiddleware)],
    )
    response = TestClient(app, raise_server_exceptions=False).get("/mcp")
    assert response.status_code == 500
    assert "Database unavailable" not in response.text


def test_mcp_app_installs_database_outage_middleware():
    mcp_app = _import_mcp_app()
    classes = [item.cls for item in mcp_app.app.user_middleware]
    assert DatabaseOutageMiddleware in classes
    assert classes.index(DatabaseOutageMiddleware) < classes.index(
        mcp_app.AuthContextMiddleware
    )
