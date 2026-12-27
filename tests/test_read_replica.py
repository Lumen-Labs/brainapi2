"""Tests for read-replica mode, revision watermarks, and snapshot manifests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.read_replica.mode import (
    engine_role,
    is_mcp_write_tool,
    is_mutating_http_request,
    is_read_http_request,
    is_read_only_replica,
    parse_postgres_read_url,
    postgres_access,
    using_read_connection,
)
from src.core.read_replica.revision import (
    bump_published_revision,
    format_etag,
    get_published_revision,
    reset_revision_state_for_tests,
)
from src.core.read_replica.snapshot import load_snapshot_manifest
from src.lib.postgresql.write_track import WriteTrackingConnection, sql_is_write
from src.services.api.errors import install_error_handlers
from src.services.api.middlewares.read_replica import ReadReplicaMiddleware
from src.services.api.middlewares.revision_headers import RevisionHeaderMiddleware
from src.services.api.routes.public import public_router


@pytest.fixture(autouse=True)
def _reset_replica_env(monkeypatch):
    monkeypatch.delenv("READ_ONLY_REPLICA", raising=False)
    monkeypatch.delenv("POSTGRES_READ_URL", raising=False)
    reset_revision_state_for_tests()
    yield
    reset_revision_state_for_tests()


def test_defaults_keep_single_node_behavior():
    assert is_read_only_replica() is False
    assert engine_role() == "read_write"
    assert using_read_connection() is False


def test_read_only_replica_flag(monkeypatch):
    monkeypatch.setenv("READ_ONLY_REPLICA", "true")
    assert is_read_only_replica() is True
    assert engine_role() == "read_only"


def test_parse_postgres_read_url():
    parsed = parse_postgres_read_url(
        "postgresql://reader:secret@replica.example:6543/ignored"
    )
    assert parsed["host"] == "replica.example"
    assert parsed["port"] == 6543
    assert parsed["username"] == "reader"
    assert parsed["password"] == "secret"


def test_read_post_allowlist():
    assert is_read_http_request("GET", "/retrieve/context") is True
    assert is_read_http_request("POST", "/memory/find") is True
    assert is_read_http_request("POST", "/retrieve/search") is True
    assert is_mutating_http_request("POST", "/memory/save") is True
    assert is_mutating_http_request("POST", "/ingest/file") is True
    assert is_mcp_write_tool("brainapi_remember") is True
    assert is_mcp_write_tool("brainapi_recall") is False


def test_postgres_access_context(monkeypatch):
    monkeypatch.setenv(
        "POSTGRES_READ_URL", "postgresql://reader:secret@replica.example:5432"
    )
    with postgres_access("read"):
        assert using_read_connection() is True
    with postgres_access("write"):
        assert using_read_connection() is False


def test_fallback_revision_bumps_monotonically(monkeypatch):
    monkeypatch.setattr(
        "src.core.read_replica.revision._postgres_enabled", lambda: False
    )
    assert get_published_revision("demo") == 0
    assert bump_published_revision("demo") == 1
    assert bump_published_revision("demo") == 2
    assert format_etag(2) == '"2"'


def test_sql_write_detection():
    assert sql_is_write("INSERT INTO data_text_chunks VALUES (1)") is True
    assert sql_is_write("SELECT published_revision FROM brain_read_state") is False


def test_write_tracking_bumps_inside_commit(monkeypatch):
    bumped = []

    class FakeCursor:
        def execute(self, statement, parameters=None):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConn:
        def cursor(self, *args, **kwargs):
            return FakeCursor()

        def commit(self):
            bumped.append("commit")

        def rollback(self):
            return None

    monkeypatch.setattr(
        "src.core.read_replica.revision.bump_revision_on_connection",
        lambda conn: bumped.append("bump") or 1,
    )
    wrapped = WriteTrackingConnection(FakeConn(), "demo")
    with wrapped.cursor() as cur:
        cur.execute("INSERT INTO data_text_chunks (id) VALUES (%s)", ("a",))
    wrapped.commit()
    assert bumped == ["bump", "commit"]


def _replica_app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)
    app.add_middleware(RevisionHeaderMiddleware)
    app.add_middleware(ReadReplicaMiddleware)
    app.include_router(public_router)

    @app.post("/memory/save")
    def save():
        return {"ok": True}

    @app.post("/memory/find")
    def find():
        return {"ok": True}

    @app.get("/retrieve/recall")
    def recall():
        return {"ok": True}

    return app


def test_health_reports_role():
    with patch("src.services.api.routes.public.probe_data_store"):
        response = TestClient(_replica_app()).get("/health")
        ready = TestClient(_replica_app()).get("/ready")
    assert response.status_code == 200
    assert response.json()["role"] == "read_write"
    assert ready.status_code == 200
    assert ready.json()["role"] == "read_write"


def test_read_only_replica_rejects_writes(monkeypatch):
    monkeypatch.setenv("READ_ONLY_REPLICA", "true")
    client = TestClient(_replica_app())
    denied = client.post("/memory/save")
    allowed = client.post("/memory/find")
    assert denied.status_code == 405
    assert denied.json()["error"]["code"] == "read_only_replica"
    assert allowed.status_code == 200
    with patch("src.services.api.routes.public.probe_data_store"):
        health = client.get("/health")
    assert health.json()["role"] == "read_only"


def test_revision_headers_on_reads(monkeypatch):
    monkeypatch.setattr(
        "src.core.read_replica.revision._postgres_enabled", lambda: False
    )
    bump_published_revision("demo")
    app = _replica_app()

    @app.middleware("http")
    async def attach_brain(request, call_next):
        request.state.brain_id = "demo"
        return await call_next(request)

    client = TestClient(app)
    response = client.get("/retrieve/recall")
    assert response.status_code == 200
    assert response.headers["X-Brain-Revision"] == "1"
    assert response.headers["ETag"] == '"1"'
    cached = client.get("/retrieve/recall", headers={"If-None-Match": '"1"'})
    assert cached.status_code == 304


def test_slow_revision_cannot_delay_search_or_send_a_stale_etag(monkeypatch):
    from src.services.api.middlewares import revision_headers as middleware

    started = Event()
    release = Event()

    def slow_lookup(brain_id):
        started.set()
        release.wait(timeout=2)
        return 42

    monkeypatch.setattr(middleware, "get_published_revision", slow_lookup)
    monkeypatch.setattr(middleware, "_REVISION_TIMEOUT_SECONDS", 0.1)
    app = _replica_app()

    @app.middleware("http")
    async def attach_brain(request, call_next):
        request.state.brain_id = "demo"
        return await call_next(request)

    with TestClient(app) as client:
        try:
            response = client.post("/memory/find")
            assert started.is_set()
            assert response.status_code == 200
            assert "X-Brain-Revision" not in response.headers
            assert "ETag" not in response.headers
        finally:
            release.set()


def test_snapshot_manifest_requires_brain_id(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"database": "brain_demo"}), encoding="utf-8")
    with pytest.raises(ValueError, match="brain_id"):
        load_snapshot_manifest(tmp_path)


def test_mcp_write_tool_rejected_on_replica(monkeypatch):
    monkeypatch.setenv("READ_ONLY_REPLICA", "true")
    import asyncio

    from src.services.mcp.executor import execute_mcp_tool

    result = asyncio.run(
        execute_mcp_tool("brainapi_remember", {"fact": "x"}, brain_pat="token")
    )
    assert "read_only_replica" in result


def _postgres_available() -> bool:
    try:
        import psycopg2

        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", "5432"),
            user=os.getenv("POSTGRES_USERNAME", "postgres"),
            password=os.getenv("POSTGRES_PASSWORD", "test-password"),
            dbname="postgres",
            connect_timeout=2,
        )
        conn.close()
        return True
    except ImportError:
        return False
    except psycopg2.Error:
        return False


@pytest.mark.skipif(not _postgres_available(), reason="PostgreSQL is not available")
def test_postgres_revision_bump_is_atomic():
    import psycopg2

    from src.core.read_replica.revision import bump_revision_on_connection

    dbname = "brain_replicatest"
    admin = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        user=os.getenv("POSTGRES_USERNAME", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "test-password"),
        dbname="postgres",
    )
    admin.autocommit = True
    with admin.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,))
        if cur.fetchone():
            cur.execute(f'DROP DATABASE "{dbname}"')
        cur.execute(f'CREATE DATABASE "{dbname}"')
    admin.close()
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        user=os.getenv("POSTGRES_USERNAME", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "test-password"),
        dbname=dbname,
    )
    try:
        first = bump_revision_on_connection(conn)
        conn.commit()
        second = bump_revision_on_connection(conn)
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute("SELECT published_revision FROM brain_read_state WHERE id = 1")
            stored = int(cur.fetchone()[0])
        assert first == 1
        assert second == 2
        assert stored == 1
    finally:
        conn.close()
        admin = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", "5432"),
            user=os.getenv("POSTGRES_USERNAME", "postgres"),
            password=os.getenv("POSTGRES_PASSWORD", "test-password"),
            dbname="postgres",
        )
        admin.autocommit = True
        with admin.cursor() as cur:
            cur.execute(f'DROP DATABASE IF EXISTS "{dbname}"')
        admin.close()


def test_connect_kwargs_use_read_url(monkeypatch):
    monkeypatch.setenv(
        "POSTGRES_READ_URL", "postgresql://reader:secret@replica.example:6543"
    )
    from src.lib.postgresql._provisioning import connect_kwargs

    write = connect_kwargs("brain_demo", read=False)
    read = connect_kwargs("brain_demo", read=True)
    assert write["host"] == os.getenv("POSTGRES_HOST", "localhost")
    assert read["host"] == "replica.example"
    assert read["port"] == 6543
    assert read["user"] == "reader"
