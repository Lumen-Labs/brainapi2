"""Contract and source isolation for passage-only evidence search."""

from contextlib import nullcontext
from unittest.mock import Mock, patch

import psycopg2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.core.search.health import mark_partial
from src.lib.postgresql import data as pgdata
from src.services.api.constants.requests import SearchRequestBody
from src.services.api.controllers import search
from src.services.api.errors import install_error_handlers
from src.services.api.routes import retrieve


@pytest.fixture
def endpoint(monkeypatch):
    client = Mock(spec=["search_evidence"])
    monkeypatch.setattr(search.config, "search_enabled", True)
    monkeypatch.setattr(search.config, "data_db", "postgresql")
    monkeypatch.setattr(search.data_adapter, "data", client)
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(retrieve.retrieve_router)
    app.dependency_overrides[retrieve.get_brain_id] = lambda: "authorized"
    with TestClient(app) as http:
        yield http, client.search_evidence


def test_ranked_excerpts_scoped_to_authorized_brain(endpoint):
    http, fetch = endpoint
    definition = "Hibernation means slowing down during winter."
    fetch.return_value = [("chapter", "Preface " * 1200 + definition)]
    with (
        patch.object(search, "resolve_retriever_bindings") as plugins,
        patch.object(search, "resolve_rerank_binding") as reranker,
        patch.object(search, "embeddings_adapter") as embeddings,
        patch.object(search, "_collect_graph_hits") as graph,
    ):
        response = http.post(
            "/retrieve/search",
            json={
                "query": "What does hibernation mean?",
                "mode": "evidence",
                "channels": ["passages"],
                "k": 1,
                "brain_id": "untrusted",
            },
        )
    assert response.status_code == 200
    fetch.assert_called_once_with(["hibernation"], "authorized")
    for dependency in (plugins, reranker, embeddings.embed_text, graph):
        dependency.assert_not_called()
    payload = response.json()
    assert payload["no_match"] is False
    (hit,) = payload["hits"]
    assert hit["channel"] == "passages"
    assert hit["id"] == "chapter"
    assert definition in hit["snippet"]
    assert hit["score"] > 0
    assert hit["extras"] is None


def test_empty_and_incomplete_search_are_distinct(endpoint):
    http, fetch = endpoint
    body = {"query": "hibernation", "mode": "evidence"}
    fetch.return_value = []
    assert http.post("/retrieve/search", json=body).json()["no_match"] is True

    def incomplete(*_args):
        mark_partial()
        return []

    fetch.side_effect = incomplete
    assert http.post("/retrieve/search", json=body).json()["no_match"] is None


def test_requires_enabled_search_and_compatible_engine(endpoint, monkeypatch):
    http, fetch = endpoint
    body = {"query": "sample", "mode": "evidence"}
    monkeypatch.setattr(search.config, "data_db", "mongo")
    result = http.post("/retrieve/search", json=body)
    assert result.status_code == 422
    assert result.json()["detail"][0]["loc"] == ["body", "mode"]
    monkeypatch.setattr(search.config, "search_enabled", False)
    assert http.post("/retrieve/search", json=body).status_code == 404
    fetch.assert_not_called()


@pytest.mark.parametrize(
    "unsupported",
    [
        {"channels": []},
        {"channels": ["passages", "entities"]},
        {"filters": {"source": "guide"}},
        {"query": " "},
        {"query": "a" * 4001},
        {"k": 21},
        {"as_of": "2023-01-01"},
        {"extras": {"type": "x"}},
        {"node_labels": ["NAME"]},
        {"community_labels": ["TOPIC"]},
        {"target": "user"},
        {"include_validity_unknown": True},
        {"include_rejected": True},
        {"fusion": "cc"},
        {"fusion_alpha": 0.3},
        {"expand": "neighbors"},
        {"rerank": "plugin:example"},
    ],
)
def test_evidence_rejects_unsupported_options(unsupported):
    with pytest.raises(ValidationError):
        SearchRequestBody.model_validate(
            {
                "mode": "evidence",
                "query": "test",
                **unsupported,
            }
        )


def test_postgresql_current_sources_and_long_text(monkeypatch):
    # Use a session-private table, never an application's data or schema.
    pg = pgdata.config.postgresql
    if pg.host not in ("localhost", "127.0.0.1", "::1") and not str(pg.host).startswith(
        "/"
    ):
        pytest.skip("local PostgreSQL required")
    try:
        conn = psycopg2.connect(
            host=pg.host,
            port=pg.port,
            user=pg.username,
            password=pg.password,
            dbname=pg.maintenance_database or "postgres",
            connect_timeout=2,
        )
    except psycopg2.OperationalError:
        pytest.skip("local PostgreSQL unavailable")
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TEMP TABLE data_text_chunks (
                    id text PRIMARY KEY, text text, metadata jsonb, inserted_at timestamptz
                )
            """)
            cur.execute(pgdata._SEARCH_DDL)
            cur.execute("""
                INSERT INTO data_text_chunks VALUES
                    ('old', 'sample', '{"source_key":"batch"}', '2020-01-01'),
                    ('current', 'sample', '{"source_key":"batch"}', '2021-01-01'),
                    ('sibling', 'sample', '{"source_key":"batch"}', '2021-01-01'),
                    ('expired', 'sample', '{"valid_to":"2021"}', '2020-01-01'),
                    ('superseded', 'sample', '{"superseded_at":"2021"}', '2020-01-01'),
                    ('long', repeat('preface ', 33000) || 'endmarker', NULL, '2020-01-01')
            """)
        db = pgdata.PostgreSQLDataClient()
        connection = Mock(return_value=nullcontext(conn))
        monkeypatch.setattr(db, "_brain_connection", connection)
        rows = dict(db.search_evidence(["sample", "endmarker"], "authorized"))
        connection.assert_called_once_with("authorized")
        assert set(rows) == {"current", "sibling", "long"}
        assert rows["long"].endswith("endmarker")
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO data_text_chunks
                SELECT 'row' || i, 'packed', NULL, now()
                FROM generate_series(1, 150) i
            """)
        assert len(db.search_evidence(["packed"], "authorized")) == 96
        assert db.search_evidence([], "authorized") == []
    finally:
        conn.close()
