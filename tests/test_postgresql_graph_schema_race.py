import os
import sys
import threading
from contextlib import contextmanager
from unittest.mock import patch

import psycopg2.errors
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
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USERNAME": "postgres",
    "POSTGRES_PASSWORD": "postgres",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.lib.postgresql._provisioning import is_schema_creation_race
from src.lib.postgresql.graph_store import PostgreSQLGraphStore


def test_is_schema_creation_race_recognizes_undefined_table():
    assert is_schema_creation_race(
        psycopg2.errors.UndefinedTable("relation kg_nodes does not exist")
    )
    coded = Exception("undefined table")
    coded.pgcode = "42P01"
    assert is_schema_creation_race(coded)
    assert not is_schema_creation_race(RuntimeError("boom"))


def test_ensure_brain_schema_retries_undefined_table(monkeypatch):
    store = object.__new__(PostgreSQLGraphStore)
    store._schema_ready = set()
    store._search_ready_brains = set()
    store._schema_lock = threading.RLock()
    store._brains_lock = threading.RLock()
    calls = {"n": 0}

    class FakeCursor:
        def execute(self, sql):
            calls["n"] += 1
            if calls["n"] == 1:
                raise psycopg2.errors.UndefinedTable(
                    "relation kg_nodes does not exist"
                )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConn:
        def cursor(self, **kwargs):
            return FakeCursor()

        def commit(self):
            return None

        def rollback(self):
            return None

    @contextmanager
    def fake_borrow(pool):
        yield FakeConn()

    monkeypatch.setattr(
        "src.lib.postgresql.graph_store.ensure_brain_database", lambda brain_id: None
    )
    monkeypatch.setattr(
        "src.lib.postgresql.graph_store.get_brain_pool", lambda brain_id: object()
    )
    monkeypatch.setattr("src.lib.postgresql.graph_store.borrow", fake_borrow)
    monkeypatch.setattr(
        "src.lib.postgresql.graph_store.config.search_enabled", False
    )
    monkeypatch.setattr("src.lib.postgresql.graph_store.time.sleep", lambda _s: None)

    store._ensure_brain_schema("brand-new")
    assert "brand-new" in store._schema_ready
    assert calls["n"] == 2


def test_ensure_brain_schema_reraises_after_retries(monkeypatch):
    store = object.__new__(PostgreSQLGraphStore)
    store._schema_ready = set()
    store._search_ready_brains = set()
    store._schema_lock = threading.RLock()
    store._brains_lock = threading.RLock()

    class FakeCursor:
        def execute(self, sql):
            raise psycopg2.errors.DuplicateTable("relation already exists")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConn:
        def cursor(self, **kwargs):
            return FakeCursor()

        def commit(self):
            return None

        def rollback(self):
            return None

    @contextmanager
    def fake_borrow(pool):
        yield FakeConn()

    monkeypatch.setattr(
        "src.lib.postgresql.graph_store.ensure_brain_database", lambda brain_id: None
    )
    monkeypatch.setattr(
        "src.lib.postgresql.graph_store.get_brain_pool", lambda brain_id: object()
    )
    monkeypatch.setattr("src.lib.postgresql.graph_store.borrow", fake_borrow)
    monkeypatch.setattr(
        "src.lib.postgresql.graph_store.config.search_enabled", False
    )
    monkeypatch.setattr("src.lib.postgresql.graph_store.time.sleep", lambda _s: None)

    with pytest.raises(psycopg2.errors.DuplicateTable):
        store._ensure_brain_schema("brand-new")
    assert "brand-new" not in store._schema_ready
