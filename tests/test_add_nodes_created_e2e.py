"""Concurrency check for add_nodes created flags against a real graph store.

Skipped unless Neo4j or Postgres is reachable in this environment.
Run with NEO4J_E2E_REQUIRED=1 or PROGRESSIVE_POSTGRES_TEST_URI / INGEST_TEST_POSTGRES=1.
Community Neo4j only has the `neo4j` database.
"""

from __future__ import annotations

import os
import threading
from uuid import uuid4

import pytest

from src.constants.kg import Node

BRAIN_ID = "neo4j"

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


def _neo4j_required() -> bool:
    flag = os.getenv("NEO4J_E2E_REQUIRED", "")
    return flag.lower() in {"1", "true", "yes"} or os.getenv("CI") == "true"


def _apply_neo4j_env() -> None:
    from src.config import config

    config.neo4j.host = os.getenv("NEO4J_HOST", config.neo4j.host)
    config.neo4j.port = os.getenv("NEO4J_PORT", config.neo4j.port)
    config.neo4j.username = os.getenv("NEO4J_USERNAME", config.neo4j.username)
    config.neo4j.password = os.getenv("NEO4J_PASSWORD", config.neo4j.password)
    config.graph_raw_write_enabled = False


def _neo4j_connectable() -> bool:
    _apply_neo4j_env()
    try:
        from neo4j import GraphDatabase
        from src.config import config

        driver = GraphDatabase.driver(
            f"bolt://{config.neo4j.host}:{config.neo4j.port}",
            auth=(config.neo4j.username, config.neo4j.password),
        )
        driver.verify_connectivity()
        driver.close()
        return True
    except Exception:
        return False


def _postgres_uri():
    return os.getenv("PROGRESSIVE_POSTGRES_TEST_URI")


def _postgres_ready() -> bool:
    uri = _postgres_uri()
    if not uri and os.getenv("INGEST_TEST_POSTGRES") != "1":
        return False
    try:
        import psycopg2
        from src.config import config

        if uri:
            conn = psycopg2.connect(uri)
        else:
            conn = psycopg2.connect(
                host=config.postgresql.host,
                port=config.postgresql.port,
                user=config.postgresql.username,
                password=config.postgresql.password,
                dbname=config.postgresql.database,
            )
        conn.close()
        return True
    except Exception:
        return False


def _configure_postgres_from_uri(uri: str):
    from urllib.parse import urlparse
    from src.config import config

    parsed = urlparse(uri)
    config.postgresql.host = parsed.hostname
    config.postgresql.port = parsed.port or 5432
    config.postgresql.username = parsed.username
    config.postgresql.password = parsed.password
    if parsed.path and parsed.path != "/":
        config.postgresql.database = parsed.path.lstrip("/")


def _person(uuid, name="Alice"):
    return Node(uuid=uuid, labels=["PERSON"], name=name)


def _assert_single_creator(client, brain_id, node_uuid):
    barrier = threading.Barrier(2)
    created = []
    errors = []

    def worker():
        try:
            barrier.wait(timeout=5)
            added = client.add_nodes([_person(node_uuid)], brain_id)
            created.append(bool(added[0].metadata.get("_created_this_write")))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors
    assert created.count(True) == 1, created
    assert created.count(False) == 1, created
    again = client.add_nodes([_person(node_uuid)], brain_id)
    assert again[0].metadata.get("_created_this_write") is False


@pytest.mark.xfail(
    strict=False,
    raises=AssertionError,
    reason=(
        "Neo4j MERGE ON CREATE is not unique without a uuid uniqueness constraint; "
        "a follow-up migration should drop the uuid range index, de-duplicate, then add the constraint"
    ),
)
def test_neo4j_add_nodes_created_flag_under_concurrency():
    if not _neo4j_connectable():
        if _neo4j_required():
            pytest.fail("Neo4j e2e is required but Neo4j is not reachable")
        pytest.skip("Neo4j is not available")

    from src.lib.neo4j.client import Neo4jClient

    client = Neo4jClient()
    node_uuid = f"alice-{uuid4().hex[:8]}"
    try:
        client.ensure_database(BRAIN_ID)
        _assert_single_creator(client, BRAIN_ID, node_uuid)
    finally:
        try:
            client._run_query(
                "MATCH (n {uuid: $uuid}) DETACH DELETE n",
                BRAIN_ID,
                {"uuid": node_uuid},
            )
        except Exception:
            pass
        try:
            client.driver.close()
        except Exception:
            pass


def test_postgres_add_nodes_created_flag_under_concurrency():
    uri = _postgres_uri()
    if not _postgres_ready():
        pytest.skip(
            "Postgres is not available (set PROGRESSIVE_POSTGRES_TEST_URI or INGEST_TEST_POSTGRES=1)"
        )
    if uri:
        _configure_postgres_from_uri(uri)

    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    client = NetworkXGraphClient()
    brain_id = f"created{uuid4().hex[:12]}"
    node_uuid = f"alice-{uuid4().hex[:8]}"
    try:
        client.ensure_database(brain_id)
        _assert_single_creator(client, brain_id, node_uuid)
    finally:
        try:
            client.clear_brain_data(brain_id)
        except Exception:
            pass
