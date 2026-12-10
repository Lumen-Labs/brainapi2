"""Concurrency check for add_nodes created flags against a real graph store.

Skipped unless Neo4j or Postgres is reachable in this environment.
Run with NEO4J_E2E_REQUIRED=1 or PROGRESSIVE_POSTGRES_TEST_URI / INGEST_TEST_POSTGRES=1.
"""

from __future__ import annotations

import os
import threading
from uuid import uuid4

import pytest

from src.constants.kg import Node


def _neo4j_required() -> bool:
    flag = os.getenv("NEO4J_E2E_REQUIRED", "")
    return flag.lower() in {"1", "true", "yes"} or os.getenv("CI") == "true"


def _neo4j_connectable() -> bool:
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


def test_neo4j_add_nodes_created_flag_under_concurrency():
    if not _neo4j_connectable():
        if _neo4j_required():
            pytest.fail("Neo4j e2e is required but Neo4j is not reachable")
        pytest.skip("Neo4j is not available")

    from src.lib.neo4j.client import Neo4jClient

    client = Neo4jClient()
    brain_id = f"created{uuid4().hex[:12]}"
    node_uuid = f"alice-{uuid4().hex[:8]}"
    try:
        client.ensure_database(brain_id)
        _assert_single_creator(client, brain_id, node_uuid)
    finally:
        try:
            client._run_query(
                "MATCH (n {uuid: $uuid}) DETACH DELETE n",
                brain_id,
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
