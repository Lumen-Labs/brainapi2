"""Run with ATLAS_TEST_POSTGRES=1 against a disposable local database only."""

import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import psycopg2
import pytest
from psycopg2 import sql
from psycopg2.extras import Json, execute_values

from src.lib.postgresql.graph_store import PostgreSQLGraphStore
from src.services.explore.store import AtlasStore, SnapshotExpired

pytestmark = pytest.mark.skipif(
    os.getenv("ATLAS_TEST_POSTGRES") != "1",
    reason="Requires local disposable PostgreSQL database",
)


@pytest.fixture
def store():
    db = "atlas_test_" + uuid4().hex
    # Unix socket, current OS user; never use the application's credentials.
    admin = psycopg2.connect(dbname="postgres")
    admin.autocommit = True
    with admin.cursor() as cur:
        cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db)))
    conn = psycopg2.connect(dbname=db)
    with conn.cursor() as cur:
        cur.execute("CREATE TABLE kg_nodes(uuid TEXT PRIMARY KEY,data JSONB NOT NULL)")
        cur.execute(
            "CREATE TABLE kg_relationships(uuid TEXT PRIMARY KEY,source_uuid TEXT,target_uuid TEXT,rel_type TEXT,data JSONB)"
        )
        execute_values(
            cur,
            "INSERT INTO kg_nodes VALUES %s",
            [
                (
                    str(i),
                    Json(
                        {
                            "name": f"Entity {i}",
                            "labels": ["PERSON" if i % 2 else "PROJECT"],
                        }
                    ),
                )
                for i in range(800)
            ],
        )
        execute_values(
            cur,
            "INSERT INTO kg_relationships VALUES %s",
            [(f"e{i:04}", "0", str(i), "KNOWS", Json({})) for i in range(1, 800)],
        )
    conn.commit()

    @contextmanager
    def connection(brain_id):
        assert brain_id == "test-brain"
        yield conn

    value = object.__new__(AtlasStore)
    value.graph = SimpleNamespace(_connection=connection)
    try:
        yield value
    finally:
        conn.close()
        with admin.cursor() as cur:
            cur.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(db)))
        admin.close()


def test_background_snapshot_publish_and_progressive_reads(store):
    task = Mock()
    with patch.dict(
        "sys.modules", {"src.workers.tasks.explore": SimpleNamespace(build_atlas=task)}
    ):
        first = store.read("test-brain")
        assert first["status"] == "building"
        token = task.apply_async.call_args.kwargs["args"][1]
        second = store.read("test-brain")
        assert second["status"] == "building"
        task.apply_async.assert_called_once()
    store.build("test-brain", token)
    overview = store.read("test-brain")
    assert overview["status"] == "ready"
    assert overview["coverage"]["things"] == 800
    assert sum(g["count"] for g in overview["groups"]) == 800
    group = overview["groups"][0]["id"]
    detail = store.read("test-brain", group=group, snapshot=overview["snapshotId"])
    assert detail["things"]
    assert len(detail["connections"]) <= 300
    # High-degree neighborhood pagination must expose every relationship once.
    ids, cursor = set(), None
    for _ in range(10):
        page = store.read("test-brain", node="0", cursor=cursor)
        page_ids = {e["id"] for e in page["connections"]}
        assert not ids & page_ids
        ids |= page_ids
        cursor = page["nextCursor"]
        if not cursor:
            break
    assert len(ids) == 799
    assert cursor is None
    filtered = store.read("test-brain", node="0", connection_types=["MISSING"])
    assert filtered["connections"] == []
    assert [t["id"] for t in filtered["things"]] == ["0"]
    with pytest.raises(SnapshotExpired):
        store.read("test-brain", group=group, snapshot="expired")
    with pytest.raises(AssertionError):
        store.read("other-brain")


def test_failed_build_keeps_previous_snapshot_and_releases_claim(store):
    task = Mock()
    with patch.dict(
        "sys.modules", {"src.workers.tasks.explore": SimpleNamespace(build_atlas=task)}
    ):
        store.overview("test-brain")
    token = task.apply_async.call_args.kwargs["args"][1]
    store.build("test-brain", token)
    with store.transaction("test-brain") as cur:
        cur.execute(
            "UPDATE explore_state SET build_token='new-build',build_until=now()+interval '1 minute'"
        )
    before = store.read("test-brain")["snapshotId"]
    with (
        patch(
            "src.services.explore.store.build_communities",
            side_effect=RuntimeError("failure"),
        ),
        pytest.raises(RuntimeError),
    ):
        store.build("test-brain", "new-build")
    after = store.read("test-brain")
    assert after["snapshotId"] == before
    assert after["status"] == "failed"


def test_warm_atlas_reads_bypass_schema_initialization_lock(store):
    task = Mock()
    with patch.dict(
        "sys.modules", {"src.workers.tasks.explore": SimpleNamespace(build_atlas=task)}
    ):
        store.overview("test-brain")
    store.build("test-brain", task.apply_async.call_args.kwargs["args"][1])
    with store.graph._connection("test-brain") as conn:
        with psycopg2.connect(conn.dsn) as contender, contender.cursor() as cursor:
            cursor.execute("SELECT pg_advisory_xact_lock(19650614)")
            # A regression must fail quickly, even if it attempts the old lock.
            with conn.cursor() as reader:
                reader.execute("SET statement_timeout = '500ms'")
            conn.commit()
            assert store.read("test-brain")["status"] == "ready"
        contender.close()


def test_cold_graph_metadata_reads_without_waiting_for_ingestion_ddl_lock(store):
    graph = PostgreSQLGraphStore()
    with store.graph._connection("test-brain") as conn:
        with conn.cursor() as cursor:
            cursor.execute("SET lock_timeout = '500ms'")
        conn.commit()
        with (
            psycopg2.connect(conn.dsn) as writer,
            writer.cursor() as cursor,
            patch("src.lib.postgresql.graph_store.ensure_brain_database"),
            patch("src.lib.postgresql.graph_store.borrow_brain", store.graph._connection),
        ):
            cursor.execute("LOCK TABLE kg_nodes, kg_relationships IN ROW EXCLUSIVE MODE")
            assert graph.graph_summary("test-brain")["relationships"] == 799
            assert graph.node_property_keys("test-brain") == ["name"]
            assert not graph._schema_ready
        writer.close()


def test_unfiltered_overview_reads_published_aggregates_without_live_graph(store):
    task = Mock()
    with patch.dict(
        "sys.modules", {"src.workers.tasks.explore": SimpleNamespace(build_atlas=task)}
    ):
        store.overview("test-brain")
    store.build("test-brain", task.apply_async.call_args.kwargs["args"][1])

    with store.graph._connection("test-brain") as conn:
        with conn.cursor() as reader:
            reader.execute("SET lock_timeout = '500ms'")
        conn.commit()
        with psycopg2.connect(conn.dsn) as writer, writer.cursor() as cursor:
            cursor.execute("LOCK TABLE kg_nodes, kg_relationships IN ACCESS EXCLUSIVE MODE")
            overview = store.read("test-brain")
        writer.close()

    assert overview["status"] == "ready"
    assert overview["coverage"]["things"] == 800

    # Snapshots created by an older worker continue to use live aggregation.
    with store.transaction("test-brain") as cur:
        cur.execute("UPDATE explore_snapshots SET payload = payload - 'overviewLinks'")
    assert store.read("test-brain") == overview


def test_overview_restarts_after_clearing_atlas_state(store):
    task = Mock()
    with patch.dict(
        "sys.modules", {"src.workers.tasks.explore": SimpleNamespace(build_atlas=task)}
    ):
        store.overview("test-brain")
        with store.transaction("test-brain") as cur:
            cur.execute("TRUNCATE explore_state")
        assert store.read("test-brain")["status"] == "building"
        assert task.apply_async.call_count == 2


def test_graph_summary_counts_without_listing_graph_records(store):
    from src.lib.postgresql.graph_store import PostgreSQLGraphStore

    graph = PostgreSQLGraphStore()
    graph._connection = store.graph._connection
    assert graph.graph_summary("test-brain") == {
        "nodes": 800,
        "relationships": 799,
        "entity_labels": [{"label": "PERSON", "count": 400}, {"label": "PROJECT", "count": 400}],
        "relationship_types": [{"type": "KNOWS", "count": 799}],
    }
    assert graph.node_property_keys("test-brain") == ["name"]
