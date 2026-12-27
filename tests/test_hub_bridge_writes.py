import os
import uuid
from contextlib import contextmanager

import psycopg2
import pytest
from psycopg2 import sql

from src.core.read_replica import revision
from src.lib.postgresql.graph_store import PostgreSQLGraphStore
from src.lib.postgresql.write_track import WriteTrackingConnection

BRAIN = "test"


class CountingCursor(psycopg2.extensions.cursor):
    statements = []

    def execute(self, query, vars=None):
        text = query.decode() if isinstance(query, bytes) else str(query)
        CountingCursor.statements.append(text)
        return super().execute(query, vars)


@pytest.fixture
def store(monkeypatch):
    uri = os.getenv("PROGRESSIVE_POSTGRES_TEST_URI")
    if not uri:
        pytest.skip("Disposable PostgreSQL URI was not provided")
    schema = "hub_bridges_" + uuid.uuid4().hex
    admin = psycopg2.connect(uri)
    admin.autocommit = True
    with admin.cursor() as cur:
        cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    conn = psycopg2.connect(
        uri, options="-c search_path=" + schema, cursor_factory=CountingCursor
    )
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE kg_hub_bridges (
                event_a TEXT NOT NULL,
                event_b TEXT NOT NULL,
                shared_entity TEXT NOT NULL,
                shared_entity_name TEXT NOT NULL DEFAULT '',
                weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                PRIMARY KEY (event_a, event_b, shared_entity),
                CHECK (event_a < event_b)
            )
            """
        )
    conn.commit()
    value = object.__new__(PostgreSQLGraphStore)
    value.bumps = []

    @contextmanager
    def connection(brain_id):
        assert brain_id == BRAIN
        yield WriteTrackingConnection(conn, brain_id)

    monkeypatch.setattr(value, "_connection", connection)
    monkeypatch.setattr(value, "_ensure_brain_schema", lambda brain_id: None)
    monkeypatch.setattr(
        revision, "bump_revision_on_connection", lambda raw: value.bumps.append(raw)
    )
    CountingCursor.statements = []
    try:
        yield value
    finally:
        conn.close()
        with admin.cursor() as cur:
            cur.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
        admin.close()


def inserts():
    return sum("INSERT INTO kg_hub_bridges" in s for s in CountingCursor.statements)


@pytest.mark.parametrize("method", ["upsert_hub_bridges", "replace_hub_bridges"])
def test_bridges_are_normalized_and_the_last_duplicate_wins(store, method):
    bridges = [
        ("e2", "e1", "hub", "Old name", 0.5),
        ("e1", "e2", "hub", "New name", 0.75),
        ("e1", "e2", "other", None, 1),
        ("e3", "e3", "hub", "Self", 1.0),
        ("", "e3", "hub", "Missing", 1.0),
    ]
    assert getattr(store, method)(BRAIN, bridges) == len(bridges)
    assert store.get_hub_bridges_for_events(BRAIN, ["e1", "e2", "e3"]) == [
        ("e1", "e2", "hub", "New name", 0.75),
        ("e1", "e2", "other", "", 1.0),
    ]


@pytest.mark.parametrize("method", ["upsert_hub_bridges", "replace_hub_bridges"])
def test_many_bridges_are_written_in_batches(store, method):
    bridges = [(f"a{i:05}", f"b{i:05}", "hub", "Hub", 1.0) for i in range(2500)]
    getattr(store, method)(BRAIN, bridges)
    assert store.count_hub_bridges(BRAIN) == 2500
    assert inserts() == 3


@pytest.mark.parametrize("method", ["upsert_hub_bridges", "replace_hub_bridges"])
@pytest.mark.parametrize("other", ["Find", "Web Rendering Service", "uuid-new", "ZZZ", "_x"])
def test_event_ids_the_database_sorts_differently_are_saved(store, method, other):
    event = "a03ea159-2213-4eac-b85c-06688dd0d907"
    getattr(store, method)(BRAIN, [(event, other, "hub", "Hub", 0.5)])
    getattr(store, method)(BRAIN, [(other, event, "hub", "Hub", 0.9)])
    found = store.get_hub_bridges_for_events(BRAIN, [other])
    assert [({a, b}, weight) for a, b, _, _, weight in found] == [({event, other}, 0.9)]


def test_upsert_updates_existing_rows_and_keeps_the_rest(store):
    store.upsert_hub_bridges(
        BRAIN, [("e1", "e2", "hub", "Hub", 0.5), ("e1", "e3", "hub", "Hub", 0.5)]
    )
    store.upsert_hub_bridges(BRAIN, [("e2", "e1", "hub", "Renamed", 0.9)])
    assert store.get_hub_bridges_for_events(BRAIN, ["e1"]) == [
        ("e1", "e2", "hub", "Renamed", 0.9),
        ("e1", "e3", "hub", "Hub", 0.5),
    ]


def test_replace_clears_old_rows_even_without_new_ones(store):
    store.upsert_hub_bridges(BRAIN, [("e1", "e2", "hub", "Hub", 1.0)])
    assert store.replace_hub_bridges(BRAIN, []) == 0
    assert store.count_hub_bridges(BRAIN) == 0


def test_writes_advance_the_published_revision(store):
    store.upsert_hub_bridges(BRAIN, [("e1", "e2", "hub", "Hub", 1.0)])
    assert len(store.bumps) == 1
