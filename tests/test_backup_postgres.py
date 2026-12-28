from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import pytest
from brain_archive import Repository

from src.lib.postgresql import backup_codec as codec
from src.lib.postgresql._provisioning import ensure_brain_database
from src.lib.postgresql.backup_reader import (
    ENGINE_STATE_TABLES,
    EXCLUDED_TABLES,
    TABLE_COLUMNS,
    connect_brain,
    open_snapshot,
    prepare_connection,
)
from src.lib.postgresql.backup_writer import LOAD_ORDER, PostgresLoader
from src.lib.postgresql.vectors import string_to_int64
from backup_test_helpers import (
    clients,
    dump_tables,
    execute,
    new_brain_name,
    requires_postgres,
    seed_brain,
)

ROOT = Path(__file__).resolve().parents[1]


def copy_brain(source: str, target: str) -> None:
    ensure_brain_database(target)
    connection = connect_brain(target)
    try:
        with open_snapshot(source) as snapshot, connection:
            streams = snapshot.streams()
            loader = PostgresLoader(connection)
            loader.prepare(target, set(streams))
            prepare_connection(connection)
            for name in LOAD_ORDER:
                if name in streams:
                    loader.load(name, streams[name][1]())
    finally:
        connection.close()


SYSTEM_TABLES = {"data_brains", "data_crawl_specs", "data_source_sync"}


def test_every_engine_table_is_exported_or_excluded_on_purpose():
    found = set()
    for path in (ROOT / "src").rglob("*.py"):
        if path.parent.name == "backups":
            continue
        found |= set(re.findall(r"CREATE (?:UNLOGGED )?TABLE (?:IF NOT EXISTS )?(?!IF )(\w+)", path.read_text()))
    assert "kg_nodes" in found
    unmapped = found - set(TABLE_COLUMNS) - set(EXCLUDED_TABLES) - ENGINE_STATE_TABLES - SYSTEM_TABLES
    assert not unmapped, f"map these tables in backup_reader.py: {sorted(unmapped)}"


@pytest.mark.parametrize(
    "data",
    [
        {"uuid": "n", "name": "N", "labels": ["A", "B"], "v_id": 7, "properties": {"v_id": "9"}},
        {"uuid": "n", "name": "N", "labels": ["B", "A"], "v_id": "07"},
        {"uuid": "other", "name": None, "labels": "A"},
        {"$type": "datetime", "value": 1.0, "v_id": True, "labels": ["A", "A"]},
        {"v_id": 2**70, "properties": {"v_id": None}, "name": ""},
        {},
    ],
)
def test_graph_rows_survive_encoding(data):
    numbers = {7: ("vectors.nodes", "row:7"), 9: ("vectors.nodes", "row:9")}
    record = codec.encode_node("n", json.dumps(data), numbers)
    uuid, document = codec.decode_node(record)
    assert (uuid, json.loads(document)) == ("n", data)
    row = ("e", "KNOWS", "a", "b", json.dumps(data))
    edge = codec.decode_edge(codec.encode_edge(row, numbers))
    assert edge[:4] == row[:4] and json.loads(edge[4]) == data


def test_vector_ids_are_portable_only_when_they_can_be_recreated():
    assert codec.vector_record_id(string_to_int64("a"), "a") == "a"
    for row_id, uuid in ((5, "a"), (string_to_int64(""), ""), (string_to_int64("row:5"), "row:5")):
        record = codec.encode_vector("nodes", (row_id, uuid, [1.0], "{}"))
        assert codec.decode_vector(record)[:2] == (row_id, uuid)


@requires_postgres
def test_every_column_survives_a_copy():
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    execute(
        source,
        """
        INSERT INTO data_text_chunks (id, text, metadata, inserted_at, document) VALUES
            ('odd-1', NULL, NULL, '2026-03-04T05:06:07.891011+09', '{}'),
            ('odd-2', 'column', 'null', now(), '{"id": "different", "text": "document", "metadata": {"a": 1}}'),
            ('odd-3', '', '{"a": 1.0, "$type": "x"}', now(), '{"id": "odd-3", "metadata": {"a": 1}}');
        INSERT INTO data_structured_data (id, data, types, metadata, document) VALUES
            ('odd-1', NULL, NULL, NULL, '{"types": ["a"]}'),
            ('odd-2', '[]', ARRAY['a', NULL], '{}', '{"types": ["a", null]}');
        INSERT INTO data_kg_changes (id, type, change, document) VALUES ('odd-1', 'x', '{"a": 1}', '{"type": "x"}');
        INSERT INTO kg_nodes (uuid, data) VALUES ('odd-1', '{"labels": ["Z", "A"], "v_id": 42}');
        INSERT INTO kg_relationships VALUES ('odd-1', 'X', 'missing', 'ada', '{"v_id": 42}');
        """,
    )
    execute(source, "INSERT INTO vectors_nodes VALUES (%s, '', '[1,2,-0.1]', '{}')", (string_to_int64(""),))
    execute(source, "INSERT INTO vectors_nodes VALUES (12, 'mismatch', '[1e-30,2,3.4028235e38]', '{\"uuid\": 3}')")
    copy_brain(source, target)
    before = dump_tables(source)
    assert set(before) == {
        "data_text_chunks", "data_observations", "data_structured_data", "data_kg_changes", "data_conflicts", "kg_nodes",
        "kg_relationships", "vectors_nodes", "vectors_relationships", "vectors_data", "vectors_triplets",
    }
    assert dump_tables(target) == before


@requires_postgres
def test_spreadsheets_are_copied():
    from src.services.api.routes.spreadsheets import SCHEMA

    source, target = new_brain_name(), new_brain_name()
    clients()[0].create_brain(source)
    execute(source, SCHEMA)
    execute(
        source,
        """
        INSERT INTO spreadsheets (id, filename, sheets) VALUES
            ('6f1d6d8e-37a5-4f6e-9d0e-1f2a3b4c5d6e', 'a/b.xlsx', '[{"name": "S"}]');
        INSERT INTO spreadsheet_rows VALUES ('6f1d6d8e-37a5-4f6e-9d0e-1f2a3b4c5d6e', 0, 7, '{"A": 1.5}');
        """,
    )
    copy_brain(source, target)
    assert len(dump_tables(source)) == 2
    assert dump_tables(target) == dump_tables(source)


@requires_postgres
def test_vector_references_are_portable_and_left_out_data_is_reported(tmp_path):
    brain = new_brain_name()
    seed_brain(brain)
    execute(
        brain,
        """
        CREATE TABLE plugin_notes (id int); INSERT INTO plugin_notes VALUES (1), (2);
        ALTER TABLE kg_nodes ADD COLUMN extra text; UPDATE kg_nodes SET extra = 'x' WHERE uuid = 'ada';
        INSERT INTO vectors_nodes VALUES (99, 'empty', NULL, '{}');
        INSERT INTO kg_topic_sessions (topic_id, session_id) VALUES ('t', 's');
        """,
    )
    with open_snapshot(brain) as snapshot:
        nodes = {record["id"]: record for record in snapshot.streams()["nodes"][1]()}
        edge = next(iter(snapshot.streams()["edges"][1]()))
        excluded = {(e["name"], e["reason"], e["count"]) for e in snapshot.excluded}
    assert "v_id" not in nodes["ada"]["props"]["data"]
    assert [r["id"] for r in nodes["ada"]["props"]["brainapi"]["vectors"]] == ["vector-ada"]
    assert [(r["stream"], r["id"]) for r in edge["props"]["brainapi"]["vectors"]] == [
        ("vectors.relationships", "vector-visit"),
        ("vectors.nodes", "vector-ada"),
    ]
    assert excluded == {
        ("plugin_notes", "unsupported", 2),
        ("kg_nodes.extra", "unsupported", 1),
        ("vectors_nodes without an embedding", "unsupported", 1),
        ("kg_topic_sessions", "derived", 1),
    }


@requires_postgres
def test_all_streams_come_from_one_moment():
    brain = new_brain_name()
    seed_brain(brain)
    before = dump_tables(brain)
    with open_snapshot(brain) as snapshot:
        execute(brain, "DELETE FROM kg_nodes; DELETE FROM vectors_nodes; UPDATE data_text_chunks SET text = 'changed'")
        streams = snapshot.streams()
        assert len(list(streams["nodes"][1]())) == len(before["kg_nodes"])
        assert len(list(streams["vectors.nodes"][1]())) == len(before["vectors_nodes"])
        assert all("changed" != record["text"] for record in streams["chunks"][1]())


@requires_postgres
def test_a_running_export_does_not_block_a_process_that_opens_the_brain_for_the_first_time():
    brain = new_brain_name()
    seed_brain(brain)
    with open_snapshot(brain) as snapshot:
        list(snapshot.streams()["nodes"][1]())
        data, graph, vectors = clients()
        fresh = type(data)()

        def first_use():
            fresh.get_text_chunks_by_ids(["chunk-1-0"], brain_id=brain)
            graph.get_brain(brain)
            vectors.get_by_ids(["vector-ada"], "nodes", brain)

        thread = threading.Thread(target=first_use, daemon=True)
        thread.start()
        thread.join(5)
        blocked = thread.is_alive()
    thread.join(5)
    assert not blocked


@requires_postgres
def test_two_reads_of_the_same_brain_have_equal_digests(tmp_path):
    brain, repository = new_brain_name(), Repository(tmp_path)
    seed_brain(brain, passages=50)
    digests = []
    for _ in range(2):
        with open_snapshot(brain) as snapshot:
            digests.append(
                {name: repository.digest(kind, rows()) for name, (kind, rows) in snapshot.streams().items()}
            )
        execute(brain, "UPDATE data_text_chunks SET text = text")
    assert digests[0] == digests[1] and digests[0]["chunks"]["count"] == 50
