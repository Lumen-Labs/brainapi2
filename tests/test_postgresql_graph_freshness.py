from __future__ import annotations

import os
from uuid import uuid4

import pytest

from src.constants.kg import Node, Predicate
from src.lib.postgresql import graph_store
from src.lib.postgresql.networkx_client import NetworkXGraphClient
from test_as_of_validity_e2e import _configure_postgres, _drop_brain, _postgres_ready, _restore_postgres

pytestmark = pytest.mark.skipif(not _postgres_ready(), reason="PostgreSQL is not available")


@pytest.fixture
def processes():
    uri = os.environ["PROGRESSIVE_POSTGRES_TEST_URI"]
    original = _configure_postgres(uri)
    brain_id = "fresh" + uuid4().hex[:10]
    writer, reader = NetworkXGraphClient(), NetworkXGraphClient()
    nodes = [Node(uuid=uid, name=uid, labels=["TOPIC"]) for uid in ("a", "b", "c")]
    writer.add_nodes(nodes, brain_id)
    writer.add_relationship(
        nodes[0], Predicate(uuid="fact", name="STATES", description="A fact", properties={"source_chunk_ids": ["one"]}),
        nodes[1], brain_id,
    )
    yield writer, reader, brain_id
    _drop_brain(uri, brain_id)
    _restore_postgres(original)


def closed(client, brain_id):
    edge = client._store.get_brain(brain_id).graph.edges["a", "b", "fact"]
    return bool(edge.get("valid_to"))


def close_fact(client, brain_id):
    client.update_properties("fact", "relationship", brain_id, {"valid_to": "2026-12-25T00:00:00Z"}, [])


def stored_row(brain_id, table, uuid):
    from src.config import config
    from src.lib.postgresql._naming import brain_db_name
    import psycopg2
    import psycopg2.extras

    conn = psycopg2.connect(
        host=config.postgresql.host,
        port=config.postgresql.port,
        dbname=brain_db_name(brain_id),
        user=config.postgresql.username,
        password=config.postgresql.password,
    )
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if table == "kg_nodes":
                cur.execute("SELECT data FROM kg_nodes WHERE uuid = %s", (uuid,))
            else:
                cur.execute("SELECT data FROM kg_relationships WHERE uuid = %s", (uuid,))
            row = cur.fetchone()
            return dict(row["data"]) if row else {}
    finally:
        conn.close()


def test_changes_that_keep_the_row_count_reach_other_processes(processes, monkeypatch):
    monkeypatch.setattr(graph_store, "_GRAPH_COUNTS_TTL_SECONDS", 0)
    writer, reader, brain_id = processes
    assert not closed(reader, brain_id)
    close_fact(writer, brain_id)
    assert closed(reader, brain_id)
    writer.update_properties("fact", "relationship", brain_id, {}, ["valid_to"])
    assert not closed(reader, brain_id)
    writer.update_properties("c", "node", brain_id, {"description": "New text"}, [])
    assert reader._store.get_brain(brain_id).node_data("c")["description"] == "New text"


def test_citing_lookup_never_uses_an_older_copy(processes):
    writer, reader, brain_id = processes
    assert not closed(reader, brain_id)
    close_fact(writer, brain_id)
    _, triples = reader.nodes_and_edges_citing(brain_id, ["one"], [])
    assert triples[0][1].properties["valid_to"]


def test_own_writes_keep_the_loaded_graph(processes, monkeypatch):
    monkeypatch.setattr(graph_store, "_GRAPH_COUNTS_TTL_SECONDS", 0)
    writer, _, brain_id = processes
    loaded = writer._store.get_brain(brain_id)
    close_fact(writer, brain_id)
    extra = Node(uuid="d", name="d", labels=["TOPIC"])
    writer.add_nodes([extra], brain_id)
    writer.add_relationship(
        extra, Predicate(uuid="extra", name="STATES", description="Another"),
        Node(uuid="c", name="c", labels=["TOPIC"]), brain_id,
    )
    assert writer._store.get_brain(brain_id) is loaded
    writer.remove_nodes(["d"], brain_id)
    writer._store.delete_relationships_by_uuids(brain_id, ["fact"])
    assert writer._store.get_brain(brain_id) is loaded
    assert loaded.graph.number_of_edges() == 0


def test_warm_process_update_sees_closed_fact_instead_of_clobbering(processes):
    writer, reader, brain_id = processes
    assert not closed(reader, brain_id)
    close_fact(writer, brain_id)
    skipped = reader.update_properties(
        "fact",
        "relationship",
        brain_id,
        {"description": "stale overwrite", "valid_to": None},
        [],
        expected_open=True,
    )
    assert skipped is None
    stored = stored_row(brain_id, "kg_relationships", "fact")
    assert stored.get("valid_to") == "2026-12-25T00:00:00Z"
    assert stored.get("description") == "A fact"
    assert closed(reader, brain_id)


def test_warm_process_update_applies_on_fresh_row(processes):
    writer, reader, brain_id = processes
    reader._store.get_brain(brain_id)
    writer.update_properties(
        "fact", "relationship", brain_id, {"description": "from writer"}, []
    )
    updated = reader.update_properties(
        "fact", "relationship", brain_id, {"note": "from reader"}, []
    )
    assert updated is not None
    stored = stored_row(brain_id, "kg_relationships", "fact")
    assert stored.get("description") == "from writer"
    assert stored.get("note") == "from reader"
    writer.update_properties("c", "node", brain_id, {"description": "from writer"}, [])
    reader.update_properties("c", "node", brain_id, {"note": "from reader"}, [])
    node = stored_row(brain_id, "kg_nodes", "c")
    assert node.get("description") == "from writer"
    assert node.get("note") == "from reader"


def test_warm_process_verification_keeps_other_process_edit(processes):
    writer, reader, brain_id = processes
    reader._store.get_brain(brain_id)
    close_fact(writer, brain_id)
    writer.update_properties(
        "fact", "relationship", brain_id, {"description": "closed by writer"}, []
    )
    reader.set_fact_verification(
        "fact",
        brain_id,
        kind="relationship",
        properties={"verification_status": "verified"},
        history_entry={"to_state": "verified"},
    )
    stored = stored_row(brain_id, "kg_relationships", "fact")
    assert stored.get("valid_to") == "2026-12-25T00:00:00Z"
    assert stored.get("description") == "closed by writer"
    assert stored.get("verification_status") == "verified"


def test_orphan_delete_drops_node_versions(processes, monkeypatch):
    monkeypatch.setattr(graph_store, "_GRAPH_COUNTS_TTL_SECONDS", 0)
    writer, _, brain_id = processes
    loaded = writer._store.get_brain(brain_id)
    assert "c" in loaded.node_versions
    removed = writer.remove_orphan_nodes(["c"], brain_id)
    assert [node.uuid for node in removed] == ["c"]
    assert "c" not in loaded.graph
    assert "c" not in loaded.node_versions
    assert writer._store.get_brain(brain_id) is loaded
