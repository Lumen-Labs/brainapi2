"""Serial replay of recorded extraction output must produce the same graph twice."""

from __future__ import annotations

import uuid

import psycopg2
import pytest

from src.core.saving.ingest_replay import (
    concurrent_replay_matches_serial,
    graphs_equal,
    serial_replay_is_stable,
    snapshot_graph,
)
from src.lib.postgresql._naming import brain_db_name
from src.lib.postgresql._provisioning import connect_kwargs
from src.lib.postgresql.graph_store import PostgreSQLGraphStore


def _postgres_ready() -> bool:
    try:
        conn = psycopg2.connect(**connect_kwargs("postgres"))
    except Exception:
        return False
    conn.close()
    return True


pytestmark = pytest.mark.skipif(
    not _postgres_ready(),
    reason="Local PostgreSQL is required for the replay harness",
)


UNITS = [
    {
        "unit_id": "doc-a",
        "relationships": [
            {
                "uuid": "rel-alice-acme",
                "name": "WORKS_AT",
                "tail": {
                    "uuid": "alice",
                    "name": "Alice",
                    "type": "PERSON",
                    "description": "Engineer",
                    "source_chunk_ids": ["doc-a"],
                },
                "tip": {
                    "uuid": "acme",
                    "name": "Acme",
                    "type": "ORG",
                    "description": "Company",
                    "source_chunk_ids": ["doc-a"],
                },
            }
        ],
    },
    {
        "unit_id": "doc-b",
        "relationships": [
            {
                "uuid": "rel-alice-paris",
                "name": "LIVES_IN",
                "tail": {
                    "uuid": "alice",
                    "name": "Alice",
                    "type": "PERSON",
                    "description": "Engineer",
                    "source_chunk_ids": ["doc-b"],
                },
                "tip": {
                    "uuid": "paris",
                    "name": "Paris",
                    "type": "PLACE",
                    "description": "City",
                    "source_chunk_ids": ["doc-b"],
                },
            }
        ],
    },
]


def _drop_brain(brain_id: str) -> None:
    dbname = brain_db_name(brain_id)
    conn = psycopg2.connect(**connect_kwargs("postgres"))
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid()",
                (dbname,),
            )
            cur.execute(f'DROP DATABASE IF EXISTS "{dbname}"')
    finally:
        conn.close()


def _read_graph(brain_id: str) -> dict:
    conn = psycopg2.connect(**connect_kwargs(brain_db_name(brain_id)))
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT uuid, data FROM kg_nodes")
            nodes = []
            for node_uuid, data in cur.fetchall():
                row = dict(data)
                row["uuid"] = node_uuid
                nodes.append(row)
            cur.execute(
                "SELECT uuid, rel_type, source_uuid, target_uuid FROM kg_relationships"
            )
            edges = [
                {
                    "uuid": rel_uuid,
                    "rel_type": rel_type,
                    "source_uuid": source_uuid,
                    "target_uuid": target_uuid,
                }
                for rel_uuid, rel_type, source_uuid, target_uuid in cur.fetchall()
            ]
    finally:
        conn.close()
    return snapshot_graph(nodes, edges)


def test_two_serial_replays_produce_the_same_graph():
    brains: list[str] = []

    def publish_factory():
        brain_id = "replay" + uuid.uuid4().hex[:10]
        brains.append(brain_id)
        store = PostgreSQLGraphStore()
        store.ensure_database(brain_id)

        def publish(unit, report):
            report.add("resolve", 0.0)
            report.add("embed", 0.0)
            for relationship in unit["relationships"]:
                for endpoint in (relationship["tail"], relationship["tip"]):
                    store.merge_node(
                        brain_id,
                        [endpoint["type"]],
                        {"uuid": endpoint["uuid"], "name": endpoint["name"]},
                        {
                            "uuid": endpoint["uuid"],
                            "name": endpoint["name"],
                            "description": endpoint.get("description") or "",
                            "source_chunk_ids": list(endpoint.get("source_chunk_ids") or []),
                        },
                    )
                store.merge_relationship(
                    brain_id,
                    [relationship["tail"]["type"]],
                    relationship["tail"]["name"],
                    [relationship["tip"]["type"]],
                    relationship["tip"]["name"],
                    relationship["name"],
                    {"uuid": relationship["uuid"]},
                    subject_uuid=relationship["tail"]["uuid"],
                    object_uuid=relationship["tip"]["uuid"],
                )
            report.add("index", 0.0, tokens=12, throttles=0)

        def snapshot():
            return _read_graph(brain_id)

        def cleanup():
            _drop_brain(brain_id)

        return publish, snapshot, cleanup

    try:
        stable, first, second = serial_replay_is_stable(UNITS, publish_factory)
        assert stable
        assert graphs_equal(first.graph, second.graph)
        assert first.summary()["stages"]["write"]["count"] == 2
        assert first.summary()["stages"]["index"]["tokens"] == 24
        assert {node["uuid"] for node in first.graph["nodes"]} == {"alice", "acme", "paris"}
    finally:
        for brain_id in brains:
            _drop_brain(brain_id)


PARALLEL_UNITS = [
    {
        "unit_id": "doc-a",
        "relationships": [
            {
                "uuid": "rel-a",
                "name": "WORKS_AT",
                "tail": {
                    "uuid": "alice-a",
                    "name": "Alice",
                    "type": "PERSON",
                    "description": "Engineer",
                    "source_chunk_ids": ["doc-a"],
                },
                "tip": {
                    "uuid": "acme-a",
                    "name": "Acme",
                    "type": "ORG",
                    "description": "Company",
                    "source_chunk_ids": ["doc-a"],
                },
            }
        ],
    },
    {
        "unit_id": "doc-b",
        "relationships": [
            {
                "uuid": "rel-b",
                "name": "LIVES_IN",
                "tail": {
                    "uuid": "alice-b",
                    "name": "Alice",
                    "type": "PERSON",
                    "description": "Engineer",
                    "source_chunk_ids": ["doc-b"],
                },
                "tip": {
                    "uuid": "paris-b",
                    "name": "Paris",
                    "type": "PLACE",
                    "description": "City",
                    "source_chunk_ids": ["doc-b"],
                },
            }
        ],
    },
]


def test_concurrent_replay_matches_serial_publish_order():
    from src.core.saving.ingest_publication import resolve_operations_at_publish
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    brains: list[str] = []

    def publish_factory():
        brain_id = "replay" + uuid.uuid4().hex[:10]
        brains.append(brain_id)
        store = PostgreSQLGraphStore()
        store.ensure_database(brain_id)
        graph = NetworkXGraphClient()

        def publish(unit, report):
            operations = []
            for relationship in unit["relationships"]:
                nodes = []
                for endpoint in (relationship["tail"], relationship["tip"]):
                    nodes.append({
                        "uuid": endpoint["uuid"],
                        "name": endpoint["name"],
                        "labels": [endpoint["type"]],
                        "description": endpoint.get("description") or "",
                        "properties": {
                            "source_chunk_ids": list(endpoint.get("source_chunk_ids") or []),
                        },
                    })
                operations.append({
                    "adapter": "graph",
                    "method": "add_nodes",
                    "args": {
                        "nodes": nodes,
                        "identification_params": None,
                        "metadata": None,
                    },
                })
                operations.append({
                    "adapter": "graph",
                    "method": "add_relationship",
                    "args": {
                        "subject": nodes[0],
                        "predicate": {
                            "uuid": relationship["uuid"],
                            "name": relationship["name"],
                            "description": relationship["name"],
                        },
                        "to_object": nodes[1],
                    },
                })
            started = __import__("time").perf_counter()
            resolved = resolve_operations_at_publish(brain_id, operations, graph)
            report.add("resolve", __import__("time").perf_counter() - started)
            from src.constants.kg import Node, Predicate

            for operation in resolved:
                args = operation["args"]
                if operation["method"] == "add_nodes":
                    graph.add_nodes(
                        [Node.model_validate(node) for node in args["nodes"]],
                        brain_id,
                    )
                else:
                    graph.add_relationship(
                        Node.model_validate(args["subject"]),
                        Predicate.model_validate(args["predicate"]),
                        Node.model_validate(args["to_object"]),
                        brain_id,
                    )

        def snapshot():
            graph_snapshot = _read_graph(brain_id)
            names = sorted(node["name"] for node in graph_snapshot["nodes"])
            graph_snapshot["names"] = names
            graph_snapshot["nodes"] = [
                {key: value for key, value in node.items() if key != "uuid"}
                for node in graph_snapshot["nodes"]
            ]
            graph_snapshot["edges"] = [
                {
                    "rel_type": edge["rel_type"],
                    "source_name": next(
                        node["name"]
                        for node in _read_graph(brain_id)["nodes"]
                        if node["uuid"] == edge["source_uuid"]
                    ),
                    "target_name": next(
                        node["name"]
                        for node in _read_graph(brain_id)["nodes"]
                        if node["uuid"] == edge["target_uuid"]
                    ),
                }
                for edge in graph_snapshot["edges"]
            ]
            return graph_snapshot

        def cleanup():
            _drop_brain(brain_id)

        return publish, snapshot, cleanup

    def extract(unit):
        return unit

    try:
        matched, serial, concurrent = concurrent_replay_matches_serial(
            PARALLEL_UNITS, publish_factory, extract=extract
        )
        assert matched
        assert serial.graph["names"] == ["Acme", "Alice", "Paris"]
        assert concurrent.graph["names"] == ["Acme", "Alice", "Paris"]
        alice = [node for node in concurrent.graph["nodes"] if node["name"] == "Alice"]
        assert len(alice) == 1
        assert set(alice[0]["source_chunk_ids"]) == {"doc-a", "doc-b"}
    finally:
        for brain_id in brains:
            _drop_brain(brain_id)
