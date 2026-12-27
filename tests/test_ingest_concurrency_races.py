"""Concurrency races that must fail on v2.23.10 or prove the race is absent."""

from __future__ import annotations

import os
import uuid
from multiprocessing import get_context

import psycopg2
import pytest

from src.constants.embeddings import Vector
from src.core.saving.architect_batch import _ensure_endpoint_uuid
from src.core.saving.identity import stable_node_id
from src.lib.postgresql._naming import brain_db_name
from src.lib.postgresql._provisioning import connect_kwargs
from src.lib.postgresql.graph_store import PostgreSQLGraphStore
from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient


def _postgres_ready() -> bool:
    try:
        conn = psycopg2.connect(**connect_kwargs("postgres"))
    except Exception:
        return False
    conn.close()
    return True


pytestmark = pytest.mark.skipif(
    not _postgres_ready(),
    reason="Local PostgreSQL is required for concurrency race tests",
)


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


@pytest.fixture
def brain_id():
    value = "race" + uuid.uuid4().hex[:12]
    yield value
    _drop_brain(value)


def _node_row(brain_id: str, node_uuid: str) -> dict:
    conn = psycopg2.connect(**connect_kwargs(brain_db_name(brain_id)))
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT data FROM kg_nodes WHERE uuid = %s", (node_uuid,))
            row = cur.fetchone()
    finally:
        conn.close()
    assert row is not None
    return dict(row[0])


def _count_nodes_named(brain_id: str, name: str) -> int:
    conn = psycopg2.connect(**connect_kwargs(brain_db_name(brain_id)))
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM kg_nodes WHERE lower(data->>'name') = %s",
                (name.lower(),),
            )
            return int(cur.fetchone()[0])
    finally:
        conn.close()


def _writer(brain_id: str, chunk_id: str, barrier) -> None:
    store = PostgreSQLGraphStore()
    store.ensure_database(brain_id)
    store._load_brain(brain_id)
    barrier.wait(timeout=30)
    store.merge_node(
        brain_id,
        ["PERSON"],
        {"uuid": "alice", "name": "Alice"},
        {"uuid": "alice", "source_chunk_ids": [chunk_id]},
    )


def test_two_processes_keep_both_provenance_updates(brain_id):
    store = PostgreSQLGraphStore()
    store.ensure_database(brain_id)
    store.merge_node(
        brain_id,
        ["PERSON"],
        {"uuid": "alice", "name": "Alice"},
        {"uuid": "alice", "source_chunk_ids": ["c0"]},
    )

    ctx = get_context("spawn")
    barrier = ctx.Barrier(2)
    workers = [
        ctx.Process(target=_writer, args=(brain_id, "c1", barrier)),
        ctx.Process(target=_writer, args=(brain_id, "c2", barrier)),
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)
        assert worker.exitcode == 0

    kept = set(_node_row(brain_id, "alice").get("source_chunk_ids") or [])
    assert kept == {"c0", "c1", "c2"}


def test_batched_write_keeps_node_descriptions(brain_id):
    store = PostgreSQLGraphStore()
    store.ensure_database(brain_id)
    batch = getattr(store, "batch_writes", None)
    if batch is None:
        store.merge_node(
            brain_id,
            ["PERSON"],
            {"uuid": "bob", "name": "Bob"},
            {"uuid": "bob", "description": "keeps a description"},
        )
        store.merge_relationship(
            brain_id,
            ["PERSON"],
            "Bob",
            ["PERSON"],
            "Cara",
            "KNOWS",
            {"uuid": "rel-bob-cara"},
            subject_uuid="bob",
            object_uuid="cara",
        )
        assert _node_row(brain_id, "bob").get("description") == "keeps a description"
        return

    with batch(brain_id):
        store.merge_node(
            brain_id,
            ["PERSON"],
            {"uuid": "bob", "name": "Bob"},
            {"uuid": "bob", "description": "keeps a description"},
        )
        store.merge_relationship(
            brain_id,
            ["PERSON"],
            "Bob",
            ["PERSON"],
            "Cara",
            "KNOWS",
            {"uuid": "rel-bob-cara"},
            subject_uuid="bob",
            object_uuid="cara",
        )
    assert _node_row(brain_id, "bob").get("description") == "keeps a description"


class _Endpoint:
    def __init__(self, name: str, entity_type: str):
        self.name = name
        self.type = entity_type
        self.uuid = None


def _resolve_against_snapshot(store: PostgreSQLGraphStore, brain_id: str) -> str:
    endpoint = _Endpoint("Alice", "person")
    _ensure_endpoint_uuid(endpoint, scout_by_uuid={}, scout_by_key={})
    resolved = stable_node_id(endpoint.name, endpoint.type, supplied_uuid=endpoint.uuid)
    brain = store.get_brain(brain_id)
    for node_uuid, data in brain.graph.nodes(data=True):
        labels = [str(label).lower() for label in data.get("labels") or []]
        if str(data.get("name") or "").lower() == "alice" and "person" in labels:
            return node_uuid
    return resolved


def test_two_documents_introducing_alice_create_one_node(brain_id):
    from src.core.saving.ingest_publication import resolve_operations_at_publish
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    first = PostgreSQLGraphStore()
    second = PostgreSQLGraphStore()
    first.ensure_database(brain_id)
    second.ensure_database(brain_id)
    first_uuid = _resolve_against_snapshot(first, brain_id)
    second_uuid = _resolve_against_snapshot(second, brain_id)
    graph = NetworkXGraphClient()

    def publish(node_uuid, chunk_id):
        operations = resolve_operations_at_publish(
            brain_id,
            [{
                "adapter": "graph",
                "method": "add_nodes",
                "args": {
                    "nodes": [{
                        "uuid": node_uuid,
                        "name": "Alice",
                        "labels": ["PERSON"],
                        "properties": {"source_chunk_ids": [chunk_id]},
                    }],
                    "identification_params": None,
                    "metadata": None,
                },
            }],
            graph,
        )
        node = operations[0]["args"]["nodes"][0]
        graph.add_nodes(
            [__import__("src.constants.kg", fromlist=["Node"]).Node(
                uuid=node["uuid"],
                name=node["name"],
                labels=node["labels"],
                properties=node.get("properties") or {},
            )],
            brain_id,
        )

    publish(first_uuid, "doc-a")
    publish(second_uuid, "doc-b")
    assert _count_nodes_named(brain_id, "Alice") == 1
    rows = []
    conn = psycopg2.connect(**connect_kwargs(brain_db_name(brain_id)))
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT data FROM kg_nodes WHERE lower(data->>'name') = 'alice'")
            rows = [dict(row[0]) for row in cur.fetchall()]
    finally:
        conn.close()
    provenance = set()
    for row in rows:
        provenance.update(row.get("source_chunk_ids") or [])
    assert provenance == {"doc-a", "doc-b"}


def test_redelivered_relationship_vector_does_not_duplicate(brain_id):
    from src.adapters.embeddings import VectorStoreAdapter

    store = PostgreSQLVectorStoreClient()
    vectors = VectorStoreAdapter()
    vectors.add_client(store)
    relationship_uuid = "rel-alice-bob"
    embeddings = [0.1, 0.2, 0.3]

    def write_once() -> None:
        vector = Vector(
            id=str(uuid.uuid4()),
            embeddings=embeddings,
            metadata={"uuid": relationship_uuid, "predicate": "KNOWS"},
        )
        vectors.add_vectors([vector], store="relationships", brain_id=brain_id)

    write_once()
    write_once()

    conn = psycopg2.connect(**connect_kwargs(brain_db_name(brain_id)))
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM vectors_relationships WHERE metadata->>'uuid' = %s",
                (relationship_uuid,),
            )
            count = int(cur.fetchone()[0])
    finally:
        conn.close()
    assert count == 1


def test_replaying_a_published_unit_keeps_counts(brain_id):
    from src.core.saving.ingest_publication import (
        assign_publication_ids,
        replay_graph_operation,
        replay_vector_operation,
    )
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    graph = NetworkXGraphClient()
    vectors = PostgreSQLVectorStoreClient()
    operations = assign_publication_ids(
        "publish:unit-1",
        [
            {
                "adapter": "graph",
                "method": "add_nodes",
                "args": {
                    "nodes": [
                        {
                            "uuid": "alice",
                            "name": "Alice",
                            "labels": ["PERSON"],
                            "properties": {},
                        },
                        {
                            "uuid": "bob",
                            "name": "Bob",
                            "labels": ["PERSON"],
                            "properties": {},
                        },
                    ],
                    "identification_params": None,
                    "metadata": None,
                },
            },
            {
                "adapter": "graph",
                "method": "add_relationship",
                "args": {
                    "subject": {
                        "uuid": "alice",
                        "name": "Alice",
                        "labels": ["PERSON"],
                    },
                    "predicate": {
                        "uuid": "rel-alice-bob",
                        "name": "KNOWS",
                        "description": "Alice knows Bob",
                    },
                    "to_object": {
                        "uuid": "bob",
                        "name": "Bob",
                        "labels": ["PERSON"],
                    },
                },
            },
            {
                "adapter": "vector",
                "method": "add_vectors",
                "args": {
                    "store": "relationships",
                    "vectors": [{
                        "id": "random-before-publish",
                        "embeddings": [0.1, 0.2, 0.3],
                        "metadata": {"uuid": "rel-alice-bob"},
                    }],
                },
            },
        ],
    )

    def replay():
        for operation in operations:
            if operation["adapter"] == "graph":
                replay_graph_operation(graph, brain_id, operation)
            else:
                replay_vector_operation(vectors, brain_id, operation)

    replay()
    replay()

    conn = psycopg2.connect(**connect_kwargs(brain_db_name(brain_id)))
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM kg_nodes")
            nodes = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM kg_relationships")
            edges = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM vectors_relationships")
            stored_vectors = int(cur.fetchone()[0])
    finally:
        conn.close()
    assert nodes == 2
    assert edges == 1
    assert stored_vectors == 1
    assert operations[2]["args"]["vectors"][0]["id"] != "random-before-publish"
