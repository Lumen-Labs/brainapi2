from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor

import psycopg2
import pytest

from src.adapters.embeddings import EmbeddingsAdapter
from src.constants.embeddings import Vector
from src.core.saving.ingest_replay import concurrent_replay_matches_serial
from src.lib.postgresql._naming import brain_db_name
from src.lib.postgresql._provisioning import connect_kwargs
from src.lib.postgresql.graph_store import PostgreSQLGraphStore
from src.lib.postgresql.networkx_client import NetworkXGraphClient
from test_ingest_replay_harness import PARALLEL_UNITS, _drop_brain, _read_graph


def _postgres_ready() -> bool:
    try:
        conn = psycopg2.connect(**connect_kwargs("postgres"))
    except Exception:
        return False
    conn.close()
    return True


pytestmark = pytest.mark.skipif(
    not _postgres_ready(),
    reason="Local PostgreSQL is required for bulk ingest tests",
)


class _EmbedClient:
    def __init__(self):
        self.single_calls = 0
        self.batch_calls = 0

    def embed_text(self, text):
        self.single_calls += 1
        return [float(len(text)), 0.2, 0.3]

    def embed_texts(self, texts):
        self.batch_calls += 1
        return [[float(len(text)), 0.2, 0.3] for text in texts]


def test_concurrent_embed_text_uses_one_batch_call():
    client = _EmbedClient()
    adapter = EmbeddingsAdapter()
    adapter.add_client(client)
    texts = ["Alice", "Acme", "Paris", "Alice"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        vectors = list(pool.map(adapter.embed_text, texts))
    assert client.batch_calls == 1
    assert client.single_calls == 0
    assert [vector.embeddings[0] for vector in vectors] == [5.0, 4.0, 5.0, 5.0]


def test_batched_relationship_writes_do_not_grow_round_trips():
    brain_id = "bulk" + uuid.uuid4().hex[:10]
    store = PostgreSQLGraphStore()
    store.ensure_database(brain_id)
    graph = NetworkXGraphClient()
    try:
        def write(count, batched):
            store.write_round_trips = 0
            context = store.batch_writes(brain_id) if batched else _null()
            with context:
                for index in range(count):
                    store.merge_node(
                        brain_id,
                        ["PERSON"],
                        {"uuid": f"n{index}", "name": f"N{index}"},
                        {"uuid": f"n{index}", "name": f"N{index}"},
                    )
                    store.merge_relationship(
                        brain_id,
                        ["PERSON"],
                        f"N{index}",
                        ["PERSON"],
                        "N0",
                        "KNOWS",
                        {"uuid": f"r{index}"},
                        subject_uuid=f"n{index}",
                        object_uuid="n0",
                    )
            return store.write_round_trips

        one = write(1, True)
        many = write(8, True)
        assert one == 1
        assert many == 1
        store.prefetch_unit(brain_id, ["n0"])
        assert graph.prefetch_unit(brain_id, ["n0"]) is None
    finally:
        _drop_brain(brain_id)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_bulk_publish_path_keeps_checkpoint_a_parity():
    from src.constants.kg import Node, Predicate
    from src.core.saving.ingest_publication import resolve_operations_at_publish

    brains = []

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
            resolved = resolve_operations_at_publish(brain_id, operations, graph)
            graph.prefetch_unit(brain_id, [node["uuid"] for op in resolved if op["method"] == "add_nodes" for node in op["args"]["nodes"]])
            with graph.batch_writes(brain_id):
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
            report.add("write", 0.0)

        def snapshot():
            graph_snapshot = _read_graph(brain_id)
            graph_snapshot["names"] = sorted(node["name"] for node in graph_snapshot["nodes"])
            graph_snapshot["nodes"] = [
                {key: value for key, value in node.items() if key != "uuid"}
                for node in graph_snapshot["nodes"]
            ]
            return graph_snapshot

        return publish, snapshot, lambda: _drop_brain(brain_id)

    try:
        matched, serial, concurrent = concurrent_replay_matches_serial(
            PARALLEL_UNITS, publish_factory
        )
        assert matched
        assert serial.graph["names"] == concurrent.graph["names"] == ["Acme", "Alice", "Paris"]
    finally:
        for brain_id in brains:
            _drop_brain(brain_id)
