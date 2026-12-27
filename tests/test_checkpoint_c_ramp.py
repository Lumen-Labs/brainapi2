import os
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg2
import pytest

from src.core.saving.ingest_replay import snapshot_graph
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
    reason="Local PostgreSQL is required for the concurrency ramp",
)


def _drop(brain_id: str) -> None:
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


def _snapshot(brain_id: str) -> dict:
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


def _write_units(brain_id: str, slots: int) -> dict:
    store = PostgreSQLGraphStore()
    store.ensure_database(brain_id)

    def write(index: int) -> None:
        with store.batch_writes(brain_id):
            store.merge_node(
                brain_id,
                ["PERSON"],
                {"uuid": "alice", "name": "Alice"},
                {
                    "uuid": "alice",
                    "name": "Alice",
                    "source_chunk_ids": [f"doc-{index}"],
                },
            )
            store.merge_node(
                brain_id,
                ["ORG"],
                {"uuid": f"org-{index}", "name": f"Org {index}"},
                {"uuid": f"org-{index}", "name": f"Org {index}"},
            )
            store.merge_relationship(
                brain_id,
                ["PERSON"],
                "Alice",
                ["ORG"],
                f"Org {index}",
                "WORKS_AT",
                {"uuid": f"rel-{index}"},
                subject_uuid="alice",
                object_uuid=f"org-{index}",
            )

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(write, range(8)))
    elapsed = time.perf_counter() - started
    graph = _snapshot(brain_id)
    graph["elapsed"] = elapsed
    return graph


@pytest.mark.parametrize("slots", [1, 2, 4, 8])
def test_local_ramp_keeps_graph_parity(slots):
    if os.getenv("INGEST_CONCURRENCY_RAMP") == "0":
        pytest.skip("concurrency ramp disabled")
    serial_id = f"ramp-serial-{slots}"
    concurrent_id = f"ramp-conc-{slots}"
    try:
        serial = _write_units(serial_id, 1)
        concurrent = _write_units(concurrent_id, slots)
        serial_names = sorted(node["name"] for node in serial["nodes"])
        concurrent_names = sorted(node["name"] for node in concurrent["nodes"])
        assert serial_names == concurrent_names
        assert len(serial["edges"]) == len(concurrent["edges"]) == 8
        alice = [node for node in concurrent["nodes"] if node["name"] == "Alice"]
        assert len(alice) == 1
        assert set(alice[0]["source_chunk_ids"]) == {f"doc-{index}" for index in range(8)}
        print(
            f"ramp slots={slots} serial_s={serial['elapsed']:.3f} "
            f"concurrent_s={concurrent['elapsed']:.3f}"
        )
    finally:
        _drop(serial_id)
        _drop(concurrent_id)
