"""Opt-in synthetic merge against a new, loopback-only PostgreSQL/pgvector.

Run with BRAIN_MERGE_TEST_POSTGRES=1. No externally supplied connection URI
is accepted. The child process gets its own configuration and fake embedder.
"""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.mark.skipif(
    os.getenv("BRAIN_MERGE_TEST_POSTGRES") != "1", reason="local PostgreSQL binaries required"
)
def test_disposable_postgres_merge():
    pg = Path(subprocess.check_output(["pg_config", "--bindir"], text=True).strip())
    share = Path(subprocess.check_output(["pg_config", "--sharedir"], text=True).strip())
    assert (share / "extension/vector.control").is_file()
    root = Path(
        subprocess.check_output(["mktemp", "-d", "/tmp/brain-merge.XXXXXXXX"], text=True).strip()
    ).resolve()
    db = root / "data"
    env = {"HOME": str(root), "PATH": f"{pg}:/usr/bin:/bin", "LC_ALL": "C", "TMPDIR": str(root)}
    try:
        secret = secrets.token_hex(24)
        password = root / "pw"
        password.write_text(secret + "\n")
        subprocess.run(
            [
                pg / "initdb",
                "-D",
                db,
                "-U",
                "merge_fixture",
                "--auth-local=trust",
                "--auth-host=scram-sha-256",
                "--pwfile",
                password,
                "--no-locale",
                "--encoding=UTF8",
                "--no-sync",
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        password.unlink()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        subprocess.run(
            [
                pg / "pg_ctl",
                "-D",
                db,
                "-l",
                root / "postgres.log",
                "-o",
                f"-h 127.0.0.1 -p {port} -k {root} -c shared_buffers=12MB -c max_connections=24",
                "-w",
                "start",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), str(db), str(port)],
            cwd=root,
            env={
                **env,
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "POSTGRES_HOST": "127.0.0.1",
                "POSTGRES_PORT": str(port),
                "POSTGRES_USERNAME": "merge_fixture",
                "POSTGRES_PASSWORD": secret,
                "POSTGRES_DATABASE": "postgres",
                "BACKUPS_DIR": str(root / "backups"),
                "GRAPH_DB": "networkx",
                "DATA_DB": "postgresql",
                "VECTOR_DB": "postgresql",
                "REDIS_HOST": "127.0.0.1",
                "REDIS_PORT": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "PYTHON_DOTENV_DISABLED": "1",
            },
            check=True,
            timeout=120,
        )
    finally:
        if (db / "postmaster.pid").exists():
            subprocess.run(
                [pg / "pg_ctl", "-D", db, "-m", "immediate", "-w", "stop"], env=env, check=True
            )
        shutil.rmtree(root)


def _run_isolated(db, port):
    import conftest  # noqa: F401 - isolated synthetic test configuration
    import psycopg2

    with patch("dotenv.load_dotenv", return_value=False):
        from src.config import config
    cfg = config.postgresql
    assert (cfg.host, cfg.port, cfg.username) == ("127.0.0.1", port, "merge_fixture")
    assert cfg.database == cfg.maintenance_database == cfg.system_database == "postgres"
    assert db.parent == Path.cwd() and db.parent.name.startswith("brain-merge.")
    with (
        psycopg2.connect(
            host=cfg.host,
            port=cfg.port,
            user=cfg.username,
            password=cfg.password,
            dbname="postgres",
        ) as connection,
        connection.cursor() as cur,
    ):
        cur.execute(
            "SELECT current_setting('data_directory'), inet_server_addr(), inet_server_port()"
        )
        path, address, actual = cur.fetchone()
        assert (Path(path).resolve(), address, actual) == (db, cfg.host, port)
    from src.adapters.data import DataAdapter
    from src.adapters.embeddings import VectorStoreAdapter
    from src.adapters.graph import GraphAdapter
    from src.constants.data import TextChunk
    from src.constants.embeddings import Vector
    from src.constants.kg import Node, Predicate
    from src.core.saving.validity import (
        is_valid_at,
        parse_instant,
        predicate_is_valid_at,
    )
    from src.lib.postgresql.data import PostgreSQLDataClient
    from src.lib.postgresql.networkx_client import NetworkXGraphClient
    from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient
    from src.services.brain_lifecycle import BrainLifecycleService
    from src.services.brain_merge.service import BrainMergeService

    data, graph, vectors = DataAdapter(), GraphAdapter(), VectorStoreAdapter()
    data.add_client(PostgreSQLDataClient())
    graph.add_client(NetworkXGraphClient())
    vectors.add_client(PostgreSQLVectorStoreClient())
    cache = SimpleNamespace(
        client=None, clear_brain_data=lambda _: None, clear_brain_registry_cache=lambda _: None
    )
    lifecycle = BrainLifecycleService(
        data_client=data.data,
        graph_client=graph.graph,
        vector_client=vectors.vector_store,
        cache_client=cache,
    )
    service = BrainMergeService(
        data=data,
        graph=graph,
        vectors=vectors,
        lifecycle=lifecycle,
        cache=None,
        embed_texts=lambda texts: [[1.0, 0.0, 0.0] for _ in texts],
        page_size=2,
    )
    for side, industry, location, orgs in [
        ("alpha", "Retail", "Paris", ["Acme"]),
        ("beta", "Food", "London", ["Northstar", "Evening"]),
    ]:
        data.create_brain(side)
        chunk = TextChunk(id="shared", text=f"Evidence from {side}")
        data.save_text_chunk(chunk, side)
        person = Node(
            name="Maya",
            labels=["PERSON"],
            properties={
                "industry": industry,
                "location": location,
                "source_chunk_ids": [chunk.id],
            },
        )
        targets = [Node(name=name, labels=["ORG"]) for name in orgs]
        graph.add_nodes([person, *targets], side)
        for target in targets:
            graph.add_relationship(
                person,
                Predicate(
                    name="WORKS_AT",
                    description="works here",
                    properties={
                        "source_chunk_ids": [chunk.id],
                        "valid_at": "2023-01-01",
                    },
                ),
                target,
                side,
            )
        for store, key in [("nodes", person.uuid), ("data", chunk.id)]:
            vectors.add_vectors(
                [
                    Vector(
                        id=key,
                        embeddings=[1.0, 0.0, 0.0],
                        metadata={"uuid": key, "resource_id": key},
                    )
                ],
                store,
                side,
            )
    before = [service.source(key) for key in ("alpha", "beta")]
    preview = service.preview("alpha", "beta")
    assert not data.get_brain("joined")
    industry = next(c for c in preview["differences"] if c["field"] == "industry")
    args = {"output_brain_id": "joined", "operation_id": "pgoperation"}
    report = service.execute(
        brain_a="alpha",
        brain_b="beta",
        preferred="b",
        revision=preview["revision"],
        decisions={industry["id"]: industry["candidates"][0]["id"]},
        **args,
    )
    assert service.status("pgoperation")["result"] == report
    assert report["nodes_out"] == 4 and report["relationships_out"] == 3
    assert len(report["flags"]) == 1
    flag = report["flags"][0]
    assert len(flag["candidates"]) == 3
    nodes = graph.page_nodes("joined", limit=20, offset=0)
    maya = next(n for n in nodes if n.name == "Maya")
    assert maya.properties["industry"] == "Retail" and maya.properties["location"] == "London"
    assert {c.text for c in data.page_text_chunks("joined", limit=20, offset=0)} == {
        "Evidence from alpha",
        "Evidence from beta",
    }

    def current():
        edges = graph.page_relationships("joined", limit=20, offset=0)
        live = {r["uuid"] for r in edges if is_valid_at(r["properties"], None)}
        graph.graph._store.invalidate_brain("joined")
        neighbors = graph.get_neighbors([maya.uuid], brain_id="joined")[maya.uuid]
        assert {pred.uuid for pred, _ in neighbors if predicate_is_valid_at(pred, None)} == live
        return live

    all_edges = {c["relationship_id"] for c in flag["candidates"]}
    assert current() == all_edges
    keep = flag["candidates"][0]
    with patch("src.core.intent.lock._redis_lock", return_value=None):
        target = {**args, "difference_id": flag["id"]}
        decision = service.review(
            **target, choice=keep["id"], review_revision=flag["review_revision"]
        )
        assert current() == {keep["relationship_id"]}
        for edge in graph.page_relationships("joined", limit=20, offset=0):
            assert is_valid_at(edge["properties"], parse_instant("2024-01-01"))
        service.review(**target, choice="restore", review_revision=decision["review_revision"])
        assert current() == all_edges
    assert before == [service.source(key) for key in ("alpha", "beta")]
    chunks = data.page_text_chunks("joined", limit=20, offset=0)
    stored = vectors.all_vectors("data", "joined", 2)
    assert len(stored) == 2
    assert {v.metadata["resource_id"] for v in stored} == {item.id for item in chunks}
    assert set(maya.properties["source_chunk_ids"]) == {item.id for item in chunks}


if __name__ == "__main__":
    _run_isolated(Path(sys.argv[1]), int(sys.argv[2]))
