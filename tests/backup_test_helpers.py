from __future__ import annotations

import os
import uuid
from datetime import datetime

import numpy as np
import psycopg2
import pytest

from src.config import config
from src.constants.conflicts import ConflictEntity, FactConflict
from src.constants.data import Observation, StructuredData, TextChunk
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector


def postgres_available() -> bool:
    if os.getenv("BACKUP_TEST_POSTGRES") != "1":
        return False
    try:
        psycopg2.connect(
            host=config.postgresql.host,
            port=config.postgresql.port,
            user=config.postgresql.username,
            password=config.postgresql.password,
            dbname="postgres",
            connect_timeout=2,
        ).close()
    except psycopg2.OperationalError:
        return False
    return True


requires_postgres = pytest.mark.skipif(
    not postgres_available(),
    reason="set BACKUP_TEST_POSTGRES=1 and point POSTGRES_* at a disposable pgvector server",
)


def new_brain_name(prefix: str = "bak") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def clients():
    from src.lib.postgresql.data import get_postgresql_data_client
    from src.lib.postgresql.graph_store import PostgreSQLGraphStore
    from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient

    return get_postgresql_data_client(), PostgreSQLGraphStore(), PostgreSQLVectorStoreClient()


def execute(brain: str, statement: str, parameters=None):
    from src.lib.postgresql.backup_reader import connect_brain

    connection = connect_brain(brain)
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute(statement, parameters)
            return cursor.fetchall() if cursor.description else None
    finally:
        connection.close()


def dump_tables(brain: str) -> dict:
    from src.lib.postgresql.backup_reader import TABLE_COLUMNS

    present = {row[0] for row in execute(brain, "SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    result = {}
    for table, columns in TABLE_COLUMNS.items():
        if table not in present:
            continue
        names = ", ".join(f"{name}::text" for name in sorted(columns))
        rows = sorted(execute(brain, f"SELECT {names} FROM {table}"), key=repr)
        if rows:
            result[table] = rows
    return result


def seed_brain(brain: str, *, passages: int = 3, seed: int = 1) -> None:
    data, graph, vectors = clients()
    rng = np.random.default_rng(seed)

    def vector(store, identity, metadata):
        size = EMBEDDING_STORES_SIZES[store]
        embedding = rng.normal(size=size).astype("<f4").tolist()
        return vectors.add_vectors(
            [Vector(id=identity, embeddings=embedding, metadata=metadata)], store, brain
        )[0]

    data.create_brain(brain)
    data.update_brain_settings(brain, conflict_detect="scan")
    for i in range(passages):
        chunk = TextChunk(
            id=f"chunk-{seed}-{i}",
            text=f"Ada visited town number {i} — café ☕",
            metadata={"position": i, "ratio": 0.1, "whole": 1.0, "big": 2**60},
            inserted_at=datetime(2026, 1, 1 + i % 28, 12, 0, 0, 123456),
        )
        data.save_text_chunk(chunk, brain)
        vector("data", f"vec-{seed}-{i}", {"resource_id": chunk.id})
    data.save_observations(
        [Observation(id="obs-1", text="Ada travels", resource_id=f"chunk-{seed}-0", metadata={"labels": ["TRIP"]})],
        brain,
    )
    data.save_structured_data(
        StructuredData(id="doc-1", data={"rows": [1, 2.5, None]}, types=["table", "csv"], metadata={}), brain
    )
    data.save_conflict(
        FactConflict(
            id="conflict-1",
            pair_key="visit|other",
            claim_key="ada|VISITED",
            status="resolved",
            disagreement_type="value_mismatch",
            subject=ConflictEntity(uuid="ada", name="Ada"),
            predicate="VISITED",
            sides=[],
        ),
        brain,
    )
    ada = vector("nodes", "vector-ada", {"uuid": "ada", "name": "Ada", "labels": ["PERSON", "AUTHOR"]})
    town = vector("nodes", "vector-town", {"uuid": "town", "name": "Town", "labels": ["PLACE"]})
    visit = vector(
        "relationships", "vector-visit", {"uuid": "visit", "node_ids": ["ada", "town"], "predicate": "VISITED"}
    )
    vector("triplets", "vector-triplet", {"node_ids": ["ada", "town"], "predicate": "VISITED"})
    graph.merge_node(
        brain,
        ["PERSON", "AUTHOR"],
        {"uuid": "ada", "name": "Ada"},
        {"uuid": "ada", "v_id": ada, "description": "A mathematician", "metadata": None},
    )
    graph.merge_node(
        brain,
        ["PLACE"],
        {"uuid": "town", "name": "Town"},
        {"uuid": "town", "v_id": str(town), "description": "A small place"},
    )
    graph.merge_relationship(
        brain,
        ["PERSON", "AUTHOR"],
        "Ada",
        ["PLACE"],
        "Town",
        "VISITED",
        {"uuid": "visit", "v_id": visit, "properties": {"v_id": ada, "note": "nested"}},
        subject_uuid="ada",
        object_uuid="town",
    )
