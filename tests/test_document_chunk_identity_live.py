# pylint: disable=missing-module-docstring,missing-class-docstring
# pylint: disable=missing-function-docstring,import-outside-toplevel
# pylint: disable=protected-access,wrong-import-position,unused-argument
# pylint: disable=too-many-arguments,too-many-positional-arguments,duplicate-code
# pylint: disable=invalid-name
import os
import sys
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

ENV_DEFAULTS = {
    "BRAINPAT_TOKEN": "test-token",
    "MODELS_MODE": "local",
    "EMBEDDINGS_LOCAL_MODEL": "local-model",
    "EMBEDDINGS_SMALL_MODEL": "small-model",
    "EMBEDDING_NODES_DIMENSION": "3",
    "EMBEDDING_TRIPLETS_DIMENSION": "3",
    "EMBEDDING_OBSERVATIONS_DIMENSION": "3",
    "EMBEDDING_DATA_DIMENSION": "3",
    "EMBEDDING_RELATIONSHIPS_DIMENSION": "3",
    "REDIS_HOST": "localhost",
    "REDIS_PORT": "6379",
    "NEO4J_HOST": "localhost",
    "NEO4J_PORT": "7687",
    "NEO4J_USERNAME": "neo4j",
    "NEO4J_PASSWORD": "pipeline-test-only",
    "MILVUS_HOST": "localhost",
    "MILVUS_PORT": "19530",
    "MONGO_CONNECTION_STRING": "mongodb://localhost:27017",
    "CELERY_WORKER_CONCURRENCY": "1",
    "OLLAMA_HOST": "localhost",
    "OLLAMA_PORT": "11434",
    "OLLAMA_LLM_SMALL_MODEL": "small",
    "OLLAMA_LLM_LARGE_MODEL": "large",
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USERNAME": "postgres",
    "POSTGRES_PASSWORD": "pipeline-test-only",
    "POSTGRES_DATABASE": "brainapi",
    "POSTGRES_SYSTEM_DATABASE": "brainapi",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.adapters.data import DataAdapter
from src.constants.data import TextChunk
from src.constants.embeddings import Vector
from src.core.search.context_passages import collect_neighbor_hits


def _long_document(anchor: str, neighbor: str) -> str:
    parts = [
        "# Alpha definitions",
        "",
        f"{anchor} unique pilot medical certificate rules live here.",
    ]
    for index in range(28):
        parts.append(
            "Continuation paragraph "
            f"{index} keeps the same definitions section going with extra "
            "wording about equipment and property."
        )
    parts.extend(
        [
            "",
            f"{neighbor} continuation of definitions without a new heading yet "
            "still more equipment text.",
        ]
    )
    for index in range(8):
        parts.append(
            "More continuation "
            f"{index} stays on the definitions topic with additional "
            "explanatory sentences for retrieval."
        )
    return "\n".join(parts)


def _postgres_ready() -> bool:
    try:
        import psycopg2

        conn = psycopg2.connect(
            host=os.environ.get("POSTGRES_HOST", "localhost"),
            port=os.environ.get("POSTGRES_PORT", "5432"),
            user=os.environ.get("POSTGRES_USERNAME", "postgres"),
            password=os.environ.get("POSTGRES_PASSWORD", "pipeline-test-only"),
            dbname="postgres",
            connect_timeout=2,
        )
        conn.close()
        return True
    except (OSError, ImportError, psycopg2.Error):
        return False


def _mongo_ready() -> bool:
    try:
        from pymongo import MongoClient
        from pymongo.errors import PyMongoError

        client = MongoClient(
            os.environ.get("MONGO_CONNECTION_STRING", "mongodb://localhost:27017"),
            serverSelectionTimeoutMS=2000,
        )
        client.admin.command("ping")
        client.close()
        return True
    except (OSError, ImportError, PyMongoError):
        return False


class _MongoChunkClient:
    def __init__(self, client):
        self._client = client

    def __getattr__(self, name):
        return getattr(self._client, name)

    def search_bm25(self, text, brain_id="default", limit=10, **_kwargs):
        return []


def _adapter_for(kind: str) -> DataAdapter:
    adapter = DataAdapter()
    if kind == "postgres":
        from src.config import config
        from src.lib.postgresql.data import PostgreSQLDataClient

        config.postgresql.host = os.environ.get("POSTGRES_HOST", "localhost")
        config.postgresql.port = int(os.environ.get("POSTGRES_PORT", "5432"))
        config.postgresql.username = os.environ.get("POSTGRES_USERNAME", "postgres")
        config.postgresql.password = os.environ.get(
            "POSTGRES_PASSWORD", "pipeline-test-only"
        )
        config.postgresql.system_database = os.environ.get(
            "POSTGRES_SYSTEM_DATABASE", "brainapi"
        )
        config.postgresql.database = config.postgresql.system_database
        adapter.add_client(PostgreSQLDataClient())
        return adapter
    from src.lib.mongo.client import MongoClient

    adapter.add_client(_MongoChunkClient(MongoClient()))
    return adapter


def _live_chunks(adapter, brain_id):
    chunks, _total = adapter.get_text_chunks(brain_id=brain_id, limit=200, order="asc")
    return [
        chunk
        for chunk in chunks
        if not (chunk.metadata or {}).get("superseded_at")
    ]


def _ingest(adapter, brain_id, text, source_id, extra_meta=None):
    from src.workers.tasks import ingestion as ingestion_mod

    request = MagicMock()
    request.id = f"task-{source_id}-{uuid4().hex[:8]}"
    meta = {"source_id": source_id}
    if extra_meta:
        meta.update(extra_meta)
    args = {
        "data": {"data_type": "text", "text_data": text},
        "brain_id": brain_id,
        "skip_enrichment": True,
        "meta_keys": meta,
    }
    embeddings = MagicMock()
    embeddings.embed_text.return_value = Vector(
        id="v1", embeddings=[0.1, 0.2, 0.3], metadata={}
    )
    vectors = MagicMock()
    vectors.add_vectors.return_value = ["v1"]
    with (
        patch.object(ingestion_mod, "data_adapter", adapter),
        patch.object(ingestion_mod, "embeddings_adapter", embeddings),
        patch.object(ingestion_mod, "vector_store_adapter", vectors),
        patch.object(ingestion_mod, "cache_adapter"),
        patch.object(ingestion_mod, "set_ingestion_task_status"),
        patch.object(ingestion_mod.config, "pipeline_mode", "accurate"),
    ):
        return ingestion_mod.ingest_data.run.__func__(
            type("Bound", (), {"request": request})(),
            args,
        )


def _retrieve(adapter, brain_id, query, hit_token):
    from src.services.api.controllers import retrieve as retrieve_mod

    hit = next(
        chunk for chunk in _live_chunks(adapter, brain_id) if hit_token in (chunk.text or "")
    )
    embeddings = MagicMock()
    embeddings.embed_text.return_value = Vector(
        id="q", embeddings=[0.1, 0.2, 0.3], metadata={}
    )
    vector_search = MagicMock()
    vector_search.search_data.return_value = [
        Vector(
            id="d",
            metadata={"resource_id": hit.id},
            distance=0.2,
        )
    ]
    with (
        patch.object(retrieve_mod, "embeddings_adapter", embeddings),
        patch.object(retrieve_mod, "vector_search", vector_search),
        patch.object(retrieve_mod, "data_adapter", adapter),
        patch.object(retrieve_mod.config, "search_enabled", True),
        patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
    ):
        hits = retrieve_mod._retrieve_passages(query, brain_id, limit=8)
    from src.core.saving.source_passages import screen_passage_hits

    return screen_passage_hits(
        adapter,
        brain_id,
        hits,
        include_history=False,
    )


def _drop_postgres_brain(brain_id: str) -> None:
    import psycopg2
    from psycopg2 import sql

    from src.lib.postgresql._naming import brain_db_name

    dbname = brain_db_name(brain_id)
    conn = psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
        user=os.environ.get("POSTGRES_USERNAME", "postgres"),
        password=os.environ.get("POSTGRES_PASSWORD", "pipeline-test-only"),
        dbname="postgres",
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (dbname,),
        )
        cur.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(dbname)))
    conn.close()


def _drop_mongo_brain(brain_id: str) -> None:
    from pymongo import MongoClient

    client = MongoClient(
        os.environ.get("MONGO_CONNECTION_STRING", "mongodb://localhost:27017"),
        serverSelectionTimeoutMS=2000,
    )
    client.drop_database(brain_id)
    client.close()


class _LiveStoreMixin:
    kind = ""

    def setUp(self):
        self.brain_id = f"chunklive{uuid4().hex[:12]}"
        self.adapter = _adapter_for(self.kind)

    def tearDown(self):
        if self.kind == "postgres":
            _drop_postgres_brain(self.brain_id)
        else:
            _drop_mongo_brain(self.brain_id)

    def test_ingest_splits_document_and_retrieve_returns_neighbor(self):
        text = _long_document("ANCHORTOKEN", "NEIGHBORTOKEN")
        _ingest(self.adapter, self.brain_id, text, "handbook")
        live = _live_chunks(self.adapter, self.brain_id)
        self.assertGreaterEqual(len(live), 2)
        indexes = sorted(int(chunk.metadata["chunk_index"]) for chunk in live)
        self.assertEqual(indexes, list(range(len(live))))
        for chunk in live:
            self.assertEqual(chunk.metadata["source_key"], "handbook")
            self.assertEqual(chunk.metadata["document_key"], "handbook")
        hits = _retrieve(
            self.adapter, self.brain_id, "ANCHORTOKEN medical certificate", "ANCHORTOKEN"
        )
        bodies = " ".join(item[2] for item in hits)
        ids = [item[0] for item in hits]
        self.assertIn("NEIGHBORTOKEN", bodies)
        anchor_id = next(chunk.id for chunk in live if "ANCHORTOKEN" in chunk.text)
        neighbor_id = next(chunk.id for chunk in live if "NEIGHBORTOKEN" in chunk.text)
        self.assertIn(neighbor_id, ids)
        self.assertEqual(ids[ids.index(anchor_id) + 1], neighbor_id)
        self.assertTrue(set(ids).issubset({chunk.id for chunk in live}))

    def test_reingest_replaces_previous_revision_chunks(self):
        first = _long_document("ANCHORTOKEN", "NEIGHBORTOKEN")
        second = _long_document("REVISEDANCHOR", "REVISEDNEIGHBOR")
        _ingest(self.adapter, self.brain_id, first, "handbook")
        first_ids = {chunk.id for chunk in _live_chunks(self.adapter, self.brain_id)}
        self.assertGreaterEqual(len(first_ids), 2)
        _ingest(self.adapter, self.brain_id, second, "handbook")
        live = _live_chunks(self.adapter, self.brain_id)
        live_ids = {chunk.id for chunk in live}
        self.assertTrue(first_ids.isdisjoint(live_ids))
        self.assertGreaterEqual(len(live), 2)
        self.assertTrue(any("REVISEDANCHOR" in chunk.text for chunk in live))
        self.assertFalse(any("ANCHORTOKEN" in chunk.text for chunk in live))
        hits = _retrieve(
            self.adapter,
            self.brain_id,
            "REVISEDANCHOR medical certificate",
            "REVISEDANCHOR",
        )
        bodies = " ".join(item[2] for item in hits)
        ids = [item[0] for item in hits]
        self.assertIn("REVISEDNEIGHBOR", bodies)
        anchor_id = next(chunk.id for chunk in live if "REVISEDANCHOR" in chunk.text)
        neighbor_id = next(
            chunk.id for chunk in live if "REVISEDNEIGHBOR" in chunk.text
        )
        self.assertEqual(ids[ids.index(anchor_id) + 1], neighbor_id)
        self.assertTrue(set(ids).issubset(live_ids))
        self.assertFalse(any("ANCHORTOKEN" in (item[2] or "") for item in hits))

    def test_legacy_chunks_without_identity_still_read(self):
        older = TextChunk(
            id="legacy-old",
            text="legacy first copy ANCHORTOKEN",
            metadata={"source_key": "legacy-src"},
        )
        newer = TextChunk(
            id="legacy-new",
            text="legacy second copy ANCHORTOKEN",
            metadata={"source_key": "legacy-src"},
        )
        self.adapter.save_text_chunk(older, self.brain_id)
        self.adapter.save_text_chunk(newer, self.brain_id)
        chunks, total = self.adapter.get_text_chunks(
            brain_id=self.brain_id, limit=10, metadata_eq={"source_key": "legacy-src"}
        )
        self.assertEqual(total, 2)
        self.assertEqual({chunk.id for chunk in chunks}, {"legacy-old", "legacy-new"})
        added = collect_neighbor_hits(
            self.adapter,
            self.brain_id,
            ["legacy-new"],
            texts_by_id={"legacy-new": newer.text},
            metadata_by_id={"legacy-new": newer.metadata},
            scores={"legacy-new": 0.8},
        )
        self.assertEqual(added, [])


@unittest.skipUnless(_postgres_ready(), "postgres not available")
class PostgresDocumentChunkIdentityLiveTests(_LiveStoreMixin, unittest.TestCase):
    kind = "postgres"

    def test_startup_schema_adds_indexes_over_legacy_chunks(self):
        import psycopg2
        from psycopg2.extras import Json, RealDictCursor

        from src.lib.postgresql._naming import brain_db_name
        from src.lib.postgresql._provisioning import ensure_brain_database

        ensure_brain_database(self.brain_id)
        dbname = brain_db_name(self.brain_id)
        conn = psycopg2.connect(
            host=os.environ.get("POSTGRES_HOST", "localhost"),
            port=os.environ.get("POSTGRES_PORT", "5432"),
            user=os.environ.get("POSTGRES_USERNAME", "postgres"),
            password=os.environ.get("POSTGRES_PASSWORD", "pipeline-test-only"),
            dbname=dbname,
        )
        conn.autocommit = True
        older = TextChunk(
            id="legacy-pg",
            text="legacy postgres chunk",
            metadata={"source_key": "legacy-src"},
        )
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS data_text_chunks (
                    id TEXT PRIMARY KEY,
                    text TEXT,
                    metadata JSONB,
                    inserted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    document JSONB NOT NULL
                )
                """
            )
            cur.execute(
                """
                INSERT INTO data_text_chunks (id, text, metadata, document)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    older.id,
                    older.text,
                    Json(older.metadata),
                    Json(older.model_dump(mode="json")),
                ),
            )
        conn.close()
        self.adapter = _adapter_for("postgres")
        chunks, total = self.adapter.get_text_chunks(brain_id=self.brain_id, limit=10)
        self.assertEqual(total, 1)
        self.assertEqual(chunks[0].id, "legacy-pg")
        self.assertNotIn("document_key", chunks[0].metadata or {})
        self.assertNotIn("chunk_index", chunks[0].metadata or {})
        conn = psycopg2.connect(
            host=os.environ.get("POSTGRES_HOST", "localhost"),
            port=os.environ.get("POSTGRES_PORT", "5432"),
            user=os.environ.get("POSTGRES_USERNAME", "postgres"),
            password=os.environ.get("POSTGRES_PASSWORD", "pipeline-test-only"),
            dbname=dbname,
        )
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT indexname FROM pg_indexes
                WHERE tablename = 'data_text_chunks'
                """
            )
            names = {row["indexname"] for row in cur.fetchall()}
        conn.close()
        self.assertIn("idx_data_text_chunks_document_key", names)
        self.assertIn("idx_data_text_chunks_document_chunk", names)
        self.assertIn("idx_data_text_chunks_source_key", names)


@unittest.skipUnless(_mongo_ready(), "mongo not available")
class MongoDocumentChunkIdentityLiveTests(_LiveStoreMixin, unittest.TestCase):
    kind = "mongo"

    def test_lazy_index_creation_over_legacy_chunks(self):
        from pymongo import MongoClient

        raw = MongoClient(
            os.environ.get("MONGO_CONNECTION_STRING", "mongodb://localhost:27017"),
            serverSelectionTimeoutMS=2000,
        )
        older = TextChunk(
            id="legacy-mongo",
            text="legacy mongo chunk",
            metadata={"source_key": "legacy-src"},
        )
        raw[self.brain_id]["text_chunks"].insert_one(older.model_dump(mode="json"))
        before = {
            index["name"]
            for index in raw[self.brain_id]["text_chunks"].list_indexes()
        }
        self.assertNotIn("text_chunk_document_key", before)
        chunks, total = self.adapter.get_text_chunks(brain_id=self.brain_id, limit=10)
        self.assertEqual(total, 1)
        self.assertEqual(chunks[0].id, "legacy-mongo")
        self.assertNotIn("document_key", chunks[0].metadata or {})
        after = {
            index["name"]
            for index in raw[self.brain_id]["text_chunks"].list_indexes()
        }
        raw.close()
        self.assertIn("text_chunk_source_key", after)
        self.assertIn("text_chunk_document_key", after)
        self.assertIn("text_chunk_document_chunk", after)


if __name__ == "__main__":
    unittest.main()
