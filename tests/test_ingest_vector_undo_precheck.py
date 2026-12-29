"""Undo must refuse when a later import rewrote a vector this import published."""

import os
from unittest.mock import Mock

import pytest
from pymilvus import MilvusClient as Milvus
from pymilvus.exceptions import MilvusException

from test_ingest_publish_graph_rollback import (
    FakeVectors,
    _MemoryCollection,
    _pointer,
    _publish_with_vectors,
    _vector_op,
)
from src.constants.embeddings import Vector
from src.core.saving import ingest_cancellation as cancellation
from src.core.saving import ingest_publication, ingest_staging as staging
from src.lib.milvus.client import MilvusClient
from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient

pytestmark = pytest.mark.usefixtures("memory_graph_touches", "run")


@pytest.fixture
def run(monkeypatch):
    """In-memory ingest run store for one brain."""
    documents = {}
    store = _MemoryCollection(documents)
    monkeypatch.setenv("INGESTION_CANCELLATION_ENABLED", "1")
    monkeypatch.setattr(
        cancellation, "_runs",
        lambda brain_id: store if brain_id == "brain" else Mock(
            find_one=Mock(return_value=None), find=Mock(return_value=[]),
        ),
    )
    cancellation.register("brain", "root")
    return documents


class FakeMilvusVectors(FakeVectors):
    """Milvus-shaped store that upserts and stamps uuid into metadata."""

    def add_vectors(self, vectors, _store, _brain_id):
        raise AssertionError("Milvus staged writes use upsert_staged_vectors")

    def upsert_staged_vectors(self, vectors, store, brain_id):
        """Store vectors the way Milvus staged publication does."""
        stored = []
        for vector in vectors:
            metadata = dict(vector.metadata or {})
            metadata["uuid"] = vector.id
            stored.append(Vector(
                id=vector.id, embeddings=vector.embeddings, metadata=metadata,
            ))
        FakeVectors.add_vectors(self, stored, store, brain_id)

    def get_by_ids(self, ids, store, brain_id, consistency_level=None):
        """Return stored vectors with the Milvus uuid metadata field."""
        found = []
        for vector in FakeVectors.get_by_ids(
            self, ids, store, brain_id, consistency_level=consistency_level,
        ):
            metadata = dict(vector.metadata or {})
            metadata["uuid"] = vector.id
            found.append(vector.model_copy(update={"metadata": metadata}))
        return found


class RecordingVectors(FakeVectors):
    """Fake vector store that records the consistency level of each lookup."""

    def __init__(self, ids=(), records=()):
        super().__init__(ids=ids, records=records)
        self.lookups = []

    def get_by_ids(self, ids, store, brain_id, consistency_level=None):
        """Record the requested consistency level and return stored vectors."""
        self.lookups.append(consistency_level)
        return super().get_by_ids(
            ids, store, brain_id, consistency_level=consistency_level,
        )


def test_fingerprint_and_undo_request_strong_reads(monkeypatch, tmp_path):
    """Fingerprint recording and undo pre-check request Strong vector reads."""
    original = Vector(id="rel:old", embeddings=[0.9, 0.8], metadata={"note": "kept"})
    vectors = RecordingVectors(records=[original])
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.1, 0.2], metadata={"note": "first"},
        )],
        vectors,
    )
    assert vectors.lookups
    assert all(level == "Strong" for level in vectors.lookups)

    vectors.lookups.clear()
    ingest_publication.rollback_published_run("brain", "staged", Mock(), vectors, graph)
    staging.finish_publish_rollback("brain", "staged")
    assert vectors.lookups
    assert all(level == "Strong" for level in vectors.lookups)
    restored = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert restored.embeddings == pytest.approx([0.9, 0.8])


def test_undo_refuses_when_a_later_import_rewrote_the_same_vector(
    monkeypatch, tmp_path,
):
    """Refuse undo of an overwrite after a later import writes the same id."""
    original = Vector(id="rel:old", embeddings=[0.9, 0.8], metadata={"note": "kept"})
    vectors = FakeVectors(records=[original])
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.1, 0.2], metadata={"note": "first"},
        )],
        vectors,
    )
    _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.3, 0.4], metadata={"note": "later"},
        )],
        vectors, root_id="later",
    )
    later = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert later.embeddings == [0.3, 0.4]
    assert later.metadata["note"] == "later"

    ingest_publication.rollback_published_run("brain", "staged", Mock(), vectors, graph)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    current = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert stored["status"] == "rollback_failed"
    assert "no longer matches the published value" in stored["rollback_reason"]
    assert current.embeddings == [0.3, 0.4]
    assert current.metadata["note"] == "later"


def test_undo_refuses_when_a_later_import_rewrote_a_created_vector(
    monkeypatch, tmp_path,
):
    """Refuse undo of a created vector after a later import rewrites it."""
    vectors = FakeVectors()
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op("add_vectors", "rel:new", embeddings=[0.1, 0.2])],
        vectors,
    )
    _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:new",
            embeddings=[0.5, 0.6], metadata={"note": "later"},
        )],
        vectors, root_id="later",
    )

    ingest_publication.rollback_published_run("brain", "staged", Mock(), vectors, graph)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    current = vectors.get_by_ids(["rel:new"], "relationships", "brain")[0]
    assert stored["status"] == "rollback_failed"
    assert "no longer matches the published value" in stored["rollback_reason"]
    assert current.embeddings == [0.5, 0.6]
    assert _pointer("rel:new") in vectors.ids


def test_milvus_upsert_undo_restores_and_refuses_a_later_write(
    monkeypatch, tmp_path,
):
    """Milvus upsert undo restores a prior vector and refuses a later write."""
    original = Vector(id="rel:old", embeddings=[0.9, 0.8], metadata={"note": "kept"})
    vectors = FakeMilvusVectors(records=[original])
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.1, 0.2], metadata={"note": "first"},
        )],
        vectors,
    )
    ingest_publication.rollback_published_run("brain", "staged", Mock(), vectors, graph)
    staging.finish_publish_rollback("brain", "staged")
    restored = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert restored.embeddings == pytest.approx([0.9, 0.8])
    assert restored.metadata["note"] == "kept"

    vectors = FakeMilvusVectors(records=[original])
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.1, 0.2], metadata={"note": "first"},
        )],
        vectors, root_id="milvus-first",
    )
    vectors.upsert_staged_vectors(
        [Vector(id="rel:old", embeddings=[0.7, 0.6], metadata={"note": "later"})],
        "relationships", "brain",
    )
    ingest_publication.rollback_published_run(
        "brain", "milvus-first", Mock(), vectors, graph,
    )
    stored = cancellation._runs("brain").find_one({"_id": "milvus-first"})
    current = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert stored["status"] == "rollback_failed"
    assert current.embeddings == [0.7, 0.6]
    assert current.metadata["note"] == "later"


def test_pre_290_import_without_vector_snapshots_still_undoes(
    monkeypatch, tmp_path, memory_graph_touches, caplog,
):
    """Legacy imports without vector snapshots still undo, and the skip is logged."""
    vectors = FakeVectors()
    graph = _publish_with_vectors(
        monkeypatch, tmp_path, [_vector_op("add_vectors", "rel:legacy")], vectors,
    )
    assert _pointer("rel:legacy") in vectors.ids
    store = memory_graph_touches["brain"]
    for row_id, row in list(store.documents.items()):
        if any(touch.get("kind") == "vector" for touch in row.get("touches") or []):
            del store.documents[row_id]

    with caplog.at_level("WARNING"):
        ingest_publication.rollback_published_run(
            "brain", "staged", Mock(), vectors, graph,
        )
    staging.finish_publish_rollback("brain", "staged")
    assert _pointer("rel:legacy") not in vectors.ids
    assert "no pre-overwrite snapshots" in caplog.text
    assert cancellation._runs("brain").find_one({"_id": "staged"})["status"] == "failed"


def test_postgres_undo_refuses_after_a_later_import_rewrites_the_same_vector(
    monkeypatch, tmp_path,
):
    """Postgres undo restores a prior vector and refuses a later rewrite."""
    if os.getenv("INGEST_TEST_POSTGRES") != "1":
        pytest.skip(
            "Run with INGEST_TEST_POSTGRES=1 against an isolated PostgreSQL instance"
        )

    vectors = PostgreSQLVectorStoreClient()
    original = Vector(
        id="rel:old", embeddings=[0.9, 0.8, 0.7], metadata={"note": "kept"},
    )
    vectors.add_vectors([original], "relationships", "brain")
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.1, 0.2, 0.3], metadata={"note": "first"},
        )],
        vectors, root_id="pg-first",
    )
    overwritten = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert overwritten.embeddings == pytest.approx([0.1, 0.2, 0.3])

    ingest_publication.rollback_published_run("brain", "pg-first", Mock(), vectors, graph)
    staging.finish_publish_rollback("brain", "pg-first")
    restored = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert restored.embeddings == pytest.approx([0.9, 0.8, 0.7])
    assert restored.metadata["note"] == "kept"

    vectors.add_vectors([original], "relationships", "brain")
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.1, 0.2, 0.3], metadata={"note": "first"},
        )],
        vectors, root_id="pg-again",
    )
    _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.4, 0.5, 0.6], metadata={"note": "later"},
        )],
        vectors, root_id="pg-later",
    )
    ingest_publication.rollback_published_run("brain", "pg-again", Mock(), vectors, graph)
    stored = cancellation._runs("brain").find_one({"_id": "pg-again"})
    current = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert stored["status"] == "rollback_failed"
    assert current.embeddings == pytest.approx([0.4, 0.5, 0.6])
    assert current.metadata["note"] == "later"


def _milvus_available():
    try:
        host = os.getenv("MILVUS_HOST", "localhost")
        port = os.getenv("MILVUS_PORT", "19530")
        client = Milvus(uri=f"http://{host}:{port}", timeout=3)
        client.list_databases()
        client.close()
        return True
    except (MilvusException, OSError, TimeoutError):
        return False


def test_milvus_undo_refuses_after_a_later_import_rewrites_the_same_vector(
    monkeypatch, tmp_path,
):
    """Milvus undo restores a prior vector and refuses a later rewrite."""
    if not _milvus_available():
        pytest.skip("Milvus is not available")

    vectors = MilvusClient()
    original = Vector(
        id="rel:old", embeddings=[0.9, 0.8, 0.7], metadata={"note": "kept"},
    )
    vectors.add_vectors([original], "relationships", "brain")
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.1, 0.2, 0.3], metadata={"note": "first"},
        )],
        vectors, root_id="mv-first",
    )
    overwritten = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert overwritten.embeddings == pytest.approx([0.1, 0.2, 0.3])

    ingest_publication.rollback_published_run("brain", "mv-first", Mock(), vectors, graph)
    staging.finish_publish_rollback("brain", "mv-first")
    restored = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert restored.embeddings == pytest.approx([0.9, 0.8, 0.7])
    assert restored.metadata["note"] == "kept"

    vectors.add_vectors([original], "relationships", "brain")
    graph = _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.1, 0.2, 0.3], metadata={"note": "first"},
        )],
        vectors, root_id="mv-again",
    )
    _publish_with_vectors(
        monkeypatch, tmp_path,
        [_vector_op(
            "add_vectors", "rel:old",
            embeddings=[0.4, 0.5, 0.6], metadata={"note": "later"},
        )],
        vectors, root_id="mv-later",
    )
    ingest_publication.rollback_published_run("brain", "mv-again", Mock(), vectors, graph)
    stored = cancellation._runs("brain").find_one({"_id": "mv-again"})
    current = vectors.get_by_ids(["rel:old"], "relationships", "brain")[0]
    assert stored["status"] == "rollback_failed"
    assert current.embeddings == pytest.approx([0.4, 0.5, 0.6])
    assert current.metadata["note"] == "later"
