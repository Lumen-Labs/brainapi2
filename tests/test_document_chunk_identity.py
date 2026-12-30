# pylint: disable=missing-module-docstring,missing-class-docstring
# pylint: disable=missing-function-docstring,import-outside-toplevel
# pylint: disable=protected-access,wrong-import-position,unused-argument
# pylint: disable=too-many-arguments,too-many-positional-arguments,duplicate-code
import os
import sys
import unittest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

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
    "NEO4J_PASSWORD": "password",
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
    "POSTGRES_PASSWORD": "postgres",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.constants.data import TextChunk
from src.constants.embeddings import Vector
from src.core.saving.source_passages import (
    prepare_source_revision,
    screen_passage_hits,
)
from src.core.search.context_passages import (
    collect_lexical_boost_hits,
    collect_neighbor_hits,
    insert_neighbors_after_anchors,
)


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


class MemoryStore:
    def __init__(self):
        self.chunks: list[TextChunk] = []

    def save_text_chunk(self, chunk, brain_id="default"):
        self.chunks.append(chunk)
        return chunk

    def get_text_chunks(
        self,
        brain_id="default",
        limit=10,
        skip=0,
        query_text=None,
        metadata_eq=None,
        order="desc",
    ):
        matched = []
        for chunk in self.chunks:
            meta = chunk.metadata or {}
            if metadata_eq and any(
                str(meta.get(key)) != str(value) for key, value in metadata_eq.items()
            ):
                continue
            if query_text and query_text.lower() not in (chunk.text or "").lower():
                continue
            matched.append(chunk)
        reverse = str(order).lower() != "asc"
        matched.sort(
            key=lambda item: getattr(item, "inserted_at", None) or datetime.min,
            reverse=reverse,
        )
        return matched[skip : skip + limit], len(matched)

    def get_text_chunks_by_ids(self, ids, with_observations, brain_id="default"):
        wanted = set(ids)
        return [chunk for chunk in self.chunks if str(chunk.id) in wanted], []

    def search_bm25(self, text, brain_id="default", limit=10, **_kwargs):
        tokens = [token.lower() for token in str(text or "").split() if token]
        scored = []
        for chunk in self.chunks:
            body = (chunk.text or "").lower()
            score = sum(1 for token in tokens if token in body)
            if score:
                scored.append((chunk, float(score)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def mark_text_chunks_superseded(
        self, ids, superseded_at, brain_id, superseded_by=None, valid_to=None
    ):
        wanted = set(ids)
        for chunk in self.chunks:
            if str(chunk.id) not in wanted:
                continue
            meta = dict(chunk.metadata or {})
            meta["superseded_at"] = superseded_at
            if valid_to:
                meta["valid_to"] = valid_to
            if superseded_by:
                meta["superseded_by"] = superseded_by
            chunk.metadata = meta

    def save_observations(self, observations, brain_id="default"):
        return observations


def _live(store):
    return [
        chunk
        for chunk in store.chunks
        if not (chunk.metadata or {}).get("superseded_at")
    ]


def _ingest(store, text, source_id, extra_meta=None):
    from src.workers.tasks import ingestion as ingestion_mod

    request = MagicMock()
    request.id = f"task-{source_id}-{len(store.chunks)}"
    meta = {"source_id": source_id}
    if extra_meta:
        meta.update(extra_meta)
    args = {
        "data": {"data_type": "text", "text_data": text},
        "brain_id": "brain-docs",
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
        patch.object(ingestion_mod, "data_adapter", store),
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


def _retrieve(store, query, hit_token):
    from src.services.api.controllers import retrieve as retrieve_mod

    hit = next(chunk for chunk in _live(store) if hit_token in (chunk.text or ""))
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
        patch.object(retrieve_mod, "data_adapter", store),
        patch.object(retrieve_mod.config, "search_enabled", True),
        patch.object(retrieve_mod.config, "context_passage_mode", "hybrid"),
    ):
        return retrieve_mod._retrieve_passages(query, "brain-docs", limit=8)


class DocumentChunkIdentityTests(unittest.TestCase):
    def test_ingest_splits_document_and_retrieve_returns_neighbor(self):
        store = MemoryStore()
        text = _long_document("ANCHORTOKEN", "NEIGHBORTOKEN")
        _ingest(store, text, "handbook")
        live = _live(store)
        self.assertGreaterEqual(len(live), 2)
        indexes = sorted(int(chunk.metadata["chunk_index"]) for chunk in live)
        self.assertEqual(indexes, list(range(len(live))))
        for chunk in live:
            self.assertEqual(chunk.metadata["source_key"], "handbook")
            self.assertEqual(chunk.metadata["document_key"], "handbook")
        hits = _retrieve(store, "ANCHORTOKEN medical certificate", "ANCHORTOKEN")
        bodies = " ".join(item[2] for item in hits)
        ids = [item[0] for item in hits]
        self.assertTrue(any("ANCHORTOKEN" in (item[2] or "") for item in hits))
        self.assertIn("NEIGHBORTOKEN", bodies)
        anchor_id = next(chunk.id for chunk in live if "ANCHORTOKEN" in chunk.text)
        neighbor_id = next(chunk.id for chunk in live if "NEIGHBORTOKEN" in chunk.text)
        self.assertIn(neighbor_id, ids)
        self.assertEqual(ids[ids.index(anchor_id) + 1], neighbor_id)

    def test_source_key_revision_replaces_previous_document_chunks(self):
        store = MemoryStore()
        first = _long_document("ANCHORTOKEN", "NEIGHBORTOKEN")
        second = _long_document("REVISEDANCHOR", "REVISEDNEIGHBOR")
        _ingest(store, first, "handbook")
        first_ids = {chunk.id for chunk in _live(store)}
        self.assertGreaterEqual(len(first_ids), 2)
        _ingest(store, second, "handbook")
        live = _live(store)
        live_ids = {chunk.id for chunk in live}
        self.assertTrue(first_ids.isdisjoint(live_ids))
        self.assertTrue(any("REVISEDANCHOR" in chunk.text for chunk in live))
        self.assertFalse(any("ANCHORTOKEN" in chunk.text for chunk in live))
        for chunk in store.chunks:
            if chunk.id in first_ids:
                self.assertTrue((chunk.metadata or {}).get("superseded_at"))

    def test_client_chunk_slots_with_one_source_key_stay_live(self):
        store = MemoryStore()
        _ingest(
            store,
            "Slot zero body for the shared document.",
            "shared-doc",
            {"chunk_index": 0, "document_key": "shared-doc"},
        )
        _ingest(
            store,
            "Slot one body for the shared document.",
            "shared-doc",
            {"chunk_index": 1, "document_key": "shared-doc"},
        )
        live = _live(store)
        self.assertEqual(len(live), 2)
        self.assertEqual(
            sorted(int(chunk.metadata["chunk_index"]) for chunk in live),
            [0, 1],
        )

    def test_legacy_source_key_without_chunk_index_still_hides_older_copy(self):
        older = TextChunk(
            id="old",
            text="first copy",
            metadata={"source_key": "src-1"},
            inserted_at=datetime(2026, 11, 16, 7, 0, 0),
        )
        newer = TextChunk(
            id="new",
            text="second copy",
            metadata={"source_key": "src-1"},
            inserted_at=datetime(2026, 11, 16, 8, 0, 0),
        )
        store = MemoryStore()
        store.chunks = [older, newer]
        hits = screen_passage_hits(
            store,
            "brain-docs",
            [("old", 0.2, older.text), ("new", 0.1, newer.text)],
            include_history=False,
        )
        self.assertEqual([item[0] for item in hits], ["new"])

    def test_sibling_chunks_of_one_revision_are_both_current(self):
        first = TextChunk(
            id="c0",
            text="chunk zero",
            metadata={
                "source_key": "src-1",
                "document_key": "src-1",
                "chunk_index": 0,
            },
            inserted_at=datetime(2026, 11, 16, 7, 0, 0),
        )
        second = TextChunk(
            id="c1",
            text="chunk one",
            metadata={
                "source_key": "src-1",
                "document_key": "src-1",
                "chunk_index": 1,
            },
            inserted_at=datetime(2026, 11, 16, 7, 0, 0) + timedelta(seconds=1),
        )
        store = MemoryStore()
        store.chunks = [first, second]
        hits = screen_passage_hits(
            store,
            "brain-docs",
            [("c0", 0.2, first.text), ("c1", 0.1, second.text)],
            include_history=False,
        )
        self.assertEqual([item[0] for item in hits], ["c0", "c1"])


class NeighborPlacementTests(unittest.TestCase):
    def test_inserts_neighbor_immediately_after_anchor(self):
        metadata = {
            "hit": {"document_key": "doc", "chunk_index": 1},
            "n1": {"document_key": "doc", "chunk_index": 2},
            "other": {"document_key": "other", "chunk_index": 0},
        }
        ordered = insert_neighbors_after_anchors(
            ["hit", "other"],
            ["n1"],
            metadata,
        )
        self.assertEqual(ordered, ["hit", "n1", "other"])

    def test_neighbor_lookup_skips_superseded_sibling(self):
        hit = TextChunk(
            id="hit",
            text="# Alpha definitions\nANCHORTOKEN body",
            metadata={
                "document_key": "doc",
                "source_key": "doc",
                "chunk_index": 0,
                "section_heading": "# Alpha definitions",
            },
        )
        stale = TextChunk(
            id="stale",
            text="NEIGHBORTOKEN old continuation",
            metadata={
                "document_key": "doc",
                "source_key": "doc",
                "chunk_index": 1,
                "section_heading": "# Alpha definitions",
                "superseded_at": "16/11/2026",
            },
        )
        live = TextChunk(
            id="live",
            text="NEIGHBORTOKEN live continuation",
            metadata={
                "document_key": "doc",
                "source_key": "doc",
                "chunk_index": 1,
                "section_heading": "# Alpha definitions",
            },
        )
        adapter = MagicMock()
        adapter.get_text_chunks.return_value = ([hit, stale, live], 3)
        added = collect_neighbor_hits(
            adapter,
            "brain-docs",
            [hit.id],
            texts_by_id={hit.id: hit.text},
            metadata_by_id={hit.id: hit.metadata},
            scores={hit.id: 0.8},
        )
        self.assertEqual(added, ["live"])

    def test_prepare_revision_without_chunk_index_collects_all_slots(self):
        store = MemoryStore()
        store.chunks = [
            TextChunk(
                id="c0",
                text="zero",
                metadata={
                    "source_key": "src-1",
                    "document_key": "src-1",
                    "chunk_index": 0,
                    "source_content_hash": "aaa",
                },
            ),
            TextChunk(
                id="c1",
                text="one",
                metadata={
                    "source_key": "src-1",
                    "document_key": "src-1",
                    "chunk_index": 1,
                    "source_content_hash": "aaa",
                },
            ),
        ]
        pending: list[str] = []
        status = prepare_source_revision(
            store,
            brain_id="brain-docs",
            source_text="replacement document",
            meta_keys={"source_key": "src-1"},
            source_timestamp="16/11/2026",
            out_superseded=pending,
        )
        self.assertEqual(status, "insert")
        self.assertEqual(set(pending), {"c0", "c1"})


class LexicalScanBoundTests(unittest.TestCase):
    def test_skips_extra_lookup_when_pool_already_matches(self):
        adapter = MagicMock()
        texts = {"gold": "Equipment means tangible personal property."}
        boosted, _texts, _meta = collect_lexical_boost_hits(
            adapter,
            "What counts as 'equipment' under the 2024 Uniform Guidance revision?",
            "brain-docs",
            texts,
        )
        self.assertEqual(boosted, ["gold"])
        adapter.search_bm25.assert_not_called()
        adapter.get_text_chunks.assert_not_called()

    def test_bounds_fallback_lookup_rows(self):
        adapter = MagicMock()
        adapter.search_bm25.return_value = []
        adapter.find_text_chunks.return_value = [
            TextChunk(
                id=f"c{i}",
                text="Equipment means tangible personal property.",
                metadata={},
            )
            for i in range(8)
        ]
        collect_lexical_boost_hits(
            adapter,
            "What counts as 'equipment' under the 2024 Uniform Guidance revision?",
            "brain-docs",
            {},
        )
        kwargs = adapter.find_text_chunks.call_args.kwargs
        self.assertLessEqual(kwargs.get("limit", 40), 8)
        adapter.get_text_chunks.assert_not_called()


if __name__ == "__main__":
    unittest.main()
