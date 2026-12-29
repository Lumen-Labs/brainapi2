# pylint: disable=missing-module-docstring,missing-class-docstring
# pylint: disable=missing-function-docstring,import-outside-toplevel
# pylint: disable=protected-access,wrong-import-position,unused-argument
# pylint: disable=too-many-arguments,too-many-positional-arguments,duplicate-code
import os
import sys
import unittest
from datetime import datetime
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
from src.constants.kg import Node, Predicate
from src.core.saving.auto_kg import EnrichmentOrchestrationResult
from src.core.saving.chunk_provenance import (
    document_span_from_piece,
    fact_chunk_ids,
    locate_evidence_chunk_ids,
    remap_enrichment_relationships,
)
from src.core.saving.grounding import align_span
from src.utils.nlp.ner import ExtractElementsResponse


FACT_TOKEN = "LATERRULETOKEN"
FALLBACK_QUOTE = "this quote is not present in any saved chunk"


def _long_document(later_fact: str) -> str:
    parts = [
        "# Alpha definitions",
        "",
        "Opening chunk unique pilot medical certificate rules live here.",
    ]
    for index in range(40):
        parts.append(
            "Continuation paragraph "
            f"{index} keeps the same definitions section going with extra "
            "wording about equipment and property."
        )
    parts.extend(
        [
            "",
            f"{later_fact} later evidence lives in this continuation passage "
            "without a new heading yet still more equipment text.",
        ]
    )
    for index in range(20):
        parts.append(
            "More continuation "
            f"{index} stays on the definitions topic with additional "
            "explanatory sentences for retrieval."
        )
    return "\n".join(parts)


class MemoryStore:
    def __init__(self):
        self.chunks = []
        self.observations = []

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
        chunks = [chunk for chunk in self.chunks if str(chunk.id) in wanted]
        observations = []
        if with_observations:
            observations = [
                item for item in self.observations if str(item.resource_id) in wanted
            ]
        return chunks, observations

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
            chunk.metadata = meta

    def save_observations(self, observations, brain_id="default"):
        self.observations.extend(observations)
        return observations

    def get_last_text_chunks(self, *args, **kwargs):
        return []

    def get_last_structured_data(self, *args, **kwargs):
        return []

    def search(self, *args, **kwargs):
        return MagicMock(text_chunks=[])


def _live(store):
    return [
        chunk
        for chunk in store.chunks
        if not (chunk.metadata or {}).get("superseded_at")
    ]


def _chunk_with_token(store, token):
    matches = [chunk for chunk in _live(store) if token in (chunk.text or "")]
    if not matches:
        raise AssertionError(f"no live chunk contains {token}")
    return matches[0]


def _entity(name):
    return {
        "uuid": f"uuid-{name.lower()}",
        "name": name,
        "type": "PERSON",
        "properties": {},
    }


def _relationship(quote, *, span_start=None, span_end=None):
    props = {"source_span": quote, "source_chunk_ids": ["chunk-0"]}
    if span_start is not None:
        props["span_start"] = span_start
    if span_end is not None:
        props["span_end"] = span_end
    return {
        "tail": _entity("Pilot"),
        "tip": _entity("Certificate"),
        "name": "REQUIRES",
        "description": quote,
        "flow_key": "flow-1",
        "properties": props,
    }


def _ingest(  # pylint: disable=too-many-locals
    store,
    text,
    source_id,
    *,
    skip_enrichment=False,
    relationships=None,
    observations=None,
):
    from src.workers.tasks import ingestion as ingestion_mod

    request = MagicMock()
    request.id = f"task-{source_id}-{len(store.chunks)}"
    captured = {"relationships": None, "cost": None}

    def fake_enrich(input_text, targeting=None, brain_id="default", **kwargs):
        chunk_id = kwargs.get("source_chunk_id")
        stamped = []
        for rel in relationships or []:
            payload = dict(rel)
            payload["properties"] = dict(rel.get("properties") or {})
            payload["properties"]["source_chunk_ids"] = [str(chunk_id)]
            stamped.append(payload)
        return EnrichmentOrchestrationResult(
            session_id="session-1",
            ingestion_session_id="ingest-1",
            brain_id=brain_id,
            enrichment_relationships=stamped,
            should_consolidate=False,
        )

    def capture_status(*args, **kwargs):
        if kwargs.get("cost") is not None:
            captured["cost"] = kwargs.get("cost")
        extra = kwargs.get("extra") or {}
        if extra.get("cost") is not None:
            captured["cost"] = extra.get("cost")

    def capture_process(payload):
        captured["relationships"] = payload.get("relationships")
        task = MagicMock()
        task.type.run.return_value = "processed"
        return task

    embeddings = MagicMock()
    embeddings.embed_text.return_value = Vector(
        id="v1", embeddings=[0.1, 0.2, 0.3], metadata={}
    )
    vectors = MagicMock()
    vectors.add_vectors.return_value = ["v1"]
    observations_agent = MagicMock()
    observations_agent.observe.return_value = list(observations or [])
    args = {
        "data": {"data_type": "text", "text_data": text},
        "brain_id": "brain-docs",
        "skip_enrichment": skip_enrichment,
        "meta_keys": {"source_id": source_id},
    }
    with (
        patch.object(ingestion_mod, "data_adapter", store),
        patch.object(ingestion_mod, "embeddings_adapter", embeddings),
        patch.object(ingestion_mod, "vector_store_adapter", vectors),
        patch.object(ingestion_mod, "cache_adapter"),
        patch.object(ingestion_mod, "observations_agent", observations_agent),
        patch.object(ingestion_mod, "enrich_kg_from_input", side_effect=fake_enrich),
        patch.object(ingestion_mod, "set_ingestion_task_status", side_effect=capture_status),
        patch.object(ingestion_mod.config, "pipeline_mode", "accurate"),
        patch.object(ingestion_mod.config, "run_observations", bool(observations)),
        patch.object(
            ingestion_mod.process_architect_relationships,
            "si",
            side_effect=capture_process,
        ),
        patch("celery.chain") as chain_mock,
    ):
        chain_mock.return_value.apply_async = MagicMock()
        ingestion_mod.ingest_data.run.__func__(
            type("Bound", (), {"request": request})(),
            args,
        )
    return captured


class ChunkProvenanceMappingTests(unittest.TestCase):
    def test_quote_in_later_chunk_maps_to_that_chunk(self):
        chunks = [
            TextChunk(id="c0", text="opening rules", metadata={"chunk_index": 0}),
            TextChunk(id="c1", text="middle filler", metadata={"chunk_index": 1}),
            TextChunk(
                id="c2",
                text=f"{FACT_TOKEN} later evidence lives here",
                metadata={"chunk_index": 2},
            ),
        ]
        source = "opening rules middle filler LATERRULETOKEN later evidence lives here"
        ids = fact_chunk_ids(
            _relationship(f"{FACT_TOKEN} later evidence lives here"),
            source,
            chunks,
            ["c0", "c1", "c2"],
        )
        self.assertEqual(ids, ["c2"])

    def test_unlocated_evidence_falls_back_to_every_created_chunk(self):
        chunks = [
            TextChunk(id="c0", text="opening rules", metadata={"chunk_index": 0}),
            TextChunk(id="c2", text="later passage", metadata={"chunk_index": 2}),
        ]
        ids = locate_evidence_chunk_ids(
            source_text="opening rules later passage",
            chunks=chunks,
            quote=FALLBACK_QUOTE,
            fallback_ids=["c0", "c2"],
        )
        self.assertEqual(ids, ["c0", "c2"])

    def test_single_chunk_keeps_the_only_created_id(self):
        chunks = [
            TextChunk(id="only", text="Alice hired Bob in May.", metadata={"chunk_index": 0})
        ]
        ids = fact_chunk_ids(
            _relationship("Alice hired Bob in May."),
            "Alice hired Bob in May.",
            chunks,
            ["only"],
        )
        self.assertEqual(ids, ["only"])

    def test_span_offsets_map_to_the_overlapping_later_chunk(self):
        chunks = [
            TextChunk(id="c0", text="opening rules", metadata={"chunk_index": 0}),
            TextChunk(id="c1", text="middle filler", metadata={"chunk_index": 1}),
            TextChunk(
                id="c2",
                text=f"{FACT_TOKEN} later evidence lives here",
                metadata={"chunk_index": 2},
            ),
        ]
        source = "opening rules middle filler LATERRULETOKEN later evidence lives here"
        start = source.index(FACT_TOKEN)
        ids = fact_chunk_ids(
            _relationship(FACT_TOKEN, span_start=start, span_end=start + len(FACT_TOKEN)),
            source,
            chunks,
            ["c0", "c1", "c2"],
        )
        self.assertEqual(ids, ["c2"])

    def test_second_architect_piece_offsets_map_by_quote(self):
        early = "opening rules stay in the first architect piece. " * 80
        later = f"{FACT_TOKEN} later evidence lives in the second architect piece."
        source = early + later
        chunks = [
            TextChunk(id="c0", text=early[:2000], metadata={"chunk_index": 0}),
            TextChunk(id="c1", text=early[2000:4000], metadata={"chunk_index": 1}),
            TextChunk(id="c2", text=later, metadata={"chunk_index": 2}),
        ]
        prefix = "[Prior scratchpad]\nsummary of earlier pieces\n\n[Current unit]\n"
        piece_start = source.index(later)
        unit = prefix + later
        local_start = unit.index(FACT_TOKEN)
        ids = fact_chunk_ids(
            _relationship(
                later,
                span_start=local_start,
                span_end=local_start + len(FACT_TOKEN),
            ),
            source,
            chunks,
            ["c0", "c1", "c2"],
        )
        self.assertEqual(ids, ["c2"])
        translated = document_span_from_piece(
            local_start,
            local_start + len(FACT_TOKEN),
            unit_text=unit,
            piece_text=later,
            document_text=source,
            piece_start=piece_start,
        )
        self.assertEqual(source[translated[0] : translated[1]], FACT_TOKEN)
        translated_ids = fact_chunk_ids(
            _relationship(later, span_start=translated[0], span_end=translated[1]),
            source,
            chunks,
            ["c0", "c1", "c2"],
        )
        self.assertEqual(translated_ids, ["c2"])

    def test_paraphrased_quote_maps_via_align_span(self):
        quote = "pilot needs a current medical certificate before flying"
        body = "The pilot must hold a current medical certificate before flight."
        chunks = [
            TextChunk(id="c0", text="opening rules about equipment", metadata={"chunk_index": 0}),
            TextChunk(id="c2", text=body, metadata={"chunk_index": 2}),
        ]
        source = "opening rules about equipment " + body
        self.assertNotIn(quote, source)
        score, _aligned = align_span(quote, body)
        self.assertGreaterEqual(score, 0.45)
        ids = fact_chunk_ids(
            _relationship(quote),
            source,
            chunks,
            ["c0", "c2"],
        )
        self.assertEqual(ids, ["c2"])

    def test_unlocated_fact_fallback_stays_bounded(self):
        chunks = [
            TextChunk(
                id=f"c{index}",
                text=f"chunk {index} filler text",
                metadata={"chunk_index": index},
            )
            for index in range(10)
        ]
        ids = fact_chunk_ids(
            _relationship(FALLBACK_QUOTE),
            " ".join(chunk.text for chunk in chunks),
            chunks,
            [chunk.id for chunk in chunks],
        )
        self.assertLessEqual(len(ids), 4)
        self.assertTrue(ids)
        self.assertNotEqual(ids, [chunk.id for chunk in chunks])


def _retrieve_cited_passages(store, cited, quote):
    from src.services.api.constants.requests import GetContextRequestBody
    from src.services.api.controllers import retrieve as retrieve_mod

    fact = (
        Node(
            uuid="pilot",
            name="Pilot",
            labels=["PERSON"],
            properties={"source_chunk_ids": cited},
        ),
        Predicate(
            uuid="requires",
            name="REQUIRES",
            description=quote,
            properties={"source_chunk_ids": cited},
        ),
        Node(
            uuid="event",
            name="Certificate check",
            labels=["EVENT"],
            happened_at="2024-01-01",
            properties={"source_chunk_ids": cited},
        ),
        Predicate(
            uuid="needs",
            name="NEEDS",
            description=quote,
            properties={"source_chunk_ids": cited},
        ),
        Node(
            uuid="certificate",
            name="Certificate",
            labels=["PERSON"],
            properties={"source_chunk_ids": cited},
        ),
    )
    embeddings = MagicMock()
    embeddings.embed_text.return_value = Vector(
        id="q", embeddings=[0.1, 0.2, 0.3], metadata={}
    )
    embeddings.embed_texts.side_effect = lambda texts: [
        Vector(id=f"b{i}", embeddings=[0.1, 0.2, 0.3], metadata={})
        for i, _ in enumerate(texts)
    ]
    vector_search = MagicMock()
    vector_search.search_nodes.return_value = [
        Vector(
            id="n1",
            embeddings=[0.1, 0.2, 0.3],
            metadata={"uuid": "pilot", "name": "Pilot"},
            distance=0.1,
        )
    ]
    vector_search.search_relationships.return_value = []
    vector_search.search_data.return_value = []
    graph = MagicMock()
    graph.get_event_centric_neighbors.return_value = [fact]
    graph.get_hub_bridges.return_value = []
    graph.list_topic_memberships.return_value = []

    async def _run():
        with (
            patch.object(retrieve_mod, "embeddings_adapter", embeddings),
            patch.object(retrieve_mod, "vector_search", vector_search),
            patch.object(retrieve_mod, "graph_adapter", graph),
            patch.object(retrieve_mod, "data_adapter", store),
            patch.object(retrieve_mod.config, "search_enabled", True),
            patch.object(retrieve_mod.config, "context_passage_mode", "dense"),
            patch.object(
                retrieve_mod._entity_extractor,
                "extract_elements",
                return_value=ExtractElementsResponse(
                    tokens=[{"text": "Pilot", "lemma": "Pilot", "pos": "PROPN"}],
                    noun_chunks=[],
                ),
            ),
        ):
            return await retrieve_mod.get_context(
                GetContextRequestBody(
                    text="What does the later rule require?",
                    brain_id="brain-docs",
                    max_passages=8,
                    apply_fact_filter=False,
                    use_ppr=False,
                )
            )

    import asyncio

    return asyncio.run(_run())


class ChunkFactProvenanceIngestTests(unittest.TestCase):
    def test_fact_in_later_chunk_cites_that_chunk_and_retrieve_returns_it(self):
        store = MemoryStore()
        text = _long_document(FACT_TOKEN)
        quote = (
            f"{FACT_TOKEN} later evidence lives in this continuation passage "
            "without a new heading yet still more equipment text."
        )
        captured = _ingest(
            store,
            text,
            "handbook-later",
            relationships=[_relationship(quote)],
            observations=[quote],
        )
        live = _live(store)
        self.assertGreaterEqual(len(live), 2)
        later = _chunk_with_token(store, FACT_TOKEN)
        later_index = int(later.metadata["chunk_index"])
        self.assertGreaterEqual(later_index, 2)
        first = next(
            chunk for chunk in live if int(chunk.metadata["chunk_index"]) == 0
        )
        self.assertNotEqual(str(later.id), str(first.id))
        relationships = captured["relationships"] or []
        self.assertEqual(len(relationships), 1)
        cited = relationships[0]["properties"]["source_chunk_ids"]
        self.assertIn(str(later.id), cited)
        self.assertNotEqual(cited, [str(first.id)])
        observation_chunks = {str(item.resource_id) for item in store.observations}
        self.assertIn(str(later.id), observation_chunks)
        self.assertNotEqual(observation_chunks, {str(first.id)})

        response = _retrieve_cited_passages(store, cited, quote)
        passages = list(response.source_passages or [])
        self.assertTrue(
            any(FACT_TOKEN in (passage or "") for passage in passages),
            passages,
        )
        self.assertTrue(
            any((later.text or "") == (passage or "") for passage in passages),
            passages,
        )

    def test_unlocated_fact_cites_every_created_chunk(self):
        store = MemoryStore()
        text = _long_document(FACT_TOKEN)
        captured = _ingest(
            store,
            text,
            "handbook-fallback",
            relationships=[_relationship(FALLBACK_QUOTE)],
        )
        live_ids = [str(chunk.id) for chunk in _live(store)]
        self.assertGreaterEqual(len(live_ids), 2)
        relationships = captured["relationships"] or []
        cited = relationships[0]["properties"]["source_chunk_ids"]
        self.assertTrue(cited)
        self.assertLessEqual(len(cited), 4)
        self.assertTrue(set(cited).issubset(set(live_ids)))

    def test_unlocated_observation_is_stored_once_on_multi_chunk_document(self):
        store = MemoryStore()
        text = _long_document(FACT_TOKEN)
        _ingest(
            store,
            text,
            "handbook-observation-once",
            observations=[FALLBACK_QUOTE],
        )
        live = _live(store)
        self.assertGreaterEqual(len(live), 2)
        self.assertEqual(len(store.observations), 1)
        self.assertIn(
            str(store.observations[0].resource_id),
            {str(chunk.id) for chunk in live},
        )

    def test_single_chunk_document_still_cites_that_chunk(self):
        store = MemoryStore()
        text = "Alice hired Bob as a contractor in May."
        captured = _ingest(
            store,
            text,
            "single-doc",
            relationships=[_relationship(text)],
            observations=[text],
        )
        live = _live(store)
        self.assertEqual(len(live), 1)
        relationships = captured["relationships"] or []
        cited = relationships[0]["properties"]["source_chunk_ids"]
        self.assertEqual(cited, [str(live[0].id)])
        self.assertEqual(
            [str(item.resource_id) for item in store.observations],
            [str(live[0].id)],
        )

    def test_cost_ledger_counts_one_embed_call_per_chunk(self):
        store = MemoryStore()
        text = _long_document(FACT_TOKEN)
        captured = _ingest(store, text, "handbook-ledger", skip_enrichment=True)
        live = _live(store)
        self.assertGreaterEqual(len(live), 2)
        embed_calls = (
            ((captured["cost"] or {}).get("stages") or {}).get("embed") or {}
        ).get("calls")
        self.assertEqual(embed_calls, len(live))

        single = MemoryStore()
        single_captured = _ingest(
            single,
            "Short single chunk document.",
            "single-ledger",
            skip_enrichment=True,
        )
        self.assertEqual(len(_live(single)), 1)
        single_calls = (
            ((single_captured["cost"] or {}).get("stages") or {}).get("embed") or {}
        ).get("calls")
        self.assertEqual(single_calls, 1)


class RemapPreservesMappedIdsTests(unittest.TestCase):
    def test_remap_replaces_chunk_zero_with_later_chunk(self):
        chunks = [
            TextChunk(id="c0", text="opening rules", metadata={"chunk_index": 0}),
            TextChunk(
                id="c2",
                text=f"{FACT_TOKEN} later evidence lives here",
                metadata={"chunk_index": 2},
            ),
        ]
        rel = _relationship(f"{FACT_TOKEN} later evidence lives here")
        remap_enrichment_relationships(
            [rel],
            "opening rules LATERRULETOKEN later evidence lives here",
            chunks,
            ["c0", "c2"],
        )
        self.assertEqual(rel["properties"]["source_chunk_ids"], ["c2"])
