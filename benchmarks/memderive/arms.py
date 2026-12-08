from __future__ import annotations

import time
from typing import Any

from evals.baseline.bm25 import BM25Index
from evals.baseline.dates import filter_as_of
from evals.baseline.dense import make_embedder
from evals.baseline.fusion import fuse
from evals.baseline.rerank import rerank_candidates
from memderive.config import Settings
from memderive.mock_world import events_as_of
from memderive.rawlog import passages_from_events, scripted_agentic_search, world_event_log


def _live_embedder(settings: Settings):
    provider = settings.embedding_provider
    if provider == "bedrock" and not settings.embedding_base_url:
        from memderive.llm import BedrockEmbedder

        return BedrockEmbedder(settings)
    mapped = provider
    if provider == "local":
        mapped = "sentence-transformers"
    if provider in {"openai-compatible", "bedrock"}:
        mapped = "openai"
    return make_embedder(
        mapped,
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
        base_url=settings.embedding_base_url,
        dim=1024,
    )


class ArmResult:
    def __init__(
        self,
        passages: list[dict[str, Any]],
        *,
        latency_ms: float,
        notes: list[str] | None = None,
        degraded: list[str] | None = None,
        cited_hint: list[str] | None = None,
    ) -> None:
        self.passages = passages
        self.latency_ms = latency_ms
        self.notes = notes or []
        self.degraded = degraded or []
        self.cited_hint = cited_hint or [str(item.get("id") or "") for item in passages]


def _as_docs(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    docs = []
    for event in events:
        docs.append(
            {
                "id": event["id"],
                "text": event.get("text") or "",
                "valid_from": event.get("t"),
                "source_timestamp": event.get("t"),
                "title": event["id"],
            }
        )
    return docs


class BM25EventArm:
    name = "bm25_event"

    def __init__(self, settings: Settings, world: dict[str, Any]) -> None:
        self.settings = settings
        self.world = world
        self.index = BM25Index()
        self.by_id = {event["id"]: event for event in world["events"]}
        for event in world["events"]:
            self.index.add(event["id"], f"{event['id']} {event.get('text') or ''}")

    def query(self, question: dict[str, Any]) -> ArmResult:
        started = time.perf_counter()
        as_of = question.get("as_of")
        allowed = {event["id"] for event in events_as_of(self.world, as_of)}
        hits = [
            (doc_id, score)
            for doc_id, score in self.index.search(
                str(question.get("question") or ""), k=max(50, self.settings.retrieve_k)
            )
            if doc_id in allowed
        ]
        events = [self.by_id[doc_id] for doc_id, _ in hits[: self.settings.retrieve_k]]
        return ArmResult(
            passages_from_events(events),
            latency_ms=(time.perf_counter() - started) * 1000,
            notes=["bm25_event"],
        )


class RawLogArm:
    name = "rawlog_agentic"

    def __init__(self, settings: Settings, world: dict[str, Any]) -> None:
        self.settings = settings
        self.world = world
        self.log = world_event_log(world)

    def query(self, question: dict[str, Any]) -> ArmResult:
        started = time.perf_counter()
        hits = scripted_agentic_search(
            self.log, question, k=self.settings.retrieve_k
        )
        notes = ["rawlog_fts5_sql", "scripted_tools"]
        return ArmResult(
            passages_from_events(hits),
            latency_ms=(time.perf_counter() - started) * 1000,
            notes=notes,
        )


class HybridArm:
    name = "hybrid"

    def __init__(
        self,
        settings: Settings,
        world: dict[str, Any],
        *,
        dry_run: bool,
    ) -> None:
        self.settings = settings
        self.world = world
        self.dry_run = dry_run
        docs = _as_docs(world["events"])
        self.docs = docs
        self.bm25 = BM25Index()
        for doc in docs:
            self.bm25.add(doc["id"], f"{doc['id']} {doc['text']}")
        if dry_run:
            self.embedder = make_embedder("hash", dim=256)
        else:
            settings.require_live_embeddings()
            self.embedder = _live_embedder(settings)
        vectors, _cost = self.embedder.embed([doc["text"] for doc in docs], is_query=False)
        self.vectors = vectors
        self.by_id = {doc["id"]: doc for doc in docs}

    def query(self, question: dict[str, Any]) -> ArmResult:
        started = time.perf_counter()
        qtext = str(question.get("question") or "")
        allowed = {doc["id"] for doc in filter_as_of(self.docs, question.get("as_of"))}
        k = self.settings.retrieve_k
        bm25_hits = [
            (doc_id, score)
            for doc_id, score in self.bm25.search(qtext, k=max(50, k))
            if doc_id in allowed
        ]
        q_vec, _cost = self.embedder.embed([qtext], is_query=True)
        dense_hits: list[tuple[str, float]] = []
        if q_vec:
            from evals.baseline.dense import cosine

            scored = []
            for doc, vec in zip(self.docs, self.vectors):
                if doc["id"] not in allowed:
                    continue
                scored.append((doc["id"], cosine(q_vec[0], vec)))
            scored.sort(key=lambda item: item[1], reverse=True)
            dense_hits = scored[: max(50, k)]
        fused = fuse(bm25_hits, dense_hits, method="rrf", rrf_k=60, dense_weight=0.5)
        candidates = []
        for doc_id, _score in fused:
            doc = self.by_id.get(doc_id)
            if doc:
                candidates.append(dict(doc))
        method = "lexical" if self.dry_run or not self.settings.reranker else self.settings.reranker
        if method in {"", "none"}:
            method = "lexical"
        ranked = rerank_candidates(qtext, candidates, method=method, depth=k, cross_encoder=None)
        events = []
        lookup = {event["id"]: event for event in self.world["events"]}
        for row in ranked[:k]:
            event = lookup.get(row["id"])
            if event:
                events.append(event)
        return ArmResult(
            passages_from_events(events),
            latency_ms=(time.perf_counter() - started) * 1000,
            notes=["hybrid_bm25_dense_rerank", f"dense={self.embedder.name}", f"rerank={method}"],
        )


class BrainAPIArm:
    name = "brainapi"

    def __init__(
        self,
        settings: Settings,
        world: dict[str, Any],
        *,
        client: Any,
        dry_run: bool,
    ) -> None:
        self.settings = settings
        self.world = world
        self.client = client
        self.dry_run = dry_run
        self.brain_id = settings.brain_id_for(str(world.get("world_id") or "mock"))
        self._bm25 = BM25EventArm(settings, world)

    def ingest(self) -> dict[str, Any]:
        if self.dry_run:
            return {"ingested": len(self.world["events"]), "mode": "mock"}
        self.settings.require_brainapi()
        count = 0
        for event in self.world["events"]:
            text = f"[{event['id']}] {event.get('text')}"
            submitted = self.client.ingest_text(
                text,
                self.brain_id,
                source_timestamp=event.get("t"),
            )
            task_id = (submitted.data or {}).get("task_id")
            if task_id:
                self.client.wait_for_task(task_id, self.brain_id)
            count += 1
        return {"ingested": count, "mode": "http", "brain_id": self.brain_id}

    def query(self, question: dict[str, Any]) -> ArmResult:
        if self.dry_run:
            result = self._bm25.query(question)
            result.notes = ["brainapi_mock_as_of", *result.notes]
            return result
        started = time.perf_counter()
        extra: dict[str, Any] = {}
        if question.get("as_of"):
            extra["as_of"] = question["as_of"]
        retrieve = self.client.retrieve_context(
            str(question.get("question") or ""),
            self.brain_id,
            extra_body=extra or None,
            max_passages=int(self.settings.prompt_budget.get("max_passages") or self.settings.retrieve_k),
        )
        data = retrieve.data or {}
        passages = []
        for index, text in enumerate(data.get("source_passages") or []):
            passages.append(
                {
                    "id": f"p{index}",
                    "source_id": f"p{index}",
                    "text": text if isinstance(text, str) else str(text),
                    "title": "",
                }
            )
        if data.get("text_context") and not passages:
            passages.append(
                {
                    "id": "context",
                    "source_id": "context",
                    "text": str(data.get("text_context")),
                    "title": "text_context",
                }
            )
        degraded = list(data.get("degraded") or [])
        return ArmResult(
            passages[: self.settings.retrieve_k],
            latency_ms=(time.perf_counter() - started) * 1000 + float(retrieve.latency_ms or 0.0),
            notes=["brainapi_http", "as_of" if extra.get("as_of") else "as_of_omitted"],
            degraded=degraded,
        )


class CombinedArm:
    name = "brainapi_rawlog"

    def __init__(self, brain: BrainAPIArm, rawlog: RawLogArm, settings: Settings) -> None:
        self.brain = brain
        self.rawlog = rawlog
        self.settings = settings

    def query(self, question: dict[str, Any]) -> ArmResult:
        started = time.perf_counter()
        a = self.brain.query(question)
        b = self.rawlog.query(question)
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in a.passages + b.passages:
            key = str(row.get("id") or row.get("text") or "")
            if key in seen:
                continue
            seen.add(key)
            merged.append(row)
            if len(merged) >= self.settings.retrieve_k:
                break
        return ArmResult(
            merged,
            latency_ms=(time.perf_counter() - started) * 1000,
            notes=["brainapi_plus_rawlog", *a.notes, *b.notes],
            degraded=list(a.degraded) + list(b.degraded),
        )


def build_arms(
    settings: Settings,
    world: dict[str, Any],
    *,
    dry_run: bool,
    client: Any = None,
    selected: list[str] | None = None,
) -> dict[str, Any]:
    wanted = selected or list(settings.preregistered.get("arms") or [])
    arms: dict[str, Any] = {}
    if "bm25_event" in wanted:
        arms["bm25_event"] = BM25EventArm(settings, world)
    if "rawlog_agentic" in wanted:
        arms["rawlog_agentic"] = RawLogArm(settings, world)
    if "hybrid" in wanted:
        arms["hybrid"] = HybridArm(settings, world, dry_run=dry_run)
    brain = None
    if "brainapi" in wanted or "brainapi_rawlog" in wanted:
        brain = BrainAPIArm(settings, world, client=client, dry_run=dry_run)
        if "brainapi" in wanted:
            arms["brainapi"] = brain
    if "brainapi_rawlog" in wanted:
        raw = arms.get("rawlog_agentic") or RawLogArm(settings, world)
        arms["rawlog_agentic"] = raw
        arms["brainapi_rawlog"] = CombinedArm(brain or BrainAPIArm(settings, world, client=client, dry_run=dry_run), raw, settings)
    return arms
