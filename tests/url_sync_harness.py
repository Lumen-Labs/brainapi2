from __future__ import annotations

import hashlib
import os
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

from src.adapters.data import DataAdapter
from src.adapters.graph import GraphAdapter
from src.adapters.interfaces.crawler import CrawledArea, CrawledPage
from src.constants.embeddings import Vector
from src.constants.kg import Node, Predicate
from src.core.saving import ingest_manifest, source_revision_lock, sync_undo, url_sync
from test_as_of_validity_e2e import _configure_postgres, _drop_brain, _restore_postgres

ROOT = "https://docs.test"


class Site:
    def __init__(self):
        self.pages: dict[str, dict] = {}
        self.cleaned: list[str] = []
        self.requests = []
        self.limit = None

    def put(self, path, areas, status=200, canonical=None):
        self.pages[f"{ROOT}{path}"] = {"areas": areas, "status": status, "canonical": canonical}

    def status(self, path, status):
        self.pages[f"{ROOT}{path}"]["status"] = status

    def crawl_pages(self, request):
        self.requests.append(request)
        known = {page.url: page.content_hash for page in request.known_pages}
        urls = [request.url] if request.max_pages == 1 else list(self.pages)[: self.limit or request.max_pages]
        for url in urls:
            page = self.pages.get(url)
            if page is None or page["status"] != 200:
                status = page["status"] if page else 404
                yield CrawledPage(url=url, text="", status_code=status, skip_reason="Unavailable", requested_url=url)
                continue
            if page.get("unclean"):
                yield CrawledPage(url=url, text="", status_code=200, skip_reason="Cleaned content is unavailable", requested_url=url)
                continue
            digest = hashlib.sha256(repr(page["areas"]).encode()).hexdigest()
            shown = page["canonical"] or url
            if known.get(shown) == digest:
                yield CrawledPage(url=shown, text="", status_code=200, content_hash=digest, unchanged=True, requested_url=url)
                continue
            self.cleaned.append(url)
            areas = [CrawledArea(id=name, heading=name.title(), text=text) for name, text in page["areas"].items()]
            yield CrawledPage(
                url=shown, text="\n".join(page["areas"].values()), status_code=200, title=url.rsplit("/", 1)[-1],
                content_hash=digest, areas=areas, requested_url=url,
            )


def memory_locks():
    held: dict[str, Lock] = {}

    def lock(key, *, blocking_timeout, **_):
        mutex = held.setdefault(key, Lock())
        return SimpleNamespace(
            acquire=lambda **_: mutex.acquire(timeout=blocking_timeout),
            owned=mutex.locked, reacquire=mutex.locked, release=mutex.release,
        )

    return SimpleNamespace(lock=lock)


class Brain:
    def __init__(self, backend, monkeypatch):
        self.uri = os.environ["PROGRESSIVE_POSTGRES_TEST_URI"]
        self.original = _configure_postgres(self.uri)
        self.id = "sync" + uuid4().hex[:10]
        self.backend = backend
        self.site = Site()
        self.ingested: list[str] = []
        self.failing: set[str] = set()
        self.data, self.graph = DataAdapter(), GraphAdapter()
        self.data.add_client(self._data_client(backend))
        from src.lib.postgresql.networkx_client import NetworkXGraphClient

        self.graph.add_client(NetworkXGraphClient())
        self._wire(monkeypatch)

    def _data_client(self, backend):
        if backend == "postgres":
            from src.lib.postgresql.data import PostgreSQLDataClient

            return PostgreSQLDataClient()
        from pymongo import MongoClient as PyMongoClient
        from src.lib.mongo.client import MongoClient

        client = MongoClient.__new__(MongoClient)
        client._ingest_group_ready, client._conflicts_ready = set(), set()
        client.client = PyMongoClient(os.environ["INGEST_TEST_MONGO_URI"], serverSelectionTimeoutMS=3000)
        self.mongo = client.client
        return client

    def _wire(self, monkeypatch):
        from src.services.data import main as data_main
        from src.services.kg_agent import main as kg_main
        from src.workers.tasks import ingestion

        locks = memory_locks()
        monkeypatch.setattr(source_revision_lock, "_redis_client", lambda: locks)
        monkeypatch.setenv("PROGRESSIVE_INGESTION_ENABLED", "1")
        monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
        monkeypatch.setattr(data_main.data_adapter, "data", self.data.data)
        monkeypatch.setattr(ingestion, "data_adapter", self.data)
        monkeypatch.setattr(ingestion, "graph_adapter", self.graph)
        monkeypatch.setattr(kg_main, "graph_adapter", self.graph)
        embeddings, vectors, cache = MagicMock(), MagicMock(), MagicMock()
        embeddings.embed_text.side_effect = lambda text: Vector(id=str(uuid4()), embeddings=[0.1], metadata={})
        vectors.add_vectors.side_effect = lambda items, *args, **kwargs: [item.id for item in items]
        cache.get_task.return_value = None
        cache.get.return_value = None
        for name, value in (("embeddings_adapter", embeddings), ("vector_store_adapter", vectors), ("cache_adapter", cache)):
            monkeypatch.setattr(ingestion, name, value)

        def ingest(args, task_id, headers=None):
            payload = args[0]
            text = payload["data"]["text_data"]
            self.ingested.append(text)
            if any(word in text for word in self.failing):
                ingest_manifest.update_section(self.id, task_id, "failed", "failed", error="provider down")
                return
            before = {str(chunk.id) for chunk in self.chunks()}
            task = SimpleNamespace(request=SimpleNamespace(id=task_id, headers=headers, delivery_info=None, retries=0))
            ingestion._ingest_data(task, payload)
            for chunk in self.chunks():
                if str(chunk.id) not in before:
                    self.add_fact(chunk)

        monkeypatch.setattr(ingestion.ingest_data, "apply_async", ingest)
        monkeypatch.setattr(
            ingestion.finalize_url_sync, "apply_async",
            lambda args: url_sync.finalize_sync(args[0]["brain_id"], args[0]["import_id"], self.data, self.graph),
        )

        monkeypatch.setattr(
            ingestion.undo_url_sync, "apply_async",
            lambda args: sync_undo.undo_sync(args[0]["brain_id"], args[0]["import_id"], self.data, self.graph),
        )

    def undo(self, run):
        sync_undo.request_undo(self.id, run["task_id"])
        return self.snapshot(run["task_id"])["sync"]["undo"]

    def add_fact(self, *chunks):
        name = "fact-" + "-".join(str(chunk.id)[:12] for chunk in chunks)
        left, right = self.graph.add_nodes([
            Node(uuid=f"{name}-a", name=f"{name}-a", labels=["TOPIC"]),
            Node(uuid=f"{name}-b", name=f"{name}-b", labels=["VALUE"]),
        ], self.id)
        self.graph.add_relationship(left, Predicate(
            uuid=name, name="STATES", description=chunks[0].text,
            properties={"source_chunk_ids": [str(chunk.id) for chunk in chunks]},
        ), right, self.id)
        return name

    def chunks(self, current=False):
        found, _ = self.data.get_text_chunks(brain_id=self.id, limit=500)
        return [chunk for chunk in found if not current or url_sync._is_current(chunk)]

    def texts(self):
        return sorted(chunk.text for chunk in self.chunks(current=True))

    def open_facts(self):
        ids = [str(chunk.id) for chunk in self.chunks()]
        _, triples = self.graph.nodes_and_edges_citing(self.id, ids, [])
        return sorted(
            triple[1].description for triple in triples
            if not ((triple[1].properties or {}).get("invalid_at") or (triple[1].properties or {}).get("valid_to"))
        )

    def ask(self, question):
        from src.core.saving.history_intent import lexical_history_decision
        from src.core.saving.source_passages import screen_passage_hits
        from src.services.api.controllers.retrieve import _fact_predicates_allowed

        history = bool(lexical_history_decision(question))
        chunks = self.chunks()
        hits = [(str(chunk.id), 1.0, chunk.text) for chunk in chunks]
        _, triples = self.graph.nodes_and_edges_citing(self.id, [hit[0] for hit in hits], [])
        return (
            [text for _, _, text in screen_passage_hits(self.data, self.id, hits, include_history=history)],
            [triple[1].description for triple in triples
             if _fact_predicates_allowed(triple[1], None, include_history=history)],
        )

    def sync(self, source="site-1", dispatch=True, **extra):
        import_id = "import-" + uuid4().hex[:10]
        args = {"brain_id": self.id, "url": ROOT, "max_pages": 50, "source_id": source, "sync": True, "progressive": True, "skip_enrichment": True, **extra}
        url_sync.plan_sync(self.id, import_id, args, self.site)
        url_sync.request_finalize(self.id, import_id)
        if dispatch:
            self.dispatch(import_id)
        return self.snapshot(import_id)

    def staged_sync(self, monkeypatch, lock_dir, source="site-1"):
        from src.core import instances
        from src.core.saving import ingest_runtime, ingest_staging
        from src.core.saving.ingest_worker import dispatch_staged_source
        from src.workers.tasks import ingestion

        monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
        monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(lock_dir))
        monkeypatch.setattr(instances, "crawler_adapter", self.site)

        def run(task):
            def queued(args, task_id, headers=None):
                self.ingested.append(task.name)
                request = SimpleNamespace(id=task_id, headers=headers, delivery_info=None, retries=0)
                task.run.__func__(SimpleNamespace(request=request), args[0])
            return queued

        monkeypatch.setattr(ingestion.ingest_url, "apply_async", run(ingestion.ingest_url))
        monkeypatch.setattr(ingestion.ingest_data, "apply_async", run(ingestion.ingest_data))

        def enqueue_reference(name, kwargs=None, task_id=None, headers=None, **_ignored):
            from src.core.saving.ingest_worker import _load_staged_message

            message = _load_staged_message(
                kwargs["brain_id"], kwargs["root_id"], kwargs["unit_id"]
            )
            payload = {**message["payload"], "brain_id": kwargs["brain_id"]}
            task = (
                ingestion.ingest_url
                if message.get("kind") == "url_discovery"
                else ingestion.ingest_data
            )
            run(task)([payload], task_id, headers)

        monkeypatch.setattr(
            "src.workers.app.ingestion_app.send_task",
            enqueue_reference,
        )
        import_id = "staged-" + uuid4().hex[:10]
        payload = {"url": ROOT, "max_pages": 50, "source_id": source, "sync": True, "progressive": True, "skip_enrichment": True}
        unit = ingest_staging.create_run(
            self.id, import_id, message={"kind": "url_discovery", "payload": payload}, discovery=True)
        dispatch_staged_source(self.id, import_id, unit)
        self.dispatch(import_id)
        for _ in range(3):
            ingest_runtime.recover_brain(self.id, self.data.data, MagicMock(), self.graph.graph)
        return self.snapshot(import_id)

    def plain(self):
        import_id = "import-" + uuid4().hex[:10]
        ingest_manifest.create_manifest(self.id, import_id, list(self.site.crawl_pages(SimpleNamespace(
            known_pages=[], max_pages=50, url=ROOT))), {"skip_enrichment": True})
        self.dispatch(import_id)
        return self.snapshot(import_id)

    def dispatch(self, import_id):
        while True:
            pending = [row["_id"] for row in ingest_manifest.sections_collection(self.id).find(
                {"import_id": import_id, "status": "pending"})]
            if not pending or not ingest_manifest.dispatch_sections(self.id, import_id, pending):
                return

    def snapshot(self, import_id):
        return ingest_manifest.manifest_snapshot(self.id, import_id)

    def close(self):
        _drop_brain(self.uri, self.id)
        _restore_postgres(self.original)
        if self.backend == "mongo":
            self.mongo.drop_database(self.id)
            self.mongo.close()
