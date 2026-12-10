import json
import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest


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
    "PIPELINE_MODE": "accurate",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)


class RelGraph:
    def __init__(self):
        self.edges = {}
        self.nodes = {}
        self.removed = []

    def check_node_existence(self, uuid, name, labels, brain_id="default"):
        return True

    def add_nodes(self, nodes, brain_id="default", identification_params=None, metadata=None):
        for node in nodes:
            self.nodes[node.uuid] = node
        return list(nodes)

    def add_relationship(self, subject, predicate, to_object, brain_id="default"):
        uuid = predicate.uuid
        self.edges[uuid] = (subject, predicate, to_object)
        self.nodes.setdefault(subject.uuid, subject)
        self.nodes.setdefault(to_object.uuid, to_object)
        return "ok"

    def get_triples_by_uuid(self, uuids, brain_id="default"):
        found = []
        for uuid in uuids:
            if uuid in self.edges:
                found.append(self.edges[uuid])
        return found

    def remove_relationships(self, relationships, brain_id="default"):
        deleted = []
        for _subject, pred, _obj in relationships:
            uuid = getattr(pred, "uuid", None)
            if uuid is None and isinstance(pred, dict):
                uuid = pred.get("uuid")
            if uuid in self.edges:
                deleted.append(self.edges.pop(uuid))
                self.removed.append(uuid)
        return deleted

    def get_neighbors(self, uuids, brain_id="default"):
        return {}

    def refresh_hub_bridges_for_entities(self, uuids, brain_id="default"):
        return 0

    def rebuild_hub_bridge_index(self, brain_id="default"):
        return 0


class _MemoryCollection:
    def __init__(self, documents):
        self.documents = documents

    def find_one(self, query):
        row = self.documents.get(query.get("_id"))
        if row is None:
            return None
        if any(row.get(key) != value for key, value in query.items() if key != "_id"):
            return None
        return row.copy()

    def update_one(self, query, update, upsert=False):
        task_id = query["_id"]
        if upsert:
            self.documents.setdefault(task_id, {"_id": task_id, **update.get("$setOnInsert", {})})
        row = self.documents[task_id]
        if "revision" in query and row.get("revision") != query["revision"]:
            return SimpleNamespace(modified_count=0)
        row.update(update.get("$set", {}))
        return SimpleNamespace(modified_count=1)

    def find(self, query):
        return [row.copy() for row in self.documents.values()]


def _relationship(uuid, name, tail_id, tip_id, chunk="chunk-1"):
    return {
        "uuid": uuid,
        "name": name,
        "flow_key": f"flow-{uuid}",
        "description": f"{name} {tail_id} {tip_id}",
        "tail": {"uuid": tail_id, "name": tail_id.title(), "type": "PERSON"},
        "tip": {"uuid": tip_id, "name": tip_id.title(), "type": "ORG"},
        "properties": {"source_chunk_ids": [chunk]},
    }


def _persist_args(chunk="chunk-1"):
    return {
        "brain_id": "brain",
        "parent_task_id": "ingest-1",
        "relationships": [
            _relationship("rel-1", "WORKS_AT", "alice", "acme", chunk),
            _relationship("rel-2", "FOUNDED", "bob", "acme", chunk),
        ],
    }


def _run_persist(args, task_id="persist-1"):
    from src.workers.tasks import ingestion as ingestion_mod

    request = MagicMock()
    request.id = task_id
    request.headers = {}
    bound = type("Bound", (), {"request": request})()
    return ingestion_mod.process_architect_relationships.run.__func__(bound, args)


def _succeed_rel_vectors(_self, rel, brain_id):
    rel.properties = {**(rel.properties or {}), "v_id": f"v-{rel.uuid}"}
    return rel.uuid, f"v-{rel.uuid}"


def _patch_persist(monkeypatch, graph, rel_vectors=_succeed_rel_vectors):
    from src.workers.tasks import ingestion as ingestion_mod

    store = {}

    def fake_get(key, brain_id="default"):
        return store.get((key, brain_id))

    def fake_set(key, value, brain_id="default", expires_in=None):
        store[(key, brain_id)] = value
        return True

    monkeypatch.setattr(ingestion_mod, "graph_adapter", graph)
    monkeypatch.setattr(
        ingestion_mod.IngestionManager, "process_rel_vectors", rel_vectors
    )
    monkeypatch.setattr(ingestion_mod, "_assign_relationship_interval", lambda *a, **k: None)
    monkeypatch.setattr(
        ingestion_mod, "_invalidate_superseded_relationships", lambda *a, **k: None
    )
    monkeypatch.setattr(ingestion_mod, "_relationship_neighbor_map", lambda *a, **k: {})
    monkeypatch.setattr(ingestion_mod, "_resolve_relationship_entities", lambda *a, **k: None)
    monkeypatch.setattr(ingestion_mod, "_normalize_relationship_dates", lambda *a, **k: None)
    monkeypatch.setattr(
        "src.core.saving.conflicts.maybe_detect_after_ingest", lambda *a, **k: None
    )
    monkeypatch.setattr("src.core.saving.ingest_effects.remember", lambda *a, **k: None)
    cache = MagicMock()
    cache.get.side_effect = fake_get
    cache.set.side_effect = fake_set
    monkeypatch.setattr(ingestion_mod, "cache_adapter", cache)
    vectors = MagicMock()
    vectors.get_by_ids.return_value = []
    vectors.search_vectors.return_value = []
    vectors.remove_vectors.return_value = None
    monkeypatch.setattr(ingestion_mod, "vector_store_adapter", vectors)
    return store


def test_embedding_timeout_retries_item_instead_of_failing_unit(monkeypatch):
    from src.workers.tasks import ingestion as ingestion_mod

    graph = RelGraph()
    started = {"rel-2": None}

    def slow_then_ok(self, rel, brain_id):
        if rel.uuid == "rel-2":
            started["rel-2"] = time.monotonic()
            time.sleep(0.12)
        return _succeed_rel_vectors(self, rel, brain_id)

    _patch_persist(monkeypatch, graph, slow_then_ok)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS", 0.08)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES", 1)

    result = _run_persist(_persist_args())

    assert result == "persist-1"
    assert set(graph.edges) == {"rel-1", "rel-2"}
    assert started["rel-2"] is not None


def test_item_error_midway_rolls_back_and_retry_is_idempotent(monkeypatch):
    graph = RelGraph()
    fail_once = {"done": False}

    def fail_second(self, rel, brain_id):
        if rel.uuid == "rel-2" and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("injected persist failure")
        return _succeed_rel_vectors(self, rel, brain_id)

    store = _patch_persist(monkeypatch, graph, fail_second)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)

    with pytest.raises(RuntimeError, match="relationship persistence failures"):
        _run_persist(_persist_args())

    assert graph.edges == {}
    assert "rel-1" in graph.removed
    payload = json.loads(store[("task:ingest-1", "brain")])
    assert payload["status"] in {"partial_failed", "failed"}
    assert payload["errors"]
    assert any("injected persist failure" in item.get("message", "") for item in payload["errors"])

    result = _run_persist(_persist_args(), task_id="persist-2")

    assert result == "persist-2"
    assert set(graph.edges) == {"rel-1", "rel-2"}
    assert list(graph.edges).count("rel-1") == 1
    assert list(graph.edges).count("rel-2") == 1


def test_staged_unit_retry_drops_orphans_and_does_not_duplicate(monkeypatch):
    from src.adapters.graph import GraphAdapter
    from src.core.saving import ingest_cancellation as cancellation
    from src.core.saving import ingest_staging, ingest_worker
    from src.workers.tasks import ingestion as ingestion_mod

    documents = {}
    store = _MemoryCollection(documents)
    monkeypatch.setenv("INGESTION_CANCELLATION_ENABLED", "1")
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setattr(
        cancellation,
        "_runs",
        lambda brain_id: store if brain_id == "brain" else Mock(
            find_one=Mock(return_value=None), find=Mock(return_value=[]),
        ),
    )

    live = RelGraph()
    adapter = GraphAdapter()
    adapter.add_client(live)
    fail_once = {"done": False}

    def fail_second(self, rel, brain_id):
        if rel.uuid == "rel-2" and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("injected persist failure")
        return _succeed_rel_vectors(self, rel, brain_id)

    status_store = _patch_persist(monkeypatch, adapter, fail_second)
    monkeypatch.setattr(ingestion_mod, "graph_adapter", adapter)

    committed = []

    def fake_commit(brain, root, unit, attempt, operations):
        committed.append(list(operations))
        return True

    monkeypatch.setattr(ingest_worker, "commit_output", fake_commit)

    unit_id = ingest_staging.create_run(
        "brain", "root", message={"payload": {}, "kind": "source"}
    )
    published = {"chunk": None}

    def process():
        published["chunk"] = "chunk-new"
        try:
            return _run_persist(_persist_args("chunk-new"))
        except Exception:
            published["chunk"] = None
            raise

    with pytest.raises(RuntimeError, match="relationship persistence failures"):
        ingest_worker.execute_staged_unit("brain", "root", unit_id, process)

    assert published["chunk"] is None
    assert live.edges == {}
    assert committed == []
    unit = documents["root"]["units"][unit_id]
    assert unit["state"] == "pending"
    assert unit["failures"] == 1

    assert ingest_worker.execute_staged_unit("brain", "root", unit_id, process)

    assert published["chunk"] == "chunk-new"
    assert live.edges == {}
    assert len(committed) == 1
    rel_ops = [
        operation
        for operation in committed[0]
        if operation.get("adapter") == "graph"
        and operation.get("method") == "add_relationship"
    ]
    uuids = [operation["args"]["predicate"]["uuid"] for operation in rel_ops]
    assert sorted(uuids) == ["rel-1", "rel-2"]
    assert len(uuids) == len(set(uuids))
    payload = json.loads(status_store[("task:ingest-1", "brain")])
    assert payload.get("errors")
    assert any("injected persist failure" in item.get("message", "") for item in payload["errors"])
