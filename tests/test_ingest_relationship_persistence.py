import json
import os
import threading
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


class RelVectors:
    def __init__(self):
        self.ids = set()
        self.by_store = {"relationships": set(), "nodes": set()}
        self.removed = []

    def add_vectors(self, vectors, store="relationships", brain_id="default"):
        ids = []
        for vector in vectors:
            vid = getattr(vector, "id", None)
            if vid is None:
                vid = f"v-{len(self.ids)}"
            self.ids.add(vid)
            self.by_store.setdefault(store, set()).add(vid)
            ids.append(vid)
        return ids

    def remove_vectors(self, ids, store="relationships", brain_id="default"):
        for vid in ids:
            self.ids.discard(vid)
            self.by_store.setdefault(store, set()).discard(vid)
            self.removed.append((vid, store))
        return None

    def get_by_ids(self, ids, store="relationships", brain_id="default", consistency_level=None):
        del consistency_level
        found = []
        bucket = self.by_store.get(store, set())
        for vid in ids:
            key = str(vid)
            if key in self.ids or key in bucket:
                found.append(SimpleNamespace(id=key, embeddings=[0.1], metadata={}))
        return found

    def search_vectors(self, *args, **kwargs):
        return []


class RelGraph:
    def __init__(self, existing=None, track_existence=False):
        self.edges = {}
        self.nodes = dict(existing or {})
        self.preexisting = set(self.nodes)
        self.removed = []
        self.removed_nodes = []
        self.created_by_add_nodes = set()
        self.track_existence = track_existence
        self.fail_relationship = None

    def check_node_existence(self, uuid, name, labels, brain_id="default"):
        if not self.track_existence:
            return True
        return uuid in self.nodes

    def add_nodes(self, nodes, brain_id="default", identification_params=None, metadata=None):
        added = []
        for node in nodes:
            existed = node.uuid in self.nodes
            created = not existed
            self.nodes[node.uuid] = node
            if created:
                self.created_by_add_nodes.add(node.uuid)
            meta = dict(getattr(node, "metadata", None) or {})
            meta["_created_this_write"] = created
            node.metadata = meta
            added.append(node)
        return added

    def add_relationship(self, subject, predicate, to_object, brain_id="default"):
        uuid = predicate.uuid
        if self.fail_relationship == uuid:
            self.fail_relationship = None
            raise RuntimeError("injected persist failure")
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

    def remove_nodes(self, uuids, brain_id="default"):
        removed = []
        for uuid in uuids:
            node = self.nodes.pop(uuid, None)
            if node is not None:
                removed.append(node)
                self.removed_nodes.append(uuid)
        return removed

    def remove_orphan_nodes(self, uuids, brain_id="default"):
        connected = set()
        for subject, _pred, obj in self.edges.values():
            connected.add(getattr(subject, "uuid", None))
            connected.add(getattr(obj, "uuid", None))
        return self.remove_nodes(
            [uuid for uuid in uuids if uuid not in connected],
            brain_id,
        )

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


@pytest.fixture(autouse=True)
def _reset_embedding_slots():
    from src.workers.tasks import ingestion as ingestion_mod

    with ingestion_mod._embedding_slots_lock:
        ingestion_mod._embedding_slots = threading.BoundedSemaphore(
            ingestion_mod.EMBEDDING_MAX_WORKERS
        )
    yield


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


def _embed_rel(rel):
    return SimpleNamespace(
        id=f"rel:{rel.uuid}",
        embeddings=[0.1, 0.2, 0.3],
        metadata={"uuid": rel.uuid},
    )


def _embed_node(node):
    return SimpleNamespace(
        id=f"node:{node.uuid}",
        embeddings=[0.1, 0.2, 0.3],
        metadata={"uuid": node.uuid},
    )


def _write_rel_vector(vectors, rel, brain_id):
    vid = f"rel:{rel.uuid}"
    vectors.add_vectors([SimpleNamespace(id=vid)], store="relationships", brain_id=brain_id)
    rel.properties = {**(rel.properties or {}), "v_id": vid}
    return rel.uuid, vid


def _patch_persist(monkeypatch, graph, rel_vectors=None, vectors=None, node_vectors=None):
    from src.workers.tasks import ingestion as ingestion_mod

    store = {}
    if vectors is None:
        vectors = RelVectors()

    def default_rel_vectors(self, rel):
        return _embed_rel(rel)

    def default_node_vectors(self, node):
        return _embed_node(node)

    def fake_get(key, brain_id="default"):
        return store.get((key, brain_id))

    def fake_set(key, value, brain_id="default", expires_in=None):
        store[(key, brain_id)] = value
        return True

    monkeypatch.setattr(ingestion_mod, "graph_adapter", graph)
    monkeypatch.setattr(
        ingestion_mod.IngestionManager,
        "embed_rel_vector",
        rel_vectors or default_rel_vectors,
    )
    monkeypatch.setattr(
        ingestion_mod.IngestionManager,
        "embed_node_vector",
        node_vectors or default_node_vectors,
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
    monkeypatch.setattr(ingestion_mod, "vector_store_adapter", vectors)
    return store, vectors


def test_embedding_timeout_retries_item_instead_of_failing_unit(monkeypatch):
    from src.workers.tasks import ingestion as ingestion_mod

    graph = RelGraph()
    vectors = RelVectors()
    attempts = {"rel-2": 0}
    hang = threading.Event()

    def hang_forever_first(self, rel):
        if rel.uuid == "rel-2":
            attempts["rel-2"] += 1
            if attempts["rel-2"] == 1:
                hang.wait()
        return _embed_rel(rel)

    _patch_persist(monkeypatch, graph, hang_forever_first, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES", 1)

    try:
        started = time.monotonic()
        result = _run_persist(_persist_args())
        elapsed = time.monotonic() - started
        assert result == "persist-1"
        assert elapsed < 2.0
        assert set(graph.edges) == {"rel-1", "rel-2"}
        assert attempts["rel-2"] == 2
        assert "rel:rel-1" in vectors.by_store["relationships"]
        assert "rel:rel-2" in vectors.by_store["relationships"]
    finally:
        hang.set()


def test_item_error_midway_rolls_back_and_retry_is_idempotent(monkeypatch):
    graph = RelGraph()
    vectors = RelVectors()
    fail_once = {"done": False}

    def fail_second(self, rel):
        if rel.uuid == "rel-2" and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("injected persist failure")
        return _embed_rel(rel)

    store, vectors = _patch_persist(monkeypatch, graph, fail_second, vectors=vectors)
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


def test_vector_written_before_item_failure_is_rolled_back(monkeypatch):
    graph = RelGraph()
    graph.fail_relationship = "rel-2"
    vectors = RelVectors()

    store, vectors = _patch_persist(monkeypatch, graph, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)

    with pytest.raises(RuntimeError, match="relationship persistence failures"):
        _run_persist(_persist_args())

    assert graph.edges == {}
    assert "rel-1" in graph.removed
    assert "rel:rel-1" not in vectors.ids
    assert "rel:rel-2" not in vectors.ids
    assert ("rel:rel-1", "relationships") in vectors.removed
    assert ("rel:rel-2", "relationships") in vectors.removed
    payload = json.loads(store[("task:ingest-1", "brain")])
    assert any("injected persist failure" in item.get("message", "") for item in payload["errors"])


def test_newly_created_nodes_roll_back_preexisting_remain(monkeypatch):
    preexisting = SimpleNamespace(uuid="acme", name="Acme", labels=["ORG"])
    graph = RelGraph(existing={"acme": preexisting}, track_existence=True)
    graph.fail_relationship = "rel-2"
    vectors = RelVectors()

    store, vectors = _patch_persist(monkeypatch, graph, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)

    with pytest.raises(RuntimeError, match="relationship persistence failures"):
        _run_persist(_persist_args())

    assert graph.edges == {}
    assert "acme" in graph.nodes
    assert "alice" not in graph.nodes
    assert "bob" not in graph.nodes
    assert "alice" in graph.removed_nodes
    assert "bob" in graph.removed_nodes
    assert "acme" not in graph.removed_nodes
    assert "rel:rel-1" not in vectors.ids
    assert "rel:rel-2" not in vectors.ids
    assert "node:alice" not in vectors.ids
    payload = json.loads(store[("task:ingest-1", "brain")])
    assert any("injected persist failure" in item.get("message", "") for item in payload["errors"])


def test_node_embedding_timeout_skips_node_and_still_writes_edge(monkeypatch):
    from src.workers.tasks import ingestion as ingestion_mod

    graph = RelGraph(track_existence=True)
    vectors = RelVectors()
    attempts = {"alice": 0}
    hang = threading.Event()

    def hang_alice_then_fail(self, node):
        if node.uuid == "alice":
            attempts["alice"] += 1
            if attempts["alice"] == 1:
                hang.wait()
            raise RuntimeError("node embedding still unavailable")
        return _embed_node(node)

    _patch_persist(monkeypatch, graph, vectors=vectors, node_vectors=hang_alice_then_fail)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES", 1)

    try:
        started = time.monotonic()
        result = _run_persist(_persist_args())
        elapsed = time.monotonic() - started
        assert result == "persist-1"
        assert elapsed < 2.0
        assert set(graph.edges) == {"rel-1", "rel-2"}
        assert attempts["alice"] == 2
        assert "alice" not in graph.created_by_add_nodes
        assert "bob" in graph.created_by_add_nodes
        assert "acme" in graph.created_by_add_nodes
    finally:
        hang.set()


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

    def fail_second(self, rel):
        if rel.uuid == "rel-2" and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("injected persist failure")
        return _embed_rel(rel)

    vectors = RelVectors()
    status_store, _vectors = _patch_persist(
        monkeypatch, adapter, fail_second, vectors=vectors
    )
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


def test_rollback_does_not_delete_preexisting_rel_vector(monkeypatch):
    graph = RelGraph()
    graph.fail_relationship = "rel-2"
    vectors = RelVectors()
    vectors.add_vectors(
        [SimpleNamespace(id="rel:rel-1")], store="relationships", brain_id="brain"
    )

    store, vectors = _patch_persist(monkeypatch, graph, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)

    with pytest.raises(RuntimeError, match="relationship persistence failures"):
        _run_persist(_persist_args())

    assert "rel:rel-1" in vectors.ids
    assert ("rel:rel-1", "relationships") not in vectors.removed
    assert "rel:rel-2" not in vectors.ids
    assert ("rel:rel-2", "relationships") in vectors.removed
    payload = json.loads(store[("task:ingest-1", "brain")])
    assert any("injected persist failure" in item.get("message", "") for item in payload["errors"])


def test_abandoned_embedding_cannot_write_after_timeout(monkeypatch):
    from src.workers.tasks import ingestion as ingestion_mod

    graph = RelGraph()
    vectors = RelVectors()
    hang = threading.Event()

    def hang_forever(self, rel):
        if rel.uuid == "rel-2":
            hang.wait()
        return _embed_rel(rel)

    _patch_persist(monkeypatch, graph, hang_forever, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES", 0)

    try:
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="relationship persistence failures"):
            _run_persist(_persist_args())
        elapsed = time.monotonic() - started
        assert elapsed < 2.0
        assert "rel:rel-2" not in vectors.ids
        assert graph.edges == {}
    finally:
        hang.set()
        time.sleep(0.05)
        assert "rel:rel-2" not in vectors.ids


def test_relationship_embeddings_cap_concurrency_at_ten(monkeypatch):
    from src.workers.tasks import ingestion as ingestion_mod

    graph = RelGraph()
    vectors = RelVectors()
    current = {"n": 0}
    peak = {"n": 0}
    lock = threading.Lock()
    reached_cap = threading.Event()

    def slow_embed(self, rel):
        with lock:
            current["n"] += 1
            peak["n"] = max(peak["n"], current["n"])
            if current["n"] >= ingestion_mod.EMBEDDING_MAX_WORKERS:
                reached_cap.set()
        reached_cap.wait(timeout=2)
        time.sleep(0.05)
        with lock:
            current["n"] -= 1
        return _embed_rel(rel)

    with ingestion_mod._embedding_slots_lock:
        ingestion_mod._embedding_slots = threading.BoundedSemaphore(
            ingestion_mod.EMBEDDING_MAX_WORKERS
        )
    _patch_persist(monkeypatch, graph, slow_embed, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)

    args = _persist_args()
    args["relationships"] = [
        _relationship(f"rel-{i}", "WORKS_AT", f"person-{i}", f"org-{i}")
        for i in range(15)
    ]
    result = _run_persist(args)

    assert result == "persist-1"
    assert peak["n"] == ingestion_mod.EMBEDDING_MAX_WORKERS
    assert peak["n"] <= 10
    assert len(graph.edges) == 15
    thread, future, slot = ingestion_mod._start_embedding(lambda: None)
    try:
        assert thread.daemon
        future.result(timeout=1)
    finally:
        slot.release()


def test_hung_embeddings_never_exceed_ten_live_threads(monkeypatch):
    from src.workers.tasks import ingestion as ingestion_mod

    graph = RelGraph()
    vectors = RelVectors()
    hang = threading.Event()
    peak = {"n": 0}
    lock = threading.Lock()
    stop = threading.Event()

    def _live_embed_threads():
        return sum(
            1
            for thread in threading.enumerate()
            if thread.name == "ingest-embed" and thread.is_alive()
        )

    def hang_all(self, rel):
        live = _live_embed_threads()
        with lock:
            peak["n"] = max(peak["n"], live)
        hang.wait()
        return _embed_rel(rel)

    def sample():
        while not stop.wait(0.005):
            live = _live_embed_threads()
            with lock:
                peak["n"] = max(peak["n"], live)

    sampler = threading.Thread(target=sample, daemon=True, name="embed-cap-sample")
    sampler.start()

    with ingestion_mod._embedding_slots_lock:
        ingestion_mod._embedding_slots = threading.BoundedSemaphore(
            ingestion_mod.EMBEDDING_MAX_WORKERS
        )
    _patch_persist(monkeypatch, graph, hang_all, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES", 1)

    args = _persist_args()
    args["relationships"] = [
        _relationship(f"rel-{i}", "WORKS_AT", f"person-{i}", f"org-{i}")
        for i in range(15)
    ]
    try:
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="relationship persistence failures"):
            _run_persist(args)
        elapsed = time.monotonic() - started
        assert elapsed < 3.0
        assert peak["n"] <= ingestion_mod.EMBEDDING_MAX_WORKERS
        assert peak["n"] <= 10
        live = [
            thread
            for thread in threading.enumerate()
            if thread.name == "ingest-embed" and thread.is_alive()
        ]
        assert len(live) <= 10
        assert all(thread.daemon for thread in live)
    finally:
        stop.set()
        hang.set()


def test_abandoned_embedding_threads_are_daemon(monkeypatch, capsys):
    from src.workers.tasks import ingestion as ingestion_mod

    graph = RelGraph()
    vectors = RelVectors()
    hang = threading.Event()

    def hang_forever(self, rel):
        if rel.uuid == "rel-2":
            hang.wait()
        return _embed_rel(rel)

    with ingestion_mod._embedding_slots_lock:
        ingestion_mod._embedding_slots = threading.BoundedSemaphore(
            ingestion_mod.EMBEDDING_MAX_WORKERS
        )
    _patch_persist(monkeypatch, graph, hang_forever, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES", 0)

    try:
        with pytest.raises(RuntimeError, match="relationship persistence failures"):
            _run_persist(_persist_args())
        live = [
            thread
            for thread in threading.enumerate()
            if thread.name == "ingest-embed" and thread.is_alive()
        ]
        assert live
        assert all(thread.daemon for thread in live)
        captured = capsys.readouterr().out
        assert "abandoned ingest-embed" in captured
        assert "still running" in captured
    finally:
        hang.set()


def test_embedding_waits_when_slots_held_briefly(monkeypatch):
    from src.workers.tasks import ingestion as ingestion_mod

    graph = RelGraph()
    vectors = RelVectors()
    limiter = ingestion_mod._embedding_limiter()
    held = ingestion_mod.EMBEDDING_MAX_WORKERS
    for _ in range(held):
        assert limiter.acquire(blocking=False)

    released = threading.Event()

    def release_soon():
        time.sleep(0.15)
        for _ in range(held):
            limiter.release()
        released.set()

    threading.Thread(target=release_soon, daemon=True).start()
    _patch_persist(monkeypatch, graph, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES", 0)

    started = time.monotonic()
    result = _run_persist(_persist_args())
    elapsed = time.monotonic() - started

    assert result == "persist-1"
    assert set(graph.edges) == {"rel-1", "rel-2"}
    assert elapsed >= 0.1
    assert elapsed < 2.0
    assert released.wait(timeout=2)


def test_embedding_capacity_exhausted_when_slots_held_by_hung_threads(monkeypatch, capsys):
    from src.workers.tasks import ingestion as ingestion_mod

    hang = threading.Event()
    holders = []
    try:
        for _ in range(ingestion_mod.EMBEDDING_MAX_WORKERS):
            holders.append(ingestion_mod._start_embedding(lambda: hang.wait()))

        graph = RelGraph()
        vectors = RelVectors()
        store, _vectors = _patch_persist(monkeypatch, graph, vectors=vectors)
        monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
        monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS", 0.2)
        monkeypatch.setattr(ingestion_mod, "RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES", 0)

        started = time.monotonic()
        with pytest.raises(RuntimeError, match="relationship persistence failures"):
            _run_persist(_persist_args())
        elapsed = time.monotonic() - started
        assert elapsed < 2.0
        assert graph.edges == {}

        payload = json.loads(store[("task:ingest-1", "brain")])
        messages = [item.get("message", "") for item in payload["errors"]]
        assert messages
        assert all("embedding capacity exhausted" in msg for msg in messages)
        assert all("timed out" not in msg for msg in messages)
        assert any("10 abandoned embeddings still running" in msg for msg in messages)

        captured = capsys.readouterr().out
        assert "embedding capacity exhausted" in captured
        assert "10 abandoned embeddings still running" in captured
        assert len(holders) == ingestion_mod.EMBEDDING_MAX_WORKERS
    finally:
        hang.set()


def test_vector_lookup_error_is_not_tracked_for_rollback(monkeypatch, capsys):
    graph = RelGraph()
    graph.fail_relationship = "rel-2"
    vectors = RelVectors()

    def boom(ids, store="relationships", brain_id="default"):
        raise RuntimeError("vector store unavailable")

    vectors.get_by_ids = boom
    store, vectors = _patch_persist(monkeypatch, graph, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)

    with pytest.raises(RuntimeError, match="relationship persistence failures"):
        _run_persist(_persist_args())

    assert "rel:rel-1" in vectors.ids
    assert ("rel:rel-1", "relationships") not in vectors.removed
    captured = capsys.readouterr().out
    assert "not tracking for rollback" in captured
    payload = json.loads(store[("task:ingest-1", "brain")])
    assert payload["errors"]
    assert any("vector store unavailable" in item.get("message", "") for item in payload["errors"])


def test_rollback_skips_created_node_that_still_has_relationships(monkeypatch):
    graph = RelGraph(track_existence=True)
    graph.fail_relationship = "rel-2"
    orig_remove_rels = graph.remove_relationships

    def keep_alice_linked(relationships, brain_id="default"):
        deleted = orig_remove_rels(relationships, brain_id)
        alice = graph.nodes.get("alice")
        if alice is not None:
            other = SimpleNamespace(uuid="carol", name="Carol", labels=["PERSON"])
            pred = SimpleNamespace(uuid="other-rel", name="KNOWS")
            graph.nodes.setdefault("carol", other)
            graph.edges["other-rel"] = (alice, pred, other)
        return deleted

    graph.remove_relationships = keep_alice_linked
    vectors = RelVectors()
    store, vectors = _patch_persist(monkeypatch, graph, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)

    with pytest.raises(RuntimeError, match="relationship persistence failures"):
        _run_persist(_persist_args())

    assert "alice" in graph.nodes
    assert "alice" not in graph.removed_nodes
    assert "bob" in graph.removed_nodes
    assert "node:alice" in vectors.ids
    assert ("node:alice", "nodes") not in vectors.removed
    assert "node:bob" not in vectors.ids
    payload = json.loads(store[("task:ingest-1", "brain")])
    assert any("injected persist failure" in item.get("message", "") for item in payload["errors"])


def test_concurrent_node_create_is_not_rolled_back(monkeypatch):
    graph = RelGraph(track_existence=True)
    graph.fail_relationship = "rel-2"
    orig_add = graph.add_nodes

    def add_nodes_race(nodes, brain_id="default", identification_params=None, metadata=None):
        if "alice" not in graph.nodes:
            graph.nodes["alice"] = SimpleNamespace(
                uuid="alice", name="Alice", labels=["PERSON"]
            )
        return orig_add(nodes, brain_id, identification_params, metadata)

    graph.add_nodes = add_nodes_race
    vectors = RelVectors()
    store, vectors = _patch_persist(monkeypatch, graph, vectors=vectors)
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)

    with pytest.raises(RuntimeError, match="relationship persistence failures"):
        _run_persist(_persist_args())

    assert "alice" in graph.nodes
    assert "alice" not in graph.removed_nodes
    assert "bob" in graph.removed_nodes
    payload = json.loads(store[("task:ingest-1", "brain")])
    assert any("injected persist failure" in item.get("message", "") for item in payload["errors"])
