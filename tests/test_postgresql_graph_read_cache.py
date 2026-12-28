import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from src.adapters.graph import GraphAdapter
from src.core.intent.service import recall_facts
from src.lib.postgresql import graph_store
from src.lib.postgresql.graph_store import PostgreSQLGraphStore, _BrainGraph
from src.lib.postgresql.networkx_client import NetworkXGraphClient


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(
        graph_store.config.postgresql, "validate_credentials", lambda: None
    )
    store = PostgreSQLGraphStore()
    monkeypatch.setattr(store, "_ensure_brain_schema", lambda brain_id: None)
    return store


def populated(brain_id):
    brain = _BrainGraph(brain_id)
    brain.graph.add_node("a", name="Acme", labels=["ORG"])
    for i in range(20):
        uid = f"b{i}"
        brain.graph.add_node(uid, name=f"Renewal {i}", labels=["EVENT"])
        brain.graph.add_edge(
            "a",
            uid,
            key=f"r{i}",
            uuid=f"r{i}",
            rel_type="RENEWAL",
            description=f"Acme renewal {i} is due Friday.",
        )
    return brain


def attach_count_cursor(monkeypatch, store, calls, *, on_count=None):
    class Cursor:
        def execute(self, sql, *args):
            self.sql = sql
            calls.append((self.brain_id, sql))
            if on_count and "COUNT(*)" in sql:
                on_count(self.brain_id)

        def fetchone(self):
            brain = store._brains[self.brain_id]
            if "COUNT(*)" in self.sql:
                state = brain.state()
                return state[:2] if "kg_nodes" in self.sql else state[2:]
            return (False, 1) if "kg_nodes" in self.sql else (1,)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class Connection:
        def __init__(self, brain_id):
            self.brain_id = brain_id

        def cursor(self, **kwargs):
            cur = Cursor()
            cur.brain_id = self.brain_id
            return cur

        def commit(self):
            pass

    @contextmanager
    def borrow(brain_id):
        yield Connection(brain_id)

    monkeypatch.setattr(
        graph_store, "get_brain_pool", lambda brain_id, **_kwargs: brain_id
    )
    monkeypatch.setattr(graph_store, "borrow", borrow)
    monkeypatch.setattr(store, "_connection", borrow)


def counts(calls):
    return [entry for entry in calls if "COUNT(*)" in entry[1]]


def test_recall_checks_counts_once_despite_candidates_and_elapsed_ttl(
    store, monkeypatch
):
    from src.services.api.controllers import retrieve as controller

    store._brains["a"] = populated("a")
    calls = []
    attach_count_cursor(monkeypatch, store, calls)
    # Force the TTL to expire between graph helper calls; the request scope must
    # still reuse its first successfully validated graph.
    monkeypatch.setattr(graph_store, "_GRAPH_COUNTS_TTL_SECONDS", 0)
    monkeypatch.setattr(
        controller, "_seed_nodes_for_text", lambda *_: [("a", 0.1, "Acme")]
    )
    client = NetworkXGraphClient.__new__(NetworkXGraphClient)
    client._store = store
    monkeypatch.setattr(client, "search_nodes_bm25", lambda *_, **__: [])
    adapter = GraphAdapter()
    adapter.add_client(client)
    result = recall_facts(
        question="What do we know about Acme renewal?",
        brain_id="a",
        graph=adapter,
        data=None,
    )
    assert result.no_match is False
    assert len(result.facts) > 1
    assert len(counts(calls)) == 2  # one pair, not per keyword, seed or fact
    # A new recall is not pinned to the previous request.
    recall_facts(question="Acme renewal", brain_id="a", graph=adapter, data=None)
    assert len(counts(calls)) == 4


def test_ttl_and_write_invalidation(store, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(graph_store.time, "monotonic", lambda: now[0])
    brain = populated("a")
    store._brains["a"] = brain
    calls = []
    attach_count_cursor(monkeypatch, store, calls)
    assert store.get_brain("a") is brain
    for _ in range(50):
        assert store.get_brain("a") is brain
    assert len(counts(calls)) == 2
    now[0] += graph_store._GRAPH_COUNTS_TTL_SECONDS + 0.1
    assert store.get_brain("a") is brain
    assert len(counts(calls)) == 4
    store.merge_node("a", ["ORG"], {"uuid": "a"}, {"name": "Acme updated"})
    assert store.get_brain("a").node_data("a")["name"] == "Acme updated"
    assert len(counts(calls)) == 8
    store.invalidate_brain("a")
    fresh = populated("a")
    reload = MagicMock(return_value=fresh)
    monkeypatch.setattr(store, "_reload_brain_locked", reload)
    assert store.get_brain("a") is fresh
    reload.assert_called_once_with("a")


def test_different_brains_do_not_wait_for_slow_count(store, monkeypatch):
    store._brains.update(a=populated("a"), b=populated("b"))
    started = threading.Event()
    release = threading.Event()
    calls = []

    def block_a(brain_id):
        if brain_id == "a":
            started.set()
            assert release.wait(5)

    attach_count_cursor(monkeypatch, store, calls, on_count=block_a)
    with ThreadPoolExecutor(max_workers=3) as pool:
        a = pool.submit(store.get_brain, "a")
        try:
            assert started.wait(3)
            same_brain = pool.submit(store.get_brain, "a")
            other_brain = pool.submit(store.get_brain, "b")
            assert other_brain.result(timeout=2).brain_id == "b"
            assert not same_brain.done()
        finally:
            release.set()
        assert a.result(timeout=3) is same_brain.result(timeout=3)
    assert len([row for row in counts(calls) if row[0] == "a"]) == 2
    assert len([row for row in counts(calls) if row[0] == "b"]) == 2


def test_read_scope_resets_after_error_and_is_brain_local(store, monkeypatch):
    store._brains.update(a=populated("a"), b=populated("b"))
    calls = []
    attach_count_cursor(monkeypatch, store, calls)
    monkeypatch.setattr(graph_store, "_GRAPH_COUNTS_TTL_SECONDS", 0)
    with pytest.raises(RuntimeError), store.read_scope("a"):
        assert store.get_brain("a").brain_id == "a"
        assert store.get_brain("b").brain_id == "b"
        assert store.get_brain("a").brain_id == "a"
        raise RuntimeError("request failed")
    assert len(counts(calls)) == 4
    assert store.get_brain("a").brain_id == "a"
    assert len(counts(calls)) == 6


def test_distinct_cold_brains_can_reload_concurrently(store, monkeypatch):
    loading = threading.Event()
    release = threading.Event()

    def reload(brain_id):
        if brain_id == "a":
            loading.set()
            assert release.wait(5)
        brain = populated(brain_id)
        store._brains[brain_id] = brain
        return brain

    monkeypatch.setattr(store, "_reload_brain_locked", reload)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(store.get_brain, "a")
        try:
            assert loading.wait(3)
            b = pool.submit(store.get_brain, "b")
            assert b.result(timeout=2).brain_id == "b"
        finally:
            release.set()
        assert a.result(timeout=3).brain_id == "a"


def test_batch_hydration_matches_point_lookup_including_aliases(store, monkeypatch):
    brain = populated("a")
    brain.graph["a"]["b0"]["r0"]["uuid"] = "legacy-r0"
    store._brains["a"] = brain
    calls = []
    attach_count_cursor(monkeypatch, store, calls)
    client = NetworkXGraphClient.__new__(NetworkXGraphClient)
    client._store = store
    ids = ["r0", "legacy-r0", "r1", "b2", "a", "missing"]
    expected = {uid: row for uid in ids if (row := client.get_fact_record(uid, "a"))}
    assert client.get_fact_records(ids, "a") == expected
