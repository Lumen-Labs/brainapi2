from contextlib import contextmanager
from unittest.mock import MagicMock

from src.lib.postgresql import graph_store
from src.lib.postgresql.graph_store import PostgreSQLGraphStore, _BrainGraph
from src.lib.postgresql.networkx_client import NetworkXGraphClient


class TrackingNode(dict):
    def __init__(self, data, seen, held):
        super().__init__(data)
        self._seen = seen
        self._held = held

    def clear(self):
        self._seen.append(self._held["inside"])
        return super().clear()


def test_update_node_acquires_brain_lock_when_updating_cached_graph(monkeypatch):
    monkeypatch.setattr(
        graph_store.config.postgresql, "validate_credentials", lambda: None
    )
    store = PostgreSQLGraphStore()
    monkeypatch.setattr(store, "ensure_database", lambda brain_id: None)
    brain = _BrainGraph("brain-a")
    brain.graph.add_node("n1", name="Old", labels=["ORG"], description="keep")
    store._brains["brain-a"] = brain
    monkeypatch.setattr(store, "get_brain", lambda brain_id: store._brains[brain_id])
    monkeypatch.setattr(store, "_persist_node", lambda *args, **kwargs: None)
    monkeypatch.setattr(store, "_invalidate_graph_counts", lambda brain_id: None)

    held = {"inside": False, "acquired": False}
    original_lock = store._brain_lock

    @contextmanager
    def tracking_lock(brain_id):
        lock = original_lock(brain_id)
        with lock:
            held["inside"] = True
            held["acquired"] = brain_id == "brain-a"
            try:
                yield lock
            finally:
                held["inside"] = False

    monkeypatch.setattr(store, "_brain_lock", tracking_lock)

    seen_under_lock = []
    brain.graph._node["n1"] = TrackingNode(
        brain.graph.nodes["n1"], seen_under_lock, held
    )

    client = NetworkXGraphClient.__new__(NetworkXGraphClient)
    client._store = store
    monkeypatch.setattr(
        client,
        "get_by_uuid",
        lambda uuid, brain_id: MagicMock(properties={"name": "Old"}),
    )

    updated = client.update_node("n1", "brain-a", new_name="New")

    assert held["acquired"] is True
    assert seen_under_lock == [True]
    assert updated is not None
    assert updated.name == "New"
    assert brain.graph.nodes["n1"]["name"] == "New"
