"""Publication leases exclude a second host and reject a stale fence."""

from types import SimpleNamespace

import pytest

from src.core.saving import ingest_access_gate as gate


class _MemoryGates:
    def __init__(self):
        self.rows = {}

    def find_one(self, query):
        return self.rows.get(query["_id"])

    def update_one(self, query, update, upsert=False):
        row = self.rows.get(query["_id"])
        if row is None and upsert:
            row = {"_id": query["_id"], **update.get("$setOnInsert", {})}
            self.rows[query["_id"]] = row
            return SimpleNamespace(modified_count=1)
        if row is None:
            return SimpleNamespace(modified_count=0)
        if "revision" in query and row.get("revision") != query["revision"]:
            return SimpleNamespace(modified_count=0)
        row.update(update.get("$set", {}))
        return SimpleNamespace(modified_count=1)


@pytest.fixture
def gates(monkeypatch):
    store = _MemoryGates()
    monkeypatch.setattr(gate, "_gates", lambda brain_id: store)
    monkeypatch.setenv("INGEST_PUBLICATION_LEASE_SECONDS", "30")
    return store


def test_second_publisher_cannot_enter_while_lease_is_held(gates):
    with gate.publication_gate("brain", "root"):
        with pytest.raises(gate.BrainPublicationBusy):
            with gate.publication_gate("brain", "other"):
                pass
        with pytest.raises(gate.BrainPublicationBusy):
            with gate.brain_access("brain"):
                pass


def test_expired_lease_lets_the_same_run_recover_and_blocks_the_old_fence(gates):
    fence = None
    with pytest.raises(RuntimeError, match="publisher died"):
        with gate.publication_gate("brain", "root") as fence:
            gates.rows["publication"]["lease_expires_at"] = 0
            with pytest.raises(gate.PublicationFenceLost):
                gate.assert_publication_fence("brain")
            raise RuntimeError("publisher died")

    with gate.publication_gate("brain", "root") as recovered:
        gate.assert_publication_fence("brain")
        assert recovered > fence


def test_stale_fence_cannot_commit_after_recovery(gates):
    with pytest.raises(RuntimeError, match="publisher died"):
        with gate.publication_gate("brain", "root"):
            stale = gate.current_publication_fence()
            gates.rows["publication"]["lease_expires_at"] = 0
            raise RuntimeError("publisher died")

    with gate.publication_gate("brain", "root"):
        token = gate._publication_fence.set(stale)
        try:
            with pytest.raises(gate.PublicationFenceLost):
                gate.assert_publication_fence("brain")
        finally:
            gate._publication_fence.reset(token)
