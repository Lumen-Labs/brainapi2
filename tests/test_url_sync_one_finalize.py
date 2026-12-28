from __future__ import annotations

import threading
import time

import pytest

from src.core.saving import ingest_manifest, url_sync
from test_url_sync_e2e import brain  # noqa: F401
from url_sync_harness import ROOT


def planned(brain, monkeypatch):
    with monkeypatch.context() as patched:
        patched.setattr(url_sync, "request_finalize", lambda *_: None)
        return brain.sync()["task_id"]


def finalize(brain, import_id):
    return url_sync.finalize_sync(brain.id, import_id, brain.data, brain.graph)


def test_a_long_final_step_runs_once_while_the_import_is_polled(brain, monkeypatch):  # noqa: F811
    import_id = planned(brain, monkeypatch)
    entered, go_on = threading.Event(), threading.Event()
    settle, settled, requested, outcomes = url_sync._settle_change, [], [], []

    def slow(*args, **kwargs):
        settled.append(args[4].page_key)
        entered.set()
        assert go_on.wait(30)
        return settle(*args, **kwargs)

    monkeypatch.setattr(url_sync, "_settle_change", slow)
    monkeypatch.setattr(url_sync, "FINALIZE_LEASE_SECONDS", 1.2)
    monkeypatch.setattr(url_sync, "FINALIZE_RETRY_SECONDS", 0)
    monkeypatch.setattr(url_sync, "request_finalize", lambda *args: requested.append(args))
    first = threading.Thread(target=lambda: outcomes.append(finalize(brain, import_id)))
    first.start()
    try:
        assert entered.wait(30)
        until = time.monotonic() + 3
        while time.monotonic() < until:
            assert brain.snapshot(import_id)["sync"]["state"] == "planned"
            assert finalize(brain, import_id) is None
            time.sleep(0.1)
        assert requested == []
        assert len(settled) == 1
    finally:
        go_on.set()
        first.join(60)
    assert outcomes == ["updated"]
    assert sorted(settled) == sorted(f"{ROOT}/p{index}" for index in range(1, 7))
    assert finalize(brain, import_id) == "updated"


def test_another_worker_takes_over_when_the_first_one_died(brain, monkeypatch):  # noqa: F811
    import_id = planned(brain, monkeypatch)
    manifests = ingest_manifest.collection(brain.id)
    requested = []
    monkeypatch.setattr(url_sync, "FINALIZE_RETRY_SECONDS", 0)
    with monkeypatch.context() as patched:
        patched.setattr(url_sync, "request_finalize", lambda *args: requested.append(args))
        lease = {"finalize_owner": "dead-worker", "finalize_lease_until": time.time() + 60}
        manifests.update_one({"_id": import_id}, {"$set": lease})
        assert finalize(brain, import_id) is None
        brain.snapshot(import_id)
        assert requested == []
        manifests.update_one({"_id": import_id}, {"$set": {"finalize_lease_until": time.time() - 1}})
        brain.snapshot(import_id)
        assert requested == [(brain.id, import_id)]
    assert finalize(brain, import_id) == "updated"


def test_a_failed_attempt_can_be_retried_straight_away(brain, monkeypatch):  # noqa: F811
    import_id = planned(brain, monkeypatch)
    with monkeypatch.context() as patched:
        def broken(*_, **__):
            raise RuntimeError("database went away")

        patched.setattr(url_sync, "_settle_change", broken)
        with pytest.raises(RuntimeError, match="database went away"):
            finalize(brain, import_id)
    assert finalize(brain, import_id) == "updated"
