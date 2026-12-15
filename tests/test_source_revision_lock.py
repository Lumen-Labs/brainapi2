"""Cross-process lease and fail-closed ownership regressions."""

import multiprocessing
import os
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from redis import Redis
from redis.exceptions import ConnectionError

from src.core.saving import source_revision_lock as leases


def _exercise_lock(mode, host, port, brain, result, release):
    redis = Redis(host=host, port=port, socket_timeout=1, socket_connect_timeout=1)
    with (
        patch.object(leases, "_redis_client", return_value=redis),
        patch.object(leases, "LEASE_SECONDS", 0.9),
        patch.object(leases, "BLOCK_SECONDS", 0.3),
    ):
        try:
            with leases.source_revision_guard(brain, "shared-source"):
                result.put((mode, "acquired"))
                if mode == "holder":
                    assert release.wait(12)
                    leases.source_revision_checkpoint()
        except leases.SourceRevisionLockUnavailable as error:
            result.put((mode, error.code))


def test_redis_lease_renews_and_serializes_spawned_processes(monkeypatch):
    if os.getenv("INGEST_TEST_REDIS") != "1":
        pytest.skip("Set INGEST_TEST_REDIS=1 to use a disposable loopback Redis")
    host, port = os.environ["REDIS_HOST"], int(os.environ["REDIS_PORT"])
    assert host in {"127.0.0.1", "localhost"}
    assert Redis(host=host, port=port, socket_timeout=1).ping()
    monkeypatch.delenv("INGEST_PUBLICATION_LOCK_DIR", raising=False)
    ctx = multiprocessing.get_context("spawn")
    result, release = ctx.Queue(), ctx.Event()
    brain = f"revision-lock-test:{uuid4()}"
    children = []

    def start(mode):
        child = ctx.Process(target=_exercise_lock, args=(mode, host, port, brain, result, release))
        child.start()
        children.append(child)
        return child

    try:
        holder = start("holder")
        assert result.get(timeout=10) == ("holder", "acquired")
        time.sleep(1.3)  # Hold longer than the original lease TTL.
        start("contender")
        assert result.get(timeout=10) == ("contender", leases.LOCK_TIMEOUT)
        release.set()
        holder.join(10)
        assert holder.exitcode == 0
        start("after_release")
        assert result.get(timeout=10) == ("after_release", "acquired")
    finally:
        release.set()
        for child in children:
            child.join(5)
            if child.is_alive():
                child.terminate()
                child.join(5)
    assert all(child.exitcode == 0 for child in children)


def test_lost_lease_fails_closed_at_checkpoint(monkeypatch):
    lock = Mock()
    lock.acquire.return_value = True
    lock.owned.side_effect = [True, False]
    monkeypatch.setattr(leases, "_redis_client", lambda: SimpleNamespace(lock=lambda *_, **__: lock))
    with (
        pytest.raises(leases.SourceRevisionLockError, match="lock was lost") as error,
        leases.source_revision_guard("brain", "source"),
    ):
        leases.source_revision_checkpoint()
    assert error.value.retryable and error.value.code == "source_revision_lock_lost"
    lock.release.assert_called_once()


def test_unavailable_redis_never_falls_back_to_unlocked_writes(monkeypatch):
    monkeypatch.setattr(leases, "_redis_client", Mock(side_effect=ConnectionError()))
    with (
        pytest.raises(leases.SourceRevisionLockUnavailable) as error,
        leases.source_revision_guard("brain", "source"),
    ):
        pytest.fail("No source mutation may proceed without the lease")
    assert error.value.retryable and error.value.code == leases.LOCK_UNAVAILABLE
