"""Cross-host leases for batch extraction capacity and identity publication."""

from __future__ import annotations

import hashlib
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event, Thread

from redis.exceptions import LockNotOwnedError, RedisError

from src.core.saving.source_revision_lock import _redis_client

LOG = logging.getLogger(__name__)
_IDENTITY = ContextVar("ingest_identity_lease", default=None)
_EXTRACTION = ContextVar("ingest_extraction_lease", default=None)
_LEASE_SECONDS = 60
BLOCK_SECONDS = 5
BATCH_RESOLVE_MAX_UNITS = 32
BATCH_RESOLVE_MAX_CHARS = 256 * 1024
BATCH_RELATIONSHIP_SUB_BATCH = 4000
BATCH_EXTRACT_QUEUE = "ingest_batch_extract_v1"


class BatchLeaseUnavailable(RuntimeError):
    retryable = True


class BatchLeaseLost(BatchLeaseUnavailable):
    """No more writes are allowed under the old identity owner."""


def batch_enabled() -> bool:
    return (
        os.getenv("BATCH_RESOLVE_ENABLED") == "1"
        and os.getenv("STAGED_INGESTION_ENABLED") == "1"
    )


def batch_extract_concurrency() -> int:
    try:
        return max(1, min(16, int(os.getenv("BATCH_EXTRACT_CONCURRENCY", "16"))))
    except ValueError:
        return 16


def brain_lock_key(group: str, brain_id: str) -> str:
    digest = hashlib.sha256(brain_id.encode()).hexdigest()
    return f"ingest:{group}:{digest}"


def _acquire(key, *, blocking):
    try:
        lock = _redis_client().lock(
            key, timeout=_LEASE_SECONDS, blocking_timeout=BLOCK_SECONDS, thread_local=False,
        )
        return lock if lock.acquire(blocking=blocking) else None
    except RedisError as exc:
        raise BatchLeaseUnavailable("Batch ingestion Redis lease is unavailable; retry shortly.") from exc


@contextmanager
def _maintain(lock):
    stop, lost = Event(), Event()

    def renew():
        while not stop.wait(_LEASE_SECONDS / 3):
            try:
                if lock.reacquire():
                    continue
            except RedisError:
                LOG.warning("Batch ingestion lease renewal failed")
            lost.set()
            return

    thread = Thread(target=renew, name="batch-ingest-lease", daemon=True)
    thread.start()
    try:
        yield lock, lost
    finally:
        stop.set()
        thread.join()
        try:
            lock.release()
        except LockNotOwnedError:
            pass
        except RedisError:
            LOG.warning("Batch ingestion lease release failed; waiting for expiry")


def _checkpoint(lease):
    lock, lost = lease
    try:
        if not lost.is_set() and lock.owned():
            return
    except RedisError:
        pass
    lost.set()
    raise BatchLeaseLost("Batch ingestion lease lost; resume under a new owner.")


def identity_checkpoint(*, required=False):
    active = _IDENTITY.get()
    if active is not None:
        _checkpoint(active)
    elif required:
        raise BatchLeaseUnavailable("Batch resolution requires the brain identity lease")


@contextmanager
def batch_identity_guard(brain_id):
    lock = _acquire(brain_lock_key("identity", brain_id), blocking=True)
    if lock is None:
        raise BatchLeaseUnavailable("Another batch is resolving or publishing; retry shortly.")
    with _maintain(lock) as lease:
        token = _IDENTITY.set(lease)
        try:
            identity_checkpoint()
            yield
        finally:
            _IDENTITY.reset(token)


def extract_checkpoint():
    active = _EXTRACTION.get()
    if active is not None:
        _checkpoint(active)


@contextmanager
def batch_extract_slot(brain_id):
    """Per-brain capacity; a busy slot consumes no unit attempt."""
    if not batch_enabled():
        yield False
        return
    prefix = brain_lock_key("extract", brain_id)
    for slot in range(batch_extract_concurrency()):
        lock = _acquire(f"{prefix}:{slot}", blocking=False)
        if lock is not None:
            with _maintain(lock) as lease:
                token = _EXTRACTION.set(lease)
                try:
                    extract_checkpoint()
                    yield True
                finally:
                    _EXTRACTION.reset(token)
            return
    yield False
