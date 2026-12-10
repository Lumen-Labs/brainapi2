"""Renewable, owner-checked Redis leases for source revision publication."""

import hashlib
import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event, Thread

from redis.exceptions import LockNotOwnedError, RedisError

log = logging.getLogger(__name__)
_SOURCE_LEASE = ContextVar("ingest_source_revision_lease", default=None)
LEASE_SECONDS = 60
BLOCK_SECONDS = 5
LOCK_TIMEOUT = "source_revision_lock_timeout"
LOCK_UNAVAILABLE = "source_revision_lock_unavailable"
LOCK_FAILURES = {
    LOCK_TIMEOUT: "This source is busy with another revision. Retry the ingest shortly.",
    LOCK_UNAVAILABLE: "The source revision lock is unavailable. Retry when Redis is available.",
}


class SourceRevisionLockError(RuntimeError):
    retryable = True

    def __init__(self, code, message=None):
        self.code = code
        super().__init__(message or LOCK_FAILURES[code])


class SourceRevisionLockUnavailable(SourceRevisionLockError):
    """The renewable lease was not acquired; no revision writes have started."""


def _redis_client():
    from src.lib.redis.client import _redis_client as cache

    return cache.client


def source_revision_checkpoint():
    """Fail closed before another write if renewal or ownership was lost."""
    active = _SOURCE_LEASE.get()
    if active is not None:
        lock, lost = active
        try:
            if not lost.is_set() and lock.owned():
                return
        except RedisError:
            pass
        lost.set()
        raise SourceRevisionLockError(
            "source_revision_lock_lost", "Source revision lock was lost. Retry the ingest.",
        )


@contextmanager
def source_revision_guard(brain_id, source_key):
    key = hashlib.sha256(json.dumps([brain_id, source_key]).encode()).hexdigest()
    try:
        lock = _redis_client().lock(
            f"ingest:source-revision:{key}", timeout=LEASE_SECONDS,
            blocking_timeout=BLOCK_SECONDS, thread_local=False,
        )
        acquired = lock.acquire(blocking=True)
    except RedisError as exc:
        raise SourceRevisionLockUnavailable(LOCK_UNAVAILABLE) from exc
    if not acquired:
        raise SourceRevisionLockUnavailable(LOCK_TIMEOUT)

    stopped, lost = Event(), Event()

    def renew():
        while not stopped.wait(LEASE_SECONDS / 3):
            try:
                if not lock.reacquire():
                    lost.set()
                    return
            except RedisError:
                lost.set()
                log.warning("Source revision lease renewal failed")
                return

    heartbeat = Thread(target=renew, name="source-revision-renewal", daemon=True)
    token = _SOURCE_LEASE.set((lock, lost))
    try:
        heartbeat.start()
        source_revision_checkpoint()
        yield
    finally:
        _SOURCE_LEASE.reset(token)
        stopped.set()
        if heartbeat.ident is not None:
            heartbeat.join()
        try:
            lock.release()
        except LockNotOwnedError:
            # Expiry or a lost lease must never release the successor's token.
            pass
        except RedisError:
            log.warning("Source revision lease release failed; it will expire")
