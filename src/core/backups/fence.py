from __future__ import annotations

import logging
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from typing import Any, Callable, Iterator

from src.config import config
from src.core.backups.errors import BackupError

logger = logging.getLogger(__name__)

LEASE_SECONDS = 120
RENEW_SECONDS = 30
POLL_SECONDS = 1
DRAIN_SECONDS = 300
RETRY_SECONDS = 5
SINGLE_DATABASE = ("postgresql", "networkx", "postgresql")

_admitted: ContextVar[frozenset] = ContextVar("backup_fence_admitted", default=frozenset())

_ADMIT = """
if redis.call('EXISTS', KEYS[2]) == 1 then return 0 end
redis.call('ZADD', KEYS[1], redis.call('TIME')[1] + ARGV[2], ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[2])
return 1
"""
_RENEW_WRITER = """
redis.call('ZADD', KEYS[1], redis.call('TIME')[1] + ARGV[2], ARGV[1])
return redis.call('EXPIRE', KEYS[1], ARGV[2])
"""
_COUNT_WRITERS = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', redis.call('TIME')[1])
return redis.call('ZCARD', KEYS[1])
"""
_RENEW_FENCE = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
return redis.call('EXPIRE', KEYS[1], ARGV[2])
"""
_OPEN_FENCE = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
return redis.call('DEL', KEYS[1])
"""


class BrainFenced(Exception):
    pass


def fence_needed() -> bool:
    return (config.data_db, config.graph_db, config.vector_db) != SINGLE_DATABASE


@lru_cache(maxsize=1)
def _redis() -> Any:
    from redis import Redis

    from src.workers.broker import REDIS_BROKER_URL

    return Redis.from_url(
        REDIS_BROKER_URL,
        socket_connect_timeout=5,
        socket_timeout=5,
        health_check_interval=30,
    )


def _keys(brain_id: str) -> tuple[str, str]:
    return f"backup:writers:{brain_id}", f"backup:fence:{brain_id}"


@contextmanager
def _renewing(renew: Callable[[], Any]) -> Iterator[None]:
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(RENEW_SECONDS):
            try:
                renew()
            except Exception:
                logger.warning("backup_fence_renewal_failed", exc_info=True)

    thread = threading.Thread(target=loop, name="backup-fence-renewal", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


@contextmanager
def write_access(brain_id: str, wait_seconds: float = 0) -> Iterator[None]:
    if not fence_needed():
        yield
        return
    redis, token = _redis(), uuid.uuid4().hex
    writers, fence = _keys(brain_id)
    deadline = time.monotonic() + wait_seconds
    while not redis.eval(_ADMIT, 2, writers, fence, token, LEASE_SECONDS):
        if time.monotonic() >= deadline:
            raise BrainFenced("This brain is being backed up. Retry shortly.")
        time.sleep(POLL_SECONDS)
    try:
        with _renewing(
            lambda: redis.eval(_RENEW_WRITER, 1, writers, token, LEASE_SECONDS)
        ):
            yield
    finally:
        try:
            redis.zrem(writers, token)
        except Exception:
            logger.warning("backup_fence_release_failed brain_id=%s", brain_id, exc_info=True)


@contextmanager
def write_fence(brain_id: str) -> Iterator[Callable[[], None]]:
    if not fence_needed():
        yield lambda: None
        return
    redis, token = _redis(), uuid.uuid4().hex
    writers, fence = _keys(brain_id)
    if not redis.set(fence, token, nx=True, ex=LEASE_SECONDS):
        raise BackupError(
            "BRAIN_BACKUP_RUNNING",
            "Another backup of this brain is still running.",
            "Wait for it to finish, then retry.",
        )

    def check() -> None:
        if redis.get(fence) != token.encode() or redis.eval(_COUNT_WRITERS, 1, writers):
            raise BackupError(
                "BACKUP_LOCK_LOST",
                "The brain could have changed while it was being copied.",
                "Retry the task.",
            )

    try:
        with _renewing(lambda: redis.eval(_RENEW_FENCE, 1, fence, token, LEASE_SECONDS)):
            deadline = time.monotonic() + DRAIN_SECONDS
            while redis.eval(_COUNT_WRITERS, 1, writers):
                if time.monotonic() >= deadline:
                    raise BackupError(
                        "BRAIN_WRITES_BUSY",
                        "This brain is still being written to.",
                        "Wait for the running ingestion to finish, then retry.",
                    )
                time.sleep(POLL_SECONDS)
            check()
            yield check
    finally:
        try:
            redis.eval(_OPEN_FENCE, 1, fence, token)
        except Exception:
            logger.warning("backup_fence_release_failed brain_id=%s", brain_id, exc_info=True)


def retry_later(task: Any, error: Exception) -> Exception:
    task.request.retries -= 1
    return task.retry(exc=error, countdown=RETRY_SECONDS, max_retries=float("inf"))


def pause_during_backup(brain_from_args: Callable[..., str]) -> Callable:
    def decorate(fn: Callable) -> Callable:
        @wraps(fn)
        def paused(task: Any, *args: Any, **kwargs: Any) -> Any:
            brain_id = brain_from_args(*args, **kwargs)
            admitted = _admitted.get()
            if brain_id in admitted or not fence_needed():
                return fn(task, *args, **kwargs)
            try:
                with write_access(brain_id):
                    token = _admitted.set(admitted | {brain_id})
                    try:
                        return fn(task, *args, **kwargs)
                    finally:
                        _admitted.reset(token)
            except BrainFenced as error:
                raise retry_later(task, error) from error

        paused.pauses_during_backup = True
        return paused

    return decorate
