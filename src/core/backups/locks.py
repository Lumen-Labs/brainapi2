from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from redis.exceptions import LockError

from src.core.backups.errors import BackupError

LOCK_SECONDS = 120
RENEW_SECONDS = 30


@contextmanager
def hold_brain_lock(redis: Any, brain_id: str) -> Iterator[Callable[[], None]]:
    lock = redis.lock(
        f"system:brain-lifecycle:{brain_id}",
        timeout=LOCK_SECONDS,
        blocking_timeout=1,
        thread_local=False,
    )
    if not lock.acquire(blocking=True):
        raise BackupError(
            "BRAIN_LIFECYCLE_BUSY",
            "Another operation is already running on this brain.",
            "Wait for it to finish, then retry.",
        )
    stop, lost = threading.Event(), threading.Event()

    def renew() -> None:
        while not stop.wait(RENEW_SECONDS):
            try:
                lock.extend(LOCK_SECONDS, replace_ttl=True)
            except LockError:
                lost.set()
                return
            except Exception:
                continue

    def check() -> None:
        if lost.is_set():
            raise BackupError(
                "BACKUP_LOCK_LOST",
                "The lock on this brain was lost while the task was running.",
                "Retry the task.",
            )

    thread = threading.Thread(target=renew, daemon=True)
    thread.start()
    try:
        yield check
    finally:
        stop.set()
        thread.join()
        try:
            lock.release()
        except LockError:
            pass
