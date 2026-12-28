"""Brain publication admission shared by every host that can write the brain."""

import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event, Thread
from uuid import uuid4

from celery.exceptions import Ignore

from src.core.backups.fence import pause_during_backup, retry_later
from src.core.saving.ingest_cancellation import _change
from src.core.saving.pipeline_store import collection

_GATE_ID = "publication"
_admitted_workers = ContextVar("ingest_admitted_workers", default=frozenset())
_publication_fence = ContextVar("ingest_publication_fence", default=None)
LEASE_SECONDS = 60


def _gates(brain_id):
    return collection(brain_id, "ingest_access_gates")


def _update_gate(brain_id, transition):
    return _change(brain_id, _GATE_ID, transition, store=_gates)


def _lease_seconds():
    raw = os.getenv("INGEST_PUBLICATION_LEASE_SECONDS")
    if raw is None:
        return LEASE_SECONDS
    return max(1, int(raw))


def _now():
    return time.time()


class BrainPublicationBusy(Exception):
    """The caller should retry once current operations have drained."""


class PublicationFenceLost(RuntimeError):
    """The publisher no longer owns the brain and must not commit."""


def _ensure_gate(brain_id):
    _gates(brain_id).update_one(
        {"_id": _GATE_ID},
        {"$setOnInsert": {
            "revision": "",
            "publication": None,
            "fence": 0,
            "lease_owner": None,
            "lease_expires_at": 0,
            "readers": {},
        }},
        upsert=True,
    )


def _live_readers(readers, now):
    live = {}
    for token, expires_at in dict(readers or {}).items():
        if float(expires_at or 0) > now:
            live[token] = expires_at
    return live


def _lease_expired(gate, now):
    return float(gate.get("lease_expires_at") or 0) <= now


@contextmanager
def brain_access(brain_id):
    _ensure_gate(brain_id)
    token = uuid4().hex
    now = _now()

    def admit(gate):
        readers = _live_readers(gate.get("readers"), now)
        if gate.get("publication"):
            return None
        readers[token] = now + _lease_seconds()
        return {"readers": readers}

    updated = _update_gate(brain_id, admit)
    if updated is None or token not in (updated.get("readers") or {}):
        raise BrainPublicationBusy
    try:
        yield
    finally:
        def release(gate):
            readers = dict(gate.get("readers") or {})
            readers.pop(token, None)
            return {"readers": readers}

        _update_gate(brain_id, release)


def reserve_publication(brain_id, root_id):
    """Close admission before attempting to acquire exclusive brain access."""
    _ensure_gate(brain_id)
    now = _now()

    def take(gate):
        owner = gate.get("publication")
        if owner is None or owner == root_id:
            return {"publication": root_id}
        return None

    gate = _update_gate(brain_id, take)
    return bool(gate) and gate.get("publication") == root_id


def release_publication(brain_id, root_id):
    """Reopen admission after the exclusive publisher durably completes."""
    def release(gate):
        if gate.get("publication") != root_id:
            return None
        return {
            "publication": None,
            "lease_owner": None,
            "lease_expires_at": 0,
        }

    _update_gate(brain_id, release)


def current_publication_fence():
    return _publication_fence.get()


def assert_publication_fence(brain_id):
    active = _publication_fence.get()
    if active is None:
        return
    fence_brain, fence, owner = active
    if fence_brain != brain_id:
        raise PublicationFenceLost("Publication fence belongs to another brain")
    gate = _gates(brain_id).find_one({"_id": _GATE_ID}) or {}
    if (
        gate.get("publication") != owner
        or int(gate.get("fence") or 0) != int(fence)
        or _lease_expired(gate, _now())
    ):
        raise PublicationFenceLost("Publication lease was lost")


@contextmanager
def publication_gate(brain_id, root_id):
    if not reserve_publication(brain_id, root_id):
        raise BrainPublicationBusy
    owner = uuid4().hex
    now = _now()

    def acquire(gate):
        if gate.get("publication") != root_id:
            return None
        if _live_readers(gate.get("readers"), now):
            return None
        current_owner = gate.get("lease_owner")
        if current_owner and not _lease_expired(gate, now) and current_owner != owner:
            return None
        return {
            "lease_owner": owner,
            "lease_expires_at": now + _lease_seconds(),
            "fence": int(gate.get("fence") or 0) + 1,
            "readers": _live_readers(gate.get("readers"), now),
        }

    gate = _update_gate(brain_id, acquire)
    if not gate or gate.get("lease_owner") != owner:
        raise BrainPublicationBusy
    fence = int(gate.get("fence") or 0)
    stopped = Event()

    def renew():
        while not stopped.wait(_lease_seconds() / 3):
            def extend(row):
                if row.get("lease_owner") != owner or int(row.get("fence") or 0) != fence:
                    return None
                return {"lease_expires_at": _now() + _lease_seconds()}

            updated = _update_gate(brain_id, extend)
            if not updated or updated.get("lease_owner") != owner:
                return

    heartbeat = Thread(target=renew, name="publication-lease-renewal", daemon=True)
    token = _publication_fence.set((brain_id, fence, root_id))
    heartbeat.start()
    completed = False
    try:
        assert_publication_fence(brain_id)
        yield fence
        completed = True
    finally:
        _publication_fence.reset(token)
        stopped.set()
        heartbeat.join(timeout=1)
        def drop(row):
            if row.get("lease_owner") != owner:
                return None
            return {"lease_owner": None, "lease_expires_at": 0}

        _update_gate(brain_id, drop)
        if completed:
            release_publication(brain_id, root_id)


def guard_worker(brain_from_args):
    """Reschedule a task that could not enter the brain publication gate."""
    from functools import wraps

    from src.core.saving.ingest_write_buffer import writes_are_staged

    def decorate(fn):
        @wraps(fn)
        def guarded(task, *args, **kwargs):
            if os.getenv("STAGED_INGESTION_ENABLED") != "1" or writes_are_staged():
                return fn(task, *args, **kwargs)

            from src.core.saving.effective_dates import enabled

            brain_id = brain_from_args(*args, **kwargs)
            reentrant = enabled()
            admitted = _admitted_workers.get()
            if reentrant and brain_id in admitted:
                return fn(task, *args, **kwargs)
            try:
                with brain_access(brain_id):
                    if not reentrant:
                        return fn(task, *args, **kwargs)
                    token = _admitted_workers.set(admitted | {brain_id})
                    try:
                        return fn(task, *args, **kwargs)
                    finally:
                        _admitted_workers.reset(token)
            except BrainPublicationBusy as exc:
                headers = getattr(task.request, "headers", None) or {}
                if isinstance(headers.get("staged_ingestion_root"), str):
                    raise Ignore() from exc
                raise retry_later(task, exc) from exc

        return pause_during_backup(brain_from_args)(guarded)

    return decorate
