"""Request-scoped Postgres workload class used for pool reservation."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

WORKLOAD_DEFAULT = "default"
WORKLOAD_RETRIEVAL = "retrieval"
WORKLOAD_INGEST = "ingest"

_db_workload: ContextVar[str] = ContextVar("db_workload", default=WORKLOAD_DEFAULT)


def current_db_workload() -> str:
    value = (_db_workload.get() or WORKLOAD_DEFAULT).strip().lower()
    if value in {WORKLOAD_RETRIEVAL, WORKLOAD_INGEST, WORKLOAD_DEFAULT}:
        return value
    return WORKLOAD_DEFAULT


def set_db_workload(kind: str):
    return _db_workload.set(kind or WORKLOAD_DEFAULT)


def reset_db_workload(token) -> None:
    _db_workload.reset(token)


@contextmanager
def db_workload(kind: str) -> Iterator[None]:
    token = set_db_workload(kind)
    try:
        yield
    finally:
        reset_db_workload(token)
