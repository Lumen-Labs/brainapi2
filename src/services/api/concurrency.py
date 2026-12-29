from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Any

import anyio
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from src.lib.postgresql._workload import (
    WORKLOAD_DEFAULT,
    WORKLOAD_INGEST,
    WORKLOAD_RETRIEVAL,
    reset_db_workload,
    set_db_workload,
)
from src.services.api.errors import error_response

_DEFAULT_THREADPOOL = 40
_DEFAULT_RETRIEVAL_INFLIGHT = 32
_DEFAULT_INGEST_INFLIGHT = 8
_DEFAULT_RETRY_AFTER = "1"

_EXEMPT_PATHS = {
    "/health",
    "/ready",
    "/openapi.json",
    "/meta/login-info",
}


def _env_int(name: str, default: int, *, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return max(minimum, int(raw))
    except (TypeError, ValueError):
        return default


def api_threadpool_size() -> int:
    return _env_int("API_THREADPOOL_SIZE", _DEFAULT_THREADPOOL, minimum=1)


def retrieval_max_inflight() -> int:
    return _env_int(
        "API_RETRIEVAL_MAX_INFLIGHT", _DEFAULT_RETRIEVAL_INFLIGHT, minimum=1
    )


def ingest_max_inflight() -> int:
    return _env_int("API_INGEST_MAX_INFLIGHT", _DEFAULT_INGEST_INFLIGHT, minimum=1)


def backpressure_retry_after() -> str:
    raw = (os.getenv("API_BACKPRESSURE_RETRY_AFTER") or "").strip()
    return raw or _DEFAULT_RETRY_AFTER


def api_workers() -> int:
    return _env_int("API_WORKERS", 1, minimum=1)


def classify_workload(path: str, method: str = "GET") -> str:
    read_only = (method or "").upper() in {"GET", "HEAD"}
    if path.startswith("/ingest") or path.startswith("/memory/save") or path.startswith(
        "/memory/correct"
    ):
        return WORKLOAD_INGEST
    if path == "/model" or path.startswith("/model/"):
        if read_only:
            return WORKLOAD_RETRIEVAL
        return WORKLOAD_INGEST
    if (
        path.startswith("/retrieve")
        or path.startswith("/memory/find")
        or path.startswith("/demo/search")
        or path.startswith("/explore")
    ):
        return WORKLOAD_RETRIEVAL
    if (path == "/tasks" or path.startswith("/tasks/")) and read_only:
        return WORKLOAD_RETRIEVAL
    return WORKLOAD_DEFAULT


async def run_sync(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    if kwargs:
        return await anyio.to_thread.run_sync(lambda: func(*args, **kwargs))
    return await anyio.to_thread.run_sync(func, *args)


def configure_threadpool() -> None:
    limiter = anyio.to_thread.current_default_thread_limiter()
    limiter.total_tokens = api_threadpool_size()


class _InflightGate:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._retrieval = threading.BoundedSemaphore(retrieval_max_inflight())
        self._ingest = threading.BoundedSemaphore(ingest_max_inflight())
        self._retrieval_limit = retrieval_max_inflight()
        self._ingest_limit = ingest_max_inflight()

    def _refresh(self) -> None:
        retrieval_limit = retrieval_max_inflight()
        ingest_limit = ingest_max_inflight()
        if (
            retrieval_limit == self._retrieval_limit
            and ingest_limit == self._ingest_limit
        ):
            return
        self._retrieval = threading.BoundedSemaphore(retrieval_limit)
        self._ingest = threading.BoundedSemaphore(ingest_limit)
        self._retrieval_limit = retrieval_limit
        self._ingest_limit = ingest_limit

    def acquire(self, workload: str) -> threading.BoundedSemaphore | None:
        with self._lock:
            self._refresh()
            if workload == WORKLOAD_RETRIEVAL:
                gate = self._retrieval
            elif workload == WORKLOAD_INGEST:
                gate = self._ingest
            else:
                return None
        if gate.acquire(blocking=False):
            return gate
        return None


_gate = _InflightGate()


def reset_inflight_gates() -> None:
    global _gate
    _gate = _InflightGate()


class ConcurrencyLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp):
        super().__init__(app)

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path in _EXEMPT_PATHS or request.method == "OPTIONS":
            return await call_next(request)

        workload = classify_workload(path, request.method)
        token = set_db_workload(workload)
        held = None
        try:
            if workload in {WORKLOAD_RETRIEVAL, WORKLOAD_INGEST}:
                held = _gate.acquire(workload)
                if held is None:
                    retry_after = backpressure_retry_after()
                    detail = (
                        "Retrieval is busy. Retry shortly."
                        if workload == WORKLOAD_RETRIEVAL
                        else "Ingestion is busy. Retry shortly."
                    )
                    return error_response(
                        request,
                        status_code=503,
                        detail=detail,
                        headers={"Retry-After": retry_after},
                    )
            return await call_next(request)
        finally:
            if held is not None:
                held.release()
            reset_db_workload(token)
