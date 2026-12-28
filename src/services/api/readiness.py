"""Event-loop heartbeat and readiness probes."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

_DEFAULT_READY_TIMEOUT = 2.0
_DEFAULT_LOOP_LAG = 1.0
_HEARTBEAT_INTERVAL = 0.1

_loop_tick = time.monotonic()
_heartbeat_task: asyncio.Task[Any] | None = None


def ready_timeout_seconds() -> float:
    raw = os.getenv("API_READY_TIMEOUT_SECONDS")
    if raw is None or not str(raw).strip():
        return _DEFAULT_READY_TIMEOUT
    try:
        return max(0.1, float(raw))
    except (TypeError, ValueError):
        return _DEFAULT_READY_TIMEOUT


def ready_loop_lag_seconds() -> float:
    raw = os.getenv("API_READY_LOOP_LAG_SECONDS")
    if raw is None or not str(raw).strip():
        return _DEFAULT_LOOP_LAG
    try:
        return max(0.1, float(raw))
    except (TypeError, ValueError):
        return _DEFAULT_LOOP_LAG


def mark_loop_tick() -> None:
    global _loop_tick
    _loop_tick = time.monotonic()


def loop_lag_seconds() -> float:
    return max(0.0, time.monotonic() - _loop_tick)


def loop_is_responsive() -> bool:
    if _heartbeat_task is None or _heartbeat_task.done():
        return True
    return loop_lag_seconds() <= ready_loop_lag_seconds()


async def _heartbeat_loop() -> None:
    while True:
        mark_loop_tick()
        await asyncio.sleep(_HEARTBEAT_INTERVAL)


def start_loop_heartbeat() -> None:
    global _heartbeat_task
    mark_loop_tick()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if _heartbeat_task is not None and not _heartbeat_task.done():
        return
    _heartbeat_task = loop.create_task(_heartbeat_loop())


def stop_loop_heartbeat() -> None:
    global _heartbeat_task
    task = _heartbeat_task
    _heartbeat_task = None
    if task is not None and not task.done():
        task.cancel()


def probe_data_store(*, timeout: float | None = None) -> None:
    from src.services.data.main import data_adapter

    ping = getattr(data_adapter, "ping", None)
    if not callable(ping):
        raise RuntimeError("Data store health check is unavailable")
    limit = ready_timeout_seconds() if timeout is None else timeout
    try:
        ping(timeout=limit)
    except TypeError:
        ping()
