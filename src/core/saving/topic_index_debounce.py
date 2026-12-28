from __future__ import annotations

import os
import threading
import time
from typing import Callable

_lock = threading.Lock()
_state: dict[str, dict] = {}


def _quiet_seconds() -> float:
    return float(os.getenv("TOPIC_INDEX_QUIET_SECONDS", "2"))


def _max_delay_seconds() -> float:
    return float(os.getenv("TOPIC_INDEX_MAX_DELAY_SECONDS", "30"))


def schedule_topic_index_rebuild(brain_id: str, rebuild: Callable[[str], int]) -> int:
    now = time.monotonic()
    with _lock:
        entry = _state.get(brain_id)
        if entry is None:
            entry = {
                "dirty_since": now,
                "timer": None,
                "rebuild": rebuild,
                "rebuilds": 0,
            }
            _state[brain_id] = entry
        entry["rebuild"] = rebuild
        entry["last_dirty"] = now
        delay = _quiet_seconds()
        elapsed = now - entry["dirty_since"]
        remaining_max = max(0.0, _max_delay_seconds() - elapsed)
        wait = min(delay, remaining_max)
        timer = entry.get("timer")
        if timer is not None:
            timer.cancel()
        timer = threading.Timer(wait, _run_rebuild, args=(brain_id,))
        timer.daemon = True
        entry["timer"] = timer
        timer.start()
    return 0


def flush_topic_index_rebuild(brain_id: str) -> int:
    return _run_rebuild(brain_id)


def topic_index_rebuild_count(brain_id: str) -> int:
    with _lock:
        entry = _state.get(brain_id) or {}
        return int(entry.get("rebuilds") or 0)


def reset_topic_index_debounce(brain_id: str | None = None) -> None:
    with _lock:
        ids = [brain_id] if brain_id else list(_state)
        for item in ids:
            entry = _state.pop(item, None)
            timer = (entry or {}).get("timer")
            if timer is not None:
                timer.cancel()


def _run_rebuild(brain_id: str) -> int:
    with _lock:
        entry = _state.get(brain_id)
        if entry is None:
            return 0
        timer = entry.get("timer")
        if timer is not None:
            timer.cancel()
        rebuild = entry.get("rebuild")
        entry["timer"] = None
        entry["dirty_since"] = time.monotonic()
    if rebuild is None:
        return 0
    result = int(rebuild(brain_id) or 0)
    with _lock:
        entry = _state.get(brain_id)
        if entry is not None:
            entry["rebuilds"] = int(entry.get("rebuilds") or 0) + 1
    return result
