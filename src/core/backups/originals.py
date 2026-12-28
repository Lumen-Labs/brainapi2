from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

ORIGINAL_KEY = "_brain_archive"


def _fingerprint(stored: dict) -> str:
    text = json.dumps(stored, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def keep_original(stored: dict, record: dict, read: Callable[[dict], dict]) -> dict:
    if json.dumps(read(stored), sort_keys=True) == json.dumps(record, sort_keys=True):
        return stored
    original = {"stored": _fingerprint(stored), "record": record}
    return {**stored, ORIGINAL_KEY: json.dumps(original, ensure_ascii=False)}


def read_original(stored: dict, read: Callable[[dict], dict]) -> dict:
    live = {key: value for key, value in stored.items() if key != ORIGINAL_KEY}
    if ORIGINAL_KEY in stored:
        original = json.loads(stored[ORIGINAL_KEY])
        if original["stored"] == _fingerprint(live):
            return original["record"]
    return read(live)
