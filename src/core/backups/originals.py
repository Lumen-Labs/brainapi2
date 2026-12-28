from __future__ import annotations

import json
from typing import Any, Callable

from brain_archive.canonical import canonical_bytes, decode_value, encode_value, sha256_hex


def _text(value: Any) -> bytes:
    return canonical_bytes(encode_value(value))


def original_of(state: Any, record: dict, read: Callable[[Any], dict]) -> dict | None:
    expected = _text(record)
    if _text(read(state)) == expected:
        return None
    return {"stored": sha256_hex(_text(state)), "record": expected.decode()}


def read_with_original(state: Any, original: dict | None, read: Callable[[Any], dict]) -> dict:
    if original and original.get("stored") == sha256_hex(_text(state)):
        return decode_value(json.loads(original["record"]))
    return read(state)


def unattached(record: dict) -> dict:
    return {"unattached": True, "record": _text(record).decode()}


def read_unattached(row: dict) -> dict:
    return decode_value(json.loads(row["record"]))
