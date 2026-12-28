from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import partial
from typing import Any

from src.constants.conflicts import conflict_from_document
from src.core.backups.originals import original_of, read_with_original
from src.core.saving.validity import parse_instant
from src.lib.postgresql.backup_codec import (
    DOCUMENT_TABLES,
    DocumentTable,
    decode_document,
    dump_json,
    encode_document,
)

COLLECTIONS = {item.table.removeprefix("data_"): item for item in DOCUMENT_TABLES}
DERIVED_COLUMNS = ("subject_name", "source_keys", "fact_ids")
MAX_INTEGER = 2**63


def storable(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            f"_{key}" if key.startswith("$") else key: storable(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [storable(item) for item in value]
    if isinstance(value, int) and not -MAX_INTEGER <= value < MAX_INTEGER:
        return str(value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return value.isoformat() if isinstance(value, datetime) else str(value)


def _utc(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _conflict_columns(document: dict) -> dict:
    try:
        conflict = conflict_from_document(document)
    except ValueError:
        return dict.fromkeys(DERIVED_COLUMNS)
    return {
        "subject_name": conflict.subject.name if conflict.subject else None,
        "source_keys": list(conflict.source_keys()),
        "fact_ids": list(conflict.fact_ids()),
    }


def _read(table: DocumentTable, document: dict) -> dict:
    row = {"id": document["id"], "document": dump_json(document)}
    if table.text:
        text = document.get("text")
        row["text"] = text if isinstance(text, str) else None
    derived = _conflict_columns(document) if "subject_name" in table.columns else {}
    for name, kind in table.columns.items():
        value = derived[name] if name in derived else document.get(name)
        if kind == "json":
            value = dump_json(value or {})
        elif name == "detected_at":
            value = parse_instant(value)
        elif kind == "time":
            value = _utc(value)
        elif kind == "text[]" and name not in derived:
            value = value if isinstance(value, list) else []
        row[name] = value
    return encode_document(table, row)


def document_to_mongo(table: DocumentTable, record: dict) -> tuple[dict, dict | None]:
    row = decode_document(table, record)
    document = json.loads(row["document"])
    for name, kind in table.columns.items():
        if name in document or name in DERIVED_COLUMNS or row[name] is None:
            continue
        value = row[name]
        if kind == "json":
            value = json.loads(value)
        document[name] = value.isoformat() if isinstance(value, datetime) else value
    if table.text and not isinstance(document.get("text"), str):
        document["text"] = record["text"]
    stored = {f"_{key}" if key == "_id" else key: item for key, item in document.items()}
    stored = {**storable(stored), "id": record["id"]}
    return stored, original_of(stored, record, partial(_read, table))


def document_from_mongo(table: DocumentTable, stored: dict, original: dict | None = None) -> dict:
    document = {key: _plain(value) for key, value in stored.items() if key != "_id"}
    return read_with_original(document, original, partial(_read, table))
