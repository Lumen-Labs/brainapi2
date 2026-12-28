from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from src.lib.postgresql.vectors import string_to_int64

ENGINE_KEY = "brainapi"
VECTOR_REFERENCE_PATHS = (("v_id",), ("properties", "v_id"))


@dataclass(frozen=True)
class DocumentTable:
    table: str
    stream: str
    kind: str
    columns: dict[str, str]
    text: bool = False


DOCUMENT_TABLES = (
    DocumentTable(
        "data_text_chunks",
        "chunks",
        "chunks",
        {"metadata": "json", "inserted_at": "time"},
        text=True,
    ),
    DocumentTable(
        "data_observations",
        "observations",
        "observations",
        {"resource_id": "text", "metadata": "json", "inserted_at": "time"},
        text=True,
    ),
    DocumentTable(
        "data_structured_data",
        "documents",
        "documents",
        {"data": "json", "types": "text[]", "metadata": "json", "inserted_at": "time"},
    ),
    DocumentTable(
        "data_kg_changes",
        "changes",
        "changes",
        {"type": "text", "change": "json", "timestamp": "time"},
    ),
    DocumentTable(
        "data_conflicts",
        "conflicts",
        "documents",
        {
            "pair_key": "text",
            "claim_key": "text",
            "status": "text",
            "subject_name": "text",
            "source_keys": "text[]",
            "fact_ids": "text[]",
            "detected_at": "time",
        },
    ),
)

VECTOR_OWNERS = {
    "nodes": ("nodes", "uuid"),
    "relationships": ("edges", "uuid"),
    "data": ("chunks", "resource_id"),
    "triplets": (None, None),
    "observations": (None, None),
}


def dump_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _same(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _promote(data: dict, values: dict, engine: dict) -> None:
    kept = []
    for key, value in values.items():
        if key in data and _same(data[key], value):
            del data[key]
        else:
            kept.append(key)
    if kept:
        engine["kept"] = kept


def _restore(data: dict, values: dict, engine: dict) -> dict:
    kept = engine.get("kept", ())
    return {**data, **{key: value for key, value in values.items() if key not in kept}}


def _props(data: Any, engine: dict) -> dict:
    return {"data": data, **({ENGINE_KEY: engine} if engine else {})}


def encode_document(table: DocumentTable, row: dict) -> dict:
    data = json.loads(row["document"])
    engine: dict[str, Any] = {}
    record = {"id": row["id"]}
    nulls = [name for name in table.columns if row[name] is None]
    columns = {}
    for name, kind in table.columns.items():
        value = row[name]
        if value is None:
            continue
        if kind == "json":
            value = json.loads(value)
        if kind == "time" or name not in data or not _same(data[name], value):
            columns[name] = value
    promoted = {"id": row["id"]}
    if table.text:
        record["text"] = promoted["text"] = row["text"] or ""
        if row["text"] is None:
            nulls.append("text")
    _promote(data, promoted, engine)
    if columns:
        engine["columns"] = columns
    if nulls:
        engine["null"] = nulls
    record["props"] = _props(data, engine)
    return record


def decode_document(table: DocumentTable, record: dict) -> dict:
    engine = record["props"].get(ENGINE_KEY, {})
    promoted = {"id": record["id"]}
    if table.text:
        promoted["text"] = record["text"]
    document = _restore(record["props"]["data"], promoted, engine)
    nulls, columns = engine.get("null", ()), engine.get("columns", {})
    row = {"id": record["id"], "document": dump_json(document)}
    if table.text:
        row["text"] = None if "text" in nulls else record["text"]
    for name, kind in table.columns.items():
        if name in nulls:
            row[name] = None
            continue
        value = columns[name] if name in columns else document[name]
        row[name] = dump_json(value) if kind == "json" else value
    return row


def reference_values(data: dict) -> list[tuple[tuple[str, ...], int, bool]]:
    found = []
    for path in VECTOR_REFERENCE_PATHS:
        holder = data
        for key in path[:-1]:
            holder = holder.get(key) if isinstance(holder, dict) else None
        value = holder.get(path[-1]) if isinstance(holder, dict) else None
        textual = isinstance(value, str)
        if textual and not re.fullmatch(r"0|[1-9][0-9]{0,18}", value):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            continue
        if 0 <= int(value) < 2**63:
            found.append((path, int(value), textual))
    return found


def _extract_references(data: dict, resolved: dict, engine: dict) -> None:
    references = []
    for path, number, textual in reference_values(data):
        target = resolved.get(number)
        if target is None:
            continue
        holder = data
        for key in path[:-1]:
            holder = holder[key]
        del holder[path[-1]]
        references.append(
            {"path": list(path), "stream": target[0], "id": target[1], "text": textual}
        )
    if references:
        engine["vectors"] = references


def _restore_references(data: dict, engine: dict) -> None:
    for reference in engine.get("vectors", ()):
        holder = data
        for key in reference["path"][:-1]:
            holder[key] = dict(holder[key])
            holder = holder[key]
        number = vector_row_id(reference["id"])
        holder[reference["path"][-1]] = str(number) if reference["text"] else number


def encode_node(uuid: str, document: str, resolved: dict) -> dict:
    data = json.loads(document)
    engine: dict[str, Any] = {}
    name, labels = data.get("name"), data.get("labels")
    name = name if isinstance(name, str) else ""
    valid = isinstance(labels, list) and all(isinstance(item, str) for item in labels)
    labels = sorted(set(labels)) if valid else []
    _promote(data, {"uuid": uuid, "name": name, "labels": labels}, engine)
    _extract_references(data, resolved, engine)
    return {"id": uuid, "name": name, "labels": labels, "props": _props(data, engine)}


def decode_node(record: dict) -> tuple[str, str]:
    engine = record["props"].get(ENGINE_KEY, {})
    promoted = {"uuid": record["id"], "name": record["name"], "labels": record["labels"]}
    data = _restore(record["props"]["data"], promoted, engine)
    _restore_references(data, engine)
    return record["id"], dump_json(data)


def encode_edge(row: tuple, resolved: dict) -> dict:
    uuid, rel_type, source, target, document = row
    data = json.loads(document)
    engine: dict[str, Any] = {}
    _promote(data, {"uuid": uuid}, engine)
    _extract_references(data, resolved, engine)
    return {
        "id": uuid,
        "type": rel_type,
        "source": source,
        "target": target,
        "props": _props(data, engine),
    }


def decode_edge(record: dict) -> tuple[str, str, str, str, str]:
    engine = record["props"].get(ENGINE_KEY, {})
    data = _restore(record["props"]["data"], {"uuid": record["id"]}, engine)
    _restore_references(data, engine)
    return record["id"], record["type"], record["source"], record["target"], dump_json(data)


def vector_record_id(row_id: int, uuid: str) -> str:
    portable = uuid and not uuid.startswith("row:") and string_to_int64(uuid) == row_id
    return uuid if portable else f"row:{row_id}"


def vector_row_id(record_id: str) -> int:
    prefix, _, number = record_id.partition(":")
    if prefix == "row" and number.isdigit():
        return int(number)
    return string_to_int64(record_id)


def encode_vector(store: str, row: tuple) -> dict:
    row_id, uuid, embedding, document = row
    metadata = json.loads(document)
    record_id = vector_record_id(row_id, uuid)
    key = VECTOR_OWNERS[store][1]
    owner = metadata.get(key) if key and isinstance(metadata, dict) else None
    engine = {} if record_id == uuid else {"uuid": uuid}
    return {
        "id": record_id,
        "owner": owner if isinstance(owner, str) else "",
        "embedding": embedding,
        "props": _props(metadata, engine),
    }


def decode_vector(record: dict) -> tuple[int, str, Any, str]:
    engine = record["props"].get(ENGINE_KEY, {})
    return (
        vector_row_id(record["id"]),
        engine.get("uuid", record["id"]),
        record["embedding"],
        dump_json(record["props"]["data"]),
    )
