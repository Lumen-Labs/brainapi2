from __future__ import annotations

import json
from functools import partial
from typing import Any

from src.core.backups.errors import BackupError
from src.core.backups.originals import original_of, read_with_original
from src.lib.mongo.backup_codec import storable
from src.lib.postgresql.backup_codec import (
    decode_vector,
    dump_json,
    encode_vector,
)

ENGINE_FIELDS = ("id", "embeddings", "uuid")
OWNER_PREFIXES = {"nodes": "node:", "relationships": "rel:"}
MAX_METADATA_BYTES = 65536


def _read(store: str, state: dict) -> dict:
    metadata = {key: value for key, value in state.items() if key not in ENGINE_FIELDS}
    prefix = OWNER_PREFIXES.get(store)
    if prefix and state["uuid"].startswith(prefix):
        metadata["uuid"] = state["uuid"].removeprefix(prefix)
    record = encode_vector(store, (state["id"], state["uuid"], None, dump_json(metadata)))
    return {key: value for key, value in record.items() if key != "embedding"}


def vector_to_milvus(store: str, record: dict) -> tuple[dict, dict | None]:
    row_id, uuid, embedding, document = decode_vector(record)
    metadata = json.loads(document)
    metadata = metadata if isinstance(metadata, dict) else {}
    fields = {
        key: value
        for key, value in storable(metadata).items()
        if key not in ENGINE_FIELDS
    }
    state = {**fields, "id": row_id, "uuid": uuid}
    if len(dump_json(state).encode()) > MAX_METADATA_BYTES - 1024:
        raise BackupError(
            "RECORD_TOO_LARGE",
            "The archive holds an embedding with more metadata than Milvus can store.",
            "Import into a server with the PostgreSQL (light) profile.",
            status_code=422,
            details={"stream": f"vectors.{store}", "id": record["id"]},
        )
    rest = {key: value for key, value in record.items() if key != "embedding"}
    original = original_of(state, rest, partial(_read, store))
    return {**state, "embeddings": [float(value) for value in embedding]}, original


def vector_from_milvus(store: str, row: dict, original: dict | None = None) -> dict:
    state: dict[str, Any] = {key: value for key, value in row.items() if key != "embeddings"}
    state["id"], state["uuid"] = int(row["id"]), str(row.get("uuid") or "")
    record = read_with_original(state, original, partial(_read, store))
    return {**record, "embedding": row["embeddings"]}
