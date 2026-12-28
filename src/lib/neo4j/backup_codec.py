from __future__ import annotations

import json
from functools import partial
from typing import Any

from src.core.backups.originals import original_of, read_with_original
from src.core.saving.validity import validity_props_from_mapping
from src.core.verification.facts import is_reserved_verification_key
from src.lib.neo4j.client import (
    _jsonable_neo4j_value,
    _neo4j_client,
    normalize_predicate,
    normalize_value,
)
from src.lib.postgresql.backup_codec import (
    ENGINE_KEY,
    decode_edge,
    decode_node,
    dump_json,
    encode_edge,
    encode_node,
    vector_row_id,
)

NODE_TEXT_FIELDS = ("metadata", "observations")
EDGE_FIELDS = ("description", "flow_key", "happened_at", "last_updated", "amount")


def _references(record: dict) -> dict[int, tuple[str, str]]:
    references = record["props"].get(ENGINE_KEY, {}).get("vectors", ())
    return {vector_row_id(item["id"]): (item["stream"], item["id"]) for item in references}


def _bind(values: dict) -> dict:
    client = _neo4j_client
    bound = {
        client._clean_property_key(key): client._neo4j_property_value(value)
        for key, value in values.items()
    }
    return {key: value for key, value in bound.items() if value is not None}


def _parsed(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        parsed = json.loads(value)
    except ValueError:
        return value
    return parsed if isinstance(parsed, (dict, list)) else value


def _read_node(uuid: str, resolved: dict, state: tuple[list[str], dict]) -> dict:
    labels, stored = state
    data = {key: value for key, value in stored.items() if key not in ("uuid", "name_key")}
    for key in NODE_TEXT_FIELDS:
        if key in data:
            data[key] = _parsed(data[key])
    data.setdefault("metadata", None)
    data["labels"] = sorted(labels)
    return encode_node(uuid, dump_json(data), resolved)


def _read_edge(uuid: str, resolved: dict, state: tuple[str, str, str, dict]) -> dict:
    rel_type, source, target, stored = state
    values = {key: value for key, value in stored.items() if key not in ("uuid", "pred_key")}
    data = {
        key: value
        for key, value in values.items()
        if key in EDGE_FIELDS or is_reserved_verification_key(key)
    }
    properties = {key: value for key, value in values.items() if key not in data}
    data.update(validity_props_from_mapping(properties))
    if "v_id" in properties:
        data["v_id"] = properties["v_id"]
    if properties:
        data["properties"] = properties
    return encode_edge((uuid, rel_type, source, target, dump_json(data)), resolved)


def node_to_neo4j(record: dict) -> tuple[list[str], dict, dict | None]:
    uuid, document = decode_node(record)
    data = json.loads(document)
    labels = sorted(set(_neo4j_client._clean_labels(record["labels"])))
    stored = _bind({key: value for key, value in data.items() if key not in ("uuid", "labels")})
    stored.update(uuid=uuid, name_key=normalize_value(record["name"]))
    read = partial(_read_node, uuid, _references(record))
    return labels, stored, original_of((labels, stored), record, read)


def node_from_neo4j(
    labels: list[str], stored: dict, resolved: dict, original: dict | None = None
) -> dict:
    state = (sorted(labels), _jsonable_neo4j_value(stored))
    return read_with_original(state, original, partial(_read_node, stored["uuid"], resolved))


def edge_to_neo4j(record: dict) -> tuple[str, dict, dict | None]:
    uuid, rel_type, source, target, document = decode_edge(record)
    data = json.loads(document)
    properties = data.pop("properties", None)
    stored = _bind({key: value for key, value in data.items() if key != "uuid"})
    if isinstance(properties, dict):
        stored.update(_neo4j_client._relationship_property_primitives(properties))
    elif properties is not None:
        stored.update(_bind({"properties": properties}))
    name = _neo4j_client._clean_labels([rel_type])[0]
    stored.update(uuid=uuid, pred_key=normalize_predicate(rel_type))
    read = partial(_read_edge, uuid, _references(record))
    return name, stored, original_of((name, source, target, stored), record, read)


def edge_from_neo4j(
    rel_type: str,
    source: str,
    target: str,
    stored: dict,
    resolved: dict,
    original: dict | None = None,
) -> dict:
    state = (rel_type, source, target, _jsonable_neo4j_value(stored))
    return read_with_original(state, original, partial(_read_edge, stored["uuid"], resolved))
