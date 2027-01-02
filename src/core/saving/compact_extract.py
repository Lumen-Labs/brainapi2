"""Compact Scout/Architect extract parsing and server-side expansion."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from src.config import config
from src.core.agents.core.parsing import normalize_message_content
from src.core.saving.architect_batch import (
    BatchEndpoint,
    BatchExtractResponse,
    BatchRelationship,
)
from src.core.saving.grounding import align_span, find_span_offsets

_EVENT_DESCRIPTION_LIMIT = 160


class CompactExtractResponse(BaseModel):
    """Loose schema for compact architect output."""

    new_nodes: list[Any] = Field(default_factory=list)
    relationships: list[Any] = Field(default_factory=list)


@dataclass
class CompactParseIssue:
    """One compact relationship or node that could not be expanded."""

    index: int
    reason: str
    item: Any = None


def compact_extract_enabled() -> bool:
    """Return whether compact extraction is enabled for this process."""
    return bool(getattr(config, "ingest_compact_extract", False))


def assign_entity_refs(entities: Sequence[Any]) -> list[dict[str, Any]]:
    """Assign short local refs to Scout entities for compact architect prompts."""
    payload: list[dict[str, Any]] = []
    for index, entity in enumerate(entities or []):
        uuid = _entity_attr(entity, "uuid")
        name = _entity_attr(entity, "name")
        typ = _entity_attr(entity, "type")
        item = {
            "ref": f"e{index}",
            "id": str(uuid) if uuid else "",
            "name": name or "",
            "type": typ or "",
        }
        happened_at = _entity_attr(entity, "happened_at")
        if happened_at:
            item["happened_at"] = happened_at
        payload.append(item)
    return payload


def compact_entity_payload(entities: Sequence[Any]) -> list[dict[str, Any]]:
    """Return the compact entity list sent to the architect."""
    return assign_entity_refs(entities)


def parse_compact_extract(
    payload: Any,
    *,
    source_text: str,
    scout_entities: Sequence[Any],
) -> tuple[BatchExtractResponse, list[CompactParseIssue]]:
    """Expand compact or verbose extract payloads into the stored batch shape."""
    data = _coerce_payload(payload)
    if data is None:
        return BatchExtractResponse(), [
            CompactParseIssue(-1, "malformed_payload", payload)
        ]

    index = _EntityIndex(scout_entities)
    new_nodes, issues = _expand_new_nodes(data.get("new_nodes") or [], index)
    relationships, rel_issues = _expand_relationships(
        data.get("relationships") or [],
        source_text=source_text or "",
        index=index,
    )
    issues.extend(rel_issues)
    _fill_new_event_descriptions(new_nodes, source_text or "")
    return (
        BatchExtractResponse(new_nodes=new_nodes, relationships=relationships),
        issues,
    )


def _expand_new_nodes(
    raw_nodes: Sequence[Any], index: "_EntityIndex"
) -> tuple[list[BatchEndpoint], list[CompactParseIssue]]:
    new_nodes: list[BatchEndpoint] = []
    issues: list[CompactParseIssue] = []
    for node_index, raw_node in enumerate(raw_nodes):
        endpoint, reason = _parse_new_node(raw_node, index)
        if endpoint is None:
            issues.append(
                CompactParseIssue(node_index, reason or "malformed_new_node", raw_node)
            )
            continue
        new_nodes.append(endpoint)
        index.add(endpoint, ref=_node_ref(raw_node, node_index))
    return new_nodes, issues


def _expand_relationships(
    raw_rels: Sequence[Any],
    *,
    source_text: str,
    index: "_EntityIndex",
) -> tuple[list[BatchRelationship], list[CompactParseIssue]]:
    relationships: list[BatchRelationship] = []
    issues: list[CompactParseIssue] = []
    for rel_index, raw_rel in enumerate(raw_rels):
        rel, reason = _expand_relationship(
            raw_rel, source_text=source_text, index=index
        )
        if rel is None:
            issues.append(
                CompactParseIssue(
                    rel_index, reason or "malformed_relationship", raw_rel
                )
            )
            continue
        relationships.append(rel)
    return relationships, issues


def _fill_new_event_descriptions(
    new_nodes: Sequence[BatchEndpoint], source_text: str
) -> None:
    for node in new_nodes:
        if (node.type or "").strip().lower() != "event":
            continue
        if (node.description or "").strip():
            continue
        snippet = _event_snippet(node.name or "", source_text)
        if snippet:
            node.description = snippet


def salvage_truncated_json(raw: str) -> Optional[dict[str, Any]]:
    """Recover complete objects from a truncated JSON extract."""
    text = (raw or "").strip()
    if not text:
        return None
    text = text.replace("```json", "").replace("```", "").strip()
    parsed = _try_load(text)
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        return {"entities": parsed, "relationships": parsed}

    salvaged: dict[str, Any] = {}
    entities = _salvage_array_after_key(text, "entities")
    relationships = _salvage_array_after_key(text, "relationships")
    new_nodes = _salvage_array_after_key(text, "new_nodes")
    if entities is not None:
        salvaged["entities"] = entities
    if relationships is not None:
        salvaged["relationships"] = relationships
    if new_nodes is not None:
        salvaged["new_nodes"] = new_nodes
    if salvaged:
        salvaged.setdefault("relationships", [])
        salvaged.setdefault("new_nodes", [])
        return salvaged
    if text.startswith("["):
        array = _salvage_complete_objects(text)
        if array:
            return {"entities": array, "relationships": array, "new_nodes": []}
    return None


def shorten_scout_entities(entities: Sequence[Any]) -> list[Any]:
    """Drop unused Scout descriptions and clip EVENT descriptions."""
    shortened = []
    for entity in entities or []:
        description = (_entity_attr(entity, "description") or "").strip()
        typ = (_entity_attr(entity, "type") or "").strip()
        if typ.lower() == "event":
            if description:
                _set_entity_attr(
                    entity, "description", _clip(description, _EVENT_DESCRIPTION_LIMIT)
                )
        elif description:
            _set_entity_attr(entity, "description", None)
        shortened.append(entity)
    return shortened


def fill_event_descriptions_from_source(
    entities: Sequence[Any], source_text: str
) -> None:
    """Fill missing EVENT descriptions from a nearby source snippet."""
    text = source_text or ""
    if not text:
        return
    for entity in entities or []:
        typ = (_entity_attr(entity, "type") or "").strip()
        if typ.lower() != "event":
            continue
        if (_entity_attr(entity, "description") or "").strip():
            continue
        name = (_entity_attr(entity, "name") or "").strip()
        snippet = _event_snippet(name, text)
        if snippet:
            _set_entity_attr(entity, "description", snippet)


def last_message_text(messages: Sequence[Any]) -> str:
    """Return normalized text from the last model message."""
    if not messages:
        return ""
    last = messages[-1]
    content = (
        last.get("content") if isinstance(last, dict) else getattr(last, "content", None)
    )
    return normalize_message_content(content)


def merge_batch_extracts(
    primary: BatchExtractResponse, extra: BatchExtractResponse
) -> BatchExtractResponse:
    """Merge two expanded extracts without duplicating relationships."""
    nodes = list(primary.new_nodes or [])
    seen_nodes = {
        (
            (node.name or "").strip().lower(),
            (node.type or "").strip().lower(),
            node.uuid or "",
        )
        for node in nodes
    }
    for node in extra.new_nodes or []:
        key = (
            (node.name or "").strip().lower(),
            (node.type or "").strip().lower(),
            node.uuid or "",
        )
        if key not in seen_nodes:
            nodes.append(node)
            seen_nodes.add(key)
    rels = list(primary.relationships or [])
    seen_rels = set(relationship_continue_keys(rels))
    for rel in extra.relationships or []:
        key = relationship_continue_keys([rel])[0]
        if key not in seen_rels:
            rels.append(rel)
            seen_rels.add(key)
    return BatchExtractResponse(new_nodes=nodes, relationships=rels)


def invalid_repair_items(
    parse_issues: Sequence[CompactParseIssue],
    rejected: Sequence[Any],
) -> list[Any]:
    """Collect invalid compact items for a repair prompt."""
    items: list[Any] = []
    for issue in parse_issues or []:
        items.append({"reason": issue.reason, "item": issue.item})
    for issue in rejected or []:
        rel = getattr(issue, "relationship", None)
        payload = rel.model_dump(mode="json") if rel is not None else None
        items.append(
            {
                "reason": getattr(issue, "reason", "rejected"),
                "item": payload,
            }
        )
    return items


def relationship_continue_keys(relationships: Sequence[Any]) -> list[str]:
    """Build stable keys so continue/repair prompts can skip emitted edges."""
    keys: list[str] = []
    for rel in relationships or []:
        if isinstance(rel, dict):
            tail = _endpoint_key(rel.get("tail"))
            tip = _endpoint_key(rel.get("tip"))
        else:
            tail = _endpoint_key(getattr(rel, "tail", None))
            tip = _endpoint_key(getattr(rel, "tip", None))
        name = (
            getattr(rel, "name", None)
            if not isinstance(rel, dict)
            else rel.get("name") or rel.get("predicate")
        )
        keys.append(f"{tail}|{name}|{tip}")
    return keys


def _coerce_payload(payload: Any) -> Optional[dict[str, Any]]:
    if payload is None:
        return None
    if isinstance(payload, BaseModel):
        dumped = payload.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else None
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        return salvage_truncated_json(payload)
    return None


class _EntityIndex:
    """Lookup table from compact refs, ids, and name/type keys to endpoints."""

    def __init__(self, scout_entities: Sequence[Any]):
        self.by_ref: dict[str, BatchEndpoint] = {}
        self.by_uuid: dict[str, BatchEndpoint] = {}
        self.by_key: dict[tuple[str, str], BatchEndpoint] = {}
        for index, entity in enumerate(scout_entities or []):
            endpoint = _endpoint_from_entity(entity)
            self.add(endpoint, ref=f"e{index}")

    def add(self, endpoint: BatchEndpoint, ref: Optional[str] = None) -> None:
        """Register an endpoint under its ref, uuid, and name/type key."""
        if ref:
            self.by_ref[str(ref).strip()] = endpoint
        if endpoint.uuid:
            self.by_uuid[str(endpoint.uuid)] = endpoint
            self.by_ref[str(endpoint.uuid)] = endpoint
        key = (
            (endpoint.name or "").strip().lower(),
            (endpoint.type or "").strip().lower(),
        )
        if key[0] and key[1]:
            self.by_key[key] = endpoint

    def resolve(self, raw: Any) -> Optional[BatchEndpoint]:
        """Resolve a compact ref, id, or verbose endpoint object."""
        if raw is None:
            return None
        if isinstance(raw, BatchEndpoint):
            return self._hydrate(raw)
        if isinstance(raw, str):
            return self._resolve_token(raw)
        if isinstance(raw, dict):
            return self._resolve_mapping(raw)
        return None

    def _resolve_token(self, raw: str) -> Optional[BatchEndpoint]:
        token = raw.strip()
        if not token:
            return None
        found = self.by_ref.get(token) or self.by_uuid.get(token)
        return found.model_copy() if found is not None else None

    def _resolve_mapping(self, raw: dict[str, Any]) -> Optional[BatchEndpoint]:
        for key in ("ref", "id", "uuid"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                found = self.resolve(value.strip())
                if found is not None:
                    return _merge_endpoint(found, raw)
        name = (raw.get("name") or "").strip()
        typ = (raw.get("type") or "").strip()
        if not name or not typ:
            return None
        found = self.by_key.get((name.lower(), typ.lower()))
        if found is not None:
            return _merge_endpoint(found.model_copy(), raw)
        return BatchEndpoint(
            uuid=raw.get("uuid") or raw.get("id"),
            name=name,
            type=typ,
            description=raw.get("description"),
            happened_at=raw.get("happened_at"),
            polarity=raw.get("polarity") or "neutral",
            properties=raw.get("properties") or {},
        )

    def _hydrate(self, endpoint: BatchEndpoint) -> BatchEndpoint:
        if endpoint.uuid and endpoint.uuid in self.by_uuid:
            return _merge_endpoint(
                self.by_uuid[endpoint.uuid].model_copy(),
                endpoint.model_dump(mode="json"),
            )
        key = (
            (endpoint.name or "").strip().lower(),
            (endpoint.type or "").strip().lower(),
        )
        if key in self.by_key:
            return _merge_endpoint(
                self.by_key[key].model_copy(), endpoint.model_dump(mode="json")
            )
        return endpoint


def _parse_new_node(
    raw_node: Any, index: _EntityIndex
) -> tuple[Optional[BatchEndpoint], str]:
    if isinstance(raw_node, str):
        found = index.resolve(raw_node)
        if found is None:
            return None, "unknown_new_node_ref"
        return found, ""
    if not isinstance(raw_node, dict):
        return None, "malformed_new_node"
    name = (raw_node.get("name") or "").strip()
    typ = (raw_node.get("type") or "").strip()
    if not name or not typ:
        ref = raw_node.get("ref") or raw_node.get("id") or raw_node.get("uuid")
        found = index.resolve(ref) if ref else None
        if found is None:
            return None, "malformed_new_node"
        return found, ""
    endpoint = BatchEndpoint(
        uuid=raw_node.get("uuid") or raw_node.get("id"),
        name=name,
        type=typ,
        description=raw_node.get("description"),
        happened_at=raw_node.get("happened_at"),
        polarity=raw_node.get("polarity") or "neutral",
        properties=raw_node.get("properties") or {},
    )
    return endpoint, ""


def _expand_relationship(
    raw_rel: Any,
    *,
    source_text: str,
    index: _EntityIndex,
) -> tuple[Optional[BatchRelationship], str]:
    parsed, reason = _parse_relationship_fields(raw_rel, index)
    if parsed is None:
        return None, reason
    resolved = _resolve_span(
        source_text=source_text,
        span_start=parsed["span_start"],
        span_end=parsed["span_end"],
        quote=parsed["quote"],
    )
    if resolved is None:
        if parsed["span_start"] is not None or parsed["span_end"] is not None:
            return None, "bad_span"
        return None, "missing_source_span"
    start, end, source_span = resolved
    tail = parsed["tail"]
    tip = parsed["tip"]
    _fill_endpoint_description(tail, source_span)
    _fill_endpoint_description(tip, source_span)
    description = parsed["description"] or source_span
    return (
        BatchRelationship(
            tail=tail,
            tip=tip,
            name=parsed["name"],
            description=description,
            amount=parsed["amount"],
            source_span=source_span,
            span_start=start,
            span_end=end,
            happened_at=parsed["happened_at"],
            properties=parsed["properties"],
        ),
        "",
    )


def _missing_endpoint_reason(tail_raw: Any, tip_raw: Any) -> str:
    if tail_raw in (None, ""):
        return "missing_tail_id"
    if tip_raw in (None, ""):
        return "missing_tip_id"
    return ""


def _parse_relationship_fields(
    raw_rel: Any, index: _EntityIndex
) -> tuple[Optional[dict[str, Any]], str]:
    if not isinstance(raw_rel, dict):
        return None, "malformed_relationship"
    predicate = (raw_rel.get("name") or raw_rel.get("predicate") or "").strip()
    if not predicate:
        return None, "missing_predicate"
    tail_raw = raw_rel.get("tail", raw_rel.get("subject", raw_rel.get("s")))
    tip_raw = raw_rel.get("tip", raw_rel.get("object", raw_rel.get("o")))
    missing = _missing_endpoint_reason(tail_raw, tip_raw)
    if missing:
        return None, missing
    tail = index.resolve(tail_raw)
    tip = index.resolve(tip_raw)
    if tail is None:
        return None, "unknown_tail_id"
    if tip is None:
        return None, "unknown_tip_id"
    quote = (
        raw_rel.get("quote")
        or raw_rel.get("anchor")
        or raw_rel.get("source_span")
        or ""
    )
    quote = quote.strip() if isinstance(quote, str) else ""
    amount = raw_rel.get("amount")
    if amount is not None:
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            amount = None
    return (
        {
            "tail": tail,
            "tip": tip,
            "name": predicate,
            "description": (raw_rel.get("description") or "").strip(),
            "amount": amount,
            "span_start": _as_int(raw_rel.get("span_start", raw_rel.get("start"))),
            "span_end": _as_int(raw_rel.get("span_end", raw_rel.get("end"))),
            "quote": quote,
            "happened_at": raw_rel.get("happened_at"),
            "properties": raw_rel.get("properties") or {},
        },
        "",
    )


def _resolve_span(
    *,
    source_text: str,
    span_start: Optional[int],
    span_end: Optional[int],
    quote: str,
) -> Optional[tuple[Optional[int], Optional[int], str]]:
    text = source_text or ""
    if span_start is not None and span_end is not None:
        sliced = _slice_span(text, span_start, span_end)
        if sliced is not None:
            return sliced
        return _quote_span(quote, text) if quote else None
    return _quote_span(quote, text) if quote else None


def _slice_span(
    text: str, span_start: int, span_end: int
) -> Optional[tuple[int, int, str]]:
    if span_start < 0 or span_end > len(text) or span_start >= span_end:
        return None
    sliced = text[span_start:span_end]
    if not sliced.strip():
        return None
    return span_start, span_end, sliced


def _quote_span(
    quote: str, text: str
) -> Optional[tuple[Optional[int], Optional[int], str]]:
    found = find_span_offsets(quote, text)
    if found:
        return found[0], found[1], text[found[0] : found[1]]
    score, aligned = align_span(quote, text)
    if score < 0.45 or not aligned:
        return None
    found = find_span_offsets(aligned, text)
    if found:
        return found[0], found[1], text[found[0] : found[1]]
    return None, None, aligned


def _fill_endpoint_description(endpoint: BatchEndpoint, source_span: str) -> None:
    if (endpoint.type or "").strip().lower() != "event":
        return
    if (endpoint.description or "").strip():
        endpoint.description = _clip(endpoint.description or "", _EVENT_DESCRIPTION_LIMIT)
        return
    if source_span:
        endpoint.description = _clip(source_span, _EVENT_DESCRIPTION_LIMIT)


def _endpoint_from_entity(entity: Any) -> BatchEndpoint:
    return BatchEndpoint(
        uuid=_entity_attr(entity, "uuid"),
        name=_entity_attr(entity, "name") or "",
        type=_entity_attr(entity, "type") or "",
        description=_entity_attr(entity, "description"),
        happened_at=_entity_attr(entity, "happened_at"),
        polarity=_entity_attr(entity, "polarity") or "neutral",
        properties=_entity_attr(entity, "properties") or {},
    )


def _merge_endpoint(base: BatchEndpoint, raw: dict[str, Any]) -> BatchEndpoint:
    data = base.model_dump(mode="json")
    for key in ("description", "happened_at", "polarity"):
        value = raw.get(key)
        if value not in (None, ""):
            data[key] = value
    props = raw.get("properties")
    if isinstance(props, dict) and props:
        merged = dict(data.get("properties") or {})
        merged.update(props)
        data["properties"] = merged
    if raw.get("name") and not data.get("name"):
        data["name"] = raw.get("name")
    if raw.get("type") and not data.get("type"):
        data["type"] = raw.get("type")
    return BatchEndpoint.model_validate(data)


def _node_ref(raw_node: Any, index: int) -> str:
    if isinstance(raw_node, dict):
        ref = raw_node.get("ref") or raw_node.get("temp_id")
        if isinstance(ref, str) and ref.strip():
            return ref.strip()
    return f"n{index}"


def _entity_attr(entity: Any, key: str) -> Any:
    if entity is None:
        return None
    if isinstance(entity, dict):
        return entity.get(key)
    return getattr(entity, key, None)


def _set_entity_attr(entity: Any, key: str, value: Any) -> None:
    if isinstance(entity, dict):
        entity[key] = value
        return
    setattr(entity, key, value)


def _endpoint_key(endpoint: Any) -> str:
    if endpoint is None:
        return ""
    if isinstance(endpoint, str):
        return endpoint
    if isinstance(endpoint, dict):
        return str(
            endpoint.get("uuid")
            or endpoint.get("id")
            or endpoint.get("ref")
            or endpoint.get("name")
            or ""
        )
    return str(getattr(endpoint, "uuid", None) or getattr(endpoint, "name", "") or "")


def _as_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def _event_snippet(name: str, source_text: str) -> str:
    hay = source_text or ""
    if name:
        found = hay.lower().find(name.lower().replace("_", " "))
        if found >= 0:
            start = max(0, found - 40)
            end = min(len(hay), found + max(len(name), 24) + 80)
            return _clip(hay[start:end], _EVENT_DESCRIPTION_LIMIT)
    return _clip(hay[:_EVENT_DESCRIPTION_LIMIT], _EVENT_DESCRIPTION_LIMIT)


def _try_load(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            repaired = re.sub(r",\s*]", "]", text)
            repaired = re.sub(r",\s*}", "}", repaired)
            return json.loads(repaired)
        except json.JSONDecodeError:
            return None


def _salvage_array_after_key(text: str, key: str) -> Optional[list[Any]]:
    match = re.search(r'"?' + re.escape(key) + r'"?\s*:\s*\[', text)
    if not match:
        return None
    return _salvage_complete_objects(text[match.end() - 1 :])


def _salvage_complete_objects(text: str) -> list[Any]:
    items: list[Any] = []
    i = 0
    while i < len(text) and text[i] != "[":
        i += 1
    if i >= len(text):
        return items
    i += 1
    while i < len(text):
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        if i >= len(text) or text[i] == "]":
            break
        if text[i] != "{":
            break
        end = _object_end(text, i)
        if end is None:
            break
        loaded = _try_load(text[i : end + 1])
        if isinstance(loaded, dict):
            items.append(loaded)
        i = end + 1
    return items


def _object_end(text: str, start: int) -> Optional[int]:
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return None
