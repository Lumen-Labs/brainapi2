from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from src.core.saving.identity import merge_source_chunk_ids, stable_relationship_id
from src.utils.dates import normalize_date_string, parse_date_string


class MergeIdentityError(Exception):
    def __init__(self, uuid: str, keys: list[tuple]):
        self.uuid = uuid
        self.keys = keys
        super().__init__(
            f'Node uuid "{uuid}" belongs to more than one identity key'
        )


@dataclass
class MergeNodeInput:
    brain: str
    uuid: str
    name: str
    labels: list[str]
    happened_at: Optional[str] = None
    description: Optional[str] = None
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class CollapsedNode:
    uuid: str
    name: str
    labels: list[str]
    entity_type: str
    happened_at: Optional[str]
    description: Optional[str]
    properties: dict[str, Any]
    sources: list[dict[str, str]]


@dataclass
class NodeCrosswalk:
    nodes: list[CollapsedNode]
    uuid_map: dict[tuple[str, str], str]
    collapses: list[dict[str, Any]]


@dataclass
class MergeRelationshipInput:
    brain: str
    uuid: str
    name: str
    source_uuid: str
    target_uuid: str
    description: Optional[str] = None
    flow_key: Optional[str] = None
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class MergedRelationship:
    uuid: str
    name: str
    source_uuid: str
    target_uuid: str
    description: Optional[str]
    flow_key: Optional[str]
    properties: dict[str, Any]
    sources: list[dict[str, str]]


def entity_type(labels: Optional[list[str]], properties: Optional[dict]) -> str:
    normalized = [
        str(label).strip().lower()
        for label in (labels or [])
        if str(label).strip()
    ]
    kind = ""
    if isinstance(properties, dict):
        kind = str(properties.get("node_kind") or "").strip().lower()
    if "event" in normalized or kind == "event":
        return "event"
    if normalized:
        return normalized[0]
    return kind


def identity_key(node: MergeNodeInput) -> tuple:
    name = (node.name or "").strip().lower()
    kind = entity_type(node.labels, node.properties)
    if kind == "event":
        date = normalize_date_string(node.happened_at) or ""
        date = str(date).strip()
        if not date:
            return ("event", name, kind, f"missing:{node.uuid}")
        return ("event", name, kind, date)
    return ("node", name, kind)


def concat_description(existing: Optional[str], incoming: Optional[str]) -> str:
    existing_desc = str(existing or "").strip()
    incoming_desc = str(incoming or "").strip()
    if not existing_desc:
        return incoming_desc
    if not incoming_desc:
        return existing_desc
    if incoming_desc.lower() in existing_desc.lower():
        return existing_desc
    if existing_desc.lower() in incoming_desc.lower():
        return incoming_desc
    return f"{existing_desc} | {incoming_desc}"


def _list_union(nodes: list[MergeNodeInput], key: str) -> list[str]:
    return merge_source_chunk_ids(
        *[
            (node.properties or {}).get(key)
            for node in nodes
        ],
        *[
            (node.properties or {}).get(key[:-1] if key.endswith("s") else key)
            for node in nodes
            if key == "source_chunk_ids"
        ],
    )


def build_node_crosswalk(
    nodes_a: list[MergeNodeInput],
    nodes_b: list[MergeNodeInput],
) -> NodeCrosswalk:
    nodes = [*nodes_a, *nodes_b]
    by_uuid: dict[str, list[MergeNodeInput]] = {}
    for node in nodes:
        by_uuid.setdefault(node.uuid, []).append(node)
    for uuid, group in by_uuid.items():
        keys = {identity_key(node) for node in group}
        if len(keys) > 1:
            raise MergeIdentityError(uuid, sorted(keys))

    grouped: dict[tuple, list[MergeNodeInput]] = {}
    ordered = sorted(nodes, key=lambda node: (0 if node.brain == "a" else 1, node.uuid))
    for node in ordered:
        grouped.setdefault(identity_key(node), []).append(node)

    uuid_map: dict[tuple[str, str], str] = {}
    collapsed: list[CollapsedNode] = []
    collapses: list[dict[str, Any]] = []
    for group in grouped.values():
        brain_a = [node for node in group if node.brain == "a"]
        survivor = brain_a[0] if brain_a else group[0]
        description = survivor.description
        for other in group:
            if other is survivor:
                continue
            description = concat_description(description, other.description)
        properties = dict(survivor.properties or {})
        for other in group:
            if other is survivor:
                continue
            for key, value in (other.properties or {}).items():
                if key in {
                    "source_chunk_ids",
                    "source_chunk_id",
                    "aliases",
                    "ingest_task_ids",
                    "description",
                }:
                    continue
                if properties.get(key) in (None, "", [], {}):
                    properties[key] = value
        for key in ("source_chunk_ids", "aliases", "ingest_task_ids"):
            union = _list_union(group, key)
            if union:
                properties[key] = union
            else:
                properties.pop(key, None)
        properties.pop("source_chunk_id", None)
        properties.pop("description", None)
        labels: list[str] = []
        for node in group:
            for label in node.labels or []:
                if label not in labels:
                    labels.append(label)
        happened = survivor.happened_at
        if not happened:
            for other in group:
                if other.happened_at:
                    happened = other.happened_at
                    break
        sources = [{"brain": node.brain, "uuid": node.uuid} for node in group]
        kind = entity_type(labels, properties)
        collapsed.append(
            CollapsedNode(
                uuid=survivor.uuid,
                name=survivor.name,
                labels=labels or list(survivor.labels or []),
                entity_type=kind,
                happened_at=happened,
                description=description or None,
                properties=properties,
                sources=sources,
            )
        )
        for node in group:
            uuid_map[(node.brain, node.uuid)] = survivor.uuid
        if len(group) > 1:
            collapses.append(
                {
                    "survivor_uuid": survivor.uuid,
                    "name": survivor.name,
                    "entity_type": kind,
                    "sources": sources,
                }
            )
    return NodeCrosswalk(nodes=collapsed, uuid_map=uuid_map, collapses=collapses)


def _timestamp(properties: dict) -> Optional[str]:
    value = properties.get("source_timestamp") or properties.get("valid_at")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parsed_timestamp(value: str):
    parsed = parse_date_string(value)
    if parsed is not None:
        return parsed
    normalized = normalize_date_string(value)
    if normalized and normalized != value:
        parsed = parse_date_string(normalized)
        if parsed is not None:
            return parsed
    return value


def remap_relationships(
    relationships: list[MergeRelationshipInput],
    uuid_map: dict[tuple[str, str], str],
    endpoint_types: dict[str, str],
    *,
    apply_legacy_dates: bool = True,
) -> tuple[list[MergedRelationship], list[dict[str, Any]]]:
    grouped: dict[str, list[MergedRelationship]] = {}
    for relationship in relationships:
        source = uuid_map.get((relationship.brain, relationship.source_uuid))
        target = uuid_map.get((relationship.brain, relationship.target_uuid))
        if not source or not target or source == target:
            continue
        flow_key = relationship.flow_key
        if flow_key:
            flow_key = uuid_map.get((relationship.brain, flow_key), flow_key)
        uuid = stable_relationship_id(
            source,
            relationship.name,
            target,
            flow_key,
        )
        properties = dict(relationship.properties or {})
        merged = MergedRelationship(
            uuid=uuid,
            name=(relationship.name or "").strip(),
            source_uuid=source,
            target_uuid=target,
            description=relationship.description,
            flow_key=flow_key,
            properties=properties,
            sources=[{"brain": relationship.brain, "uuid": relationship.uuid}],
        )
        bucket = grouped.setdefault(uuid, [])
        if not bucket:
            bucket.append(merged)
            continue
        current = bucket[0]
        current.description = concat_description(current.description, merged.description) or None
        for key in ("source_chunk_ids", "aliases", "ingest_task_ids"):
            union = merge_source_chunk_ids(
                current.properties.get(key),
                properties.get(key),
            )
            if union:
                current.properties[key] = union
        if not _timestamp(current.properties):
            stamp = _timestamp(properties)
            if stamp:
                current.properties["source_timestamp"] = stamp
        current.sources.extend(merged.sources)

    merged_relationships = [bucket[0] for bucket in grouped.values()]
    if not apply_legacy_dates:
        return merged_relationships, []
    conflicts: list[dict[str, Any]] = []
    by_subject: dict[tuple[str, str], list[MergedRelationship]] = {}
    for relationship in merged_relationships:
        if relationship.properties.get("invalid_at"):
            continue
        if endpoint_types.get(relationship.source_uuid) == "event":
            continue
        if endpoint_types.get(relationship.target_uuid) == "event":
            continue
        key = (relationship.source_uuid, relationship.name.strip().upper())
        by_subject.setdefault(key, []).append(relationship)

    for (subject, predicate), group in by_subject.items():
        tips = {item.target_uuid for item in group}
        if len(tips) < 2:
            continue
        dated: list[tuple[Any, MergedRelationship]] = []
        undated: list[MergedRelationship] = []
        for item in group:
            stamp = _timestamp(item.properties)
            if not stamp:
                undated.append(item)
            else:
                dated.append((_parsed_timestamp(stamp), item))
        if undated or not dated:
            conflicts.append(
                {
                    "subject_uuid": subject,
                    "predicate": predicate,
                    "tips": sorted(tips),
                    "reason": "timestamps_missing_or_tied",
                }
            )
            if len(dated) < 2:
                continue
        dated.sort(key=lambda pair: pair[0])
        latest_value = dated[-1][0]
        latest = [item for value, item in dated if value == latest_value]
        earlier = [item for value, item in dated if value != latest_value]
        if len({item.target_uuid for item in latest}) > 1:
            conflicts.append(
                {
                    "subject_uuid": subject,
                    "predicate": predicate,
                    "tips": sorted({item.target_uuid for item in latest}),
                    "reason": "timestamps_missing_or_tied",
                }
            )
        if len(latest) == 1 and earlier:
            winner = _timestamp(latest[0].properties)
            for item in earlier:
                item.properties["invalid_at"] = winner
                item.properties["deprecated"] = True
        elif earlier and len(latest) != 1:
            pass
    return merged_relationships, conflicts
