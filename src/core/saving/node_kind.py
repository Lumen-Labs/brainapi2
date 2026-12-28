from __future__ import annotations

from typing import Iterable, Literal, Optional

NodeKind = Literal["entity", "concept", "event"]

ENTITY_TYPES = {
    "person",
    "people",
    "human",
    "organization",
    "org",
    "company",
    "corporation",
    "product",
    "brand",
    "place",
    "city",
    "location",
    "gpe",
    "loc",
    "facility",
    "country",
    "geo",
}
EVENT_TYPES = {"event", "action"}
DROP_TYPES = {
    "money",
    "unit",
    "number",
    "quantity",
    "amount",
    "email",
    "identifier",
    "id",
    "sku",
}
SPACY_ENTITY_LABELS = {"PERSON", "ORG", "GPE", "LOC", "FAC", "PRODUCT", "NORP"}
IDENTIFIER_NAME_MARKERS = ("@", "sku", "id:")
MAX_CONCEPTS_PER_UNIT = 4
_CONCEPT_PRIORITY_TYPES = ("role", "concept", "theme")


def is_type_named(name: Optional[str], entity_type: Optional[str]) -> bool:
    n = (name or "").strip().lower()
    t = (entity_type or "").strip().lower()
    return bool(n) and n == t


def _looks_like_identifier(name: str) -> bool:
    stripped = name.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    if any(marker in lower for marker in IDENTIFIER_NAME_MARKERS):
        return True
    if stripped.replace(".", "", 1).replace(",", "", 1).isdigit():
        return True
    return False


def _looks_like_proper_name(name: str) -> bool:
    tokens = [part for part in (name or "").split() if part]
    if not tokens:
        return False
    return any(token[:1].isupper() for token in tokens)


def _spacy_entity_labels(name: str) -> set[str]:
    try:
        from src.utils.nlp.ner import MultiLangEntityExtractor

        extractor = MultiLangEntityExtractor()
        hits = extractor.extract(name) or []
        return {str(label).upper() for _, label in hits}
    except Exception:
        return set()


def classify_node_kind(
    name: Optional[str],
    entity_type: Optional[str],
    *,
    node_kind: Optional[str] = None,
) -> Optional[NodeKind]:
    raw_type = (entity_type or "").strip().lower()
    raw_name = (name or "").strip()
    if not raw_name:
        return None
    if is_type_named(raw_name, raw_type) or raw_type in DROP_TYPES:
        return None
    if _looks_like_identifier(raw_name):
        return None
    if raw_type in EVENT_TYPES:
        return "event"
    if raw_type in ENTITY_TYPES:
        return "entity"
    declared = (node_kind or "").strip().lower()
    if declared in ("entity", "concept", "event"):
        return declared  # type: ignore[return-value]
    labels = _spacy_entity_labels(raw_name)
    if labels & SPACY_ENTITY_LABELS:
        return "entity"
    if raw_type in {"role", "skill", "theme", "topic", "concept"}:
        return "concept"
    if _looks_like_proper_name(raw_name) and raw_type in ENTITY_TYPES:
        return "entity"
    return "concept"


def apply_node_kinds(entities: Iterable) -> tuple[list, dict]:
    kept = []
    histogram = {"entity": 0, "concept": 0, "event": 0, "dropped": 0}
    type_named_dropped = 0
    for entity in entities or []:
        name = getattr(entity, "name", None)
        entity_type = getattr(entity, "type", None)
        declared = getattr(entity, "node_kind", None)
        if declared is None and isinstance(getattr(entity, "properties", None), dict):
            declared = entity.properties.get("node_kind")
        if is_type_named(name, entity_type):
            histogram["dropped"] += 1
            type_named_dropped += 1
            continue
        kind = classify_node_kind(name, entity_type, node_kind=declared)
        if kind is None:
            histogram["dropped"] += 1
            continue
        entity.node_kind = kind
        props = getattr(entity, "properties", None)
        if props is None:
            entity.properties = {"node_kind": kind}
        elif isinstance(props, dict):
            props["node_kind"] = kind
        histogram[kind] += 1
        kept.append(entity)
    kept, duplicates = drop_duplicate_concepts(kept)
    histogram["dropped"] += duplicates
    kept, capped = cap_concepts(kept, MAX_CONCEPTS_PER_UNIT)
    histogram["dropped"] += capped
    histogram["concept"] = sum(
        1 for entity in kept if getattr(entity, "node_kind", None) == "concept"
    )
    histogram["type_named_dropped"] = type_named_dropped
    return kept, histogram


def drop_duplicate_concepts(entities: Iterable) -> tuple[list, int]:
    items = list(entities or [])
    event_names = set()
    entity_names = set()
    for entity in items:
        name = (getattr(entity, "name", None) or "").strip().lower()
        if not name:
            continue
        kind = getattr(entity, "node_kind", None)
        if kind == "event":
            event_names.add(name)
        elif kind == "entity":
            entity_names.add(name)
    kept = []
    dropped = 0
    for entity in items:
        kind = getattr(entity, "node_kind", None)
        name = (getattr(entity, "name", None) or "").strip().lower()
        if kind == "concept" and name and (
            name in event_names or name in entity_names
        ):
            dropped += 1
            continue
        kept.append(entity)
    return kept, dropped


def cap_concepts(
    entities: Iterable, max_concepts: int = MAX_CONCEPTS_PER_UNIT
) -> tuple[list, int]:
    items = list(entities or [])
    concepts = [
        entity
        for entity in items
        if getattr(entity, "node_kind", None) == "concept"
    ]
    if len(concepts) <= max_concepts:
        return items, 0

    def _priority(entity) -> tuple:
        typ = (getattr(entity, "type", None) or "").strip().lower()
        try:
            bucket = _CONCEPT_PRIORITY_TYPES.index(typ)
        except ValueError:
            bucket = len(_CONCEPT_PRIORITY_TYPES)
        return (bucket, -len((getattr(entity, "name", None) or "").strip()))

    ranked = sorted(concepts, key=_priority)
    keep_ids = {id(entity) for entity in ranked[:max_concepts]}
    kept = [
        entity
        for entity in items
        if getattr(entity, "node_kind", None) != "concept" or id(entity) in keep_ids
    ]
    return kept, len(concepts) - max_concepts


def finalize_scout_entities(entities: Iterable) -> list:
    from src.core.saving.ingest_cost import get_active_ledger
    from src.core.saving.node_policy import get_active_node_policy

    items = list(entities or [])
    ledger = get_active_ledger()
    policy = get_active_node_policy()
    if ledger is not None:
        ledger.ingest_node_policy = policy
        ledger.record_scout_list(len(items))
    if policy != "concept":
        return items
    kept, histogram = apply_node_kinds(items)
    if ledger is not None:
        ledger.record_node_kind_histogram(histogram)
    return kept
