from __future__ import annotations

import time
from typing import Any, Optional

from src.config import config
from src.core.saving.node_kind import NodeKind
from src.utils.similarity.vectors import cosine_similarity

CONCEPT_MERGE_LOCK_TTL_S = 30
CONCEPT_MERGE_SIMILARITY = 0.92


def entity_node_kind(entity) -> Optional[NodeKind]:
    declared = getattr(entity, "node_kind", None)
    if declared in ("entity", "concept", "event"):
        return declared
    props = getattr(entity, "properties", None) or {}
    kind = props.get("node_kind") if isinstance(props, dict) else None
    if kind in ("entity", "concept", "event"):
        return kind
    return None


def should_soft_merge_concept(entity) -> bool:
    if not getattr(config, "ingest_concept_soft_merge", False):
        return False
    kind = entity_node_kind(entity)
    if kind != "concept":
        return False
    entity_type = (getattr(entity, "type", None) or "").strip().lower()
    if entity_type == "event":
        return False
    return True


def _lock_key(brain_id: str, name: str, entity_type: str) -> str:
    return f"concept-merge:{brain_id}:{(name or '').strip().lower()}:{(entity_type or '').strip().lower()}"


def acquire_concept_lock(cache_adapter, brain_id: str, name: str, entity_type: str) -> bool:
    if cache_adapter is None:
        return True
    key = _lock_key(brain_id, name, entity_type)
    existing = cache_adapter.get(key, brain_id="system")
    if existing:
        return False
    cache_adapter.set(
        key,
        "1",
        brain_id="system",
        expires_in=CONCEPT_MERGE_LOCK_TTL_S,
    )
    return True


def release_concept_lock(cache_adapter, brain_id: str, name: str, entity_type: str) -> None:
    if cache_adapter is None:
        return
    try:
        cache_adapter.delete(_lock_key(brain_id, name, entity_type), brain_id="system")
    except Exception:
        return


def wait_for_concept_lock(
    cache_adapter,
    brain_id: str,
    name: str,
    entity_type: str,
    *,
    timeout_s: float = 5.0,
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if acquire_concept_lock(cache_adapter, brain_id, name, entity_type):
            return
        time.sleep(0.05)
    acquire_concept_lock(cache_adapter, brain_id, name, entity_type)


def find_concept_alias(
    entity,
    candidates: list,
    *,
    embedding: Optional[list[float]],
    candidate_embeddings: dict[str, list[float]],
    min_similarity: float = CONCEPT_MERGE_SIMILARITY,
) -> Any:
    if not candidates or not embedding:
        return None
    ranked = []
    for node in candidates:
        node_uuid = getattr(node, "uuid", None)
        other = candidate_embeddings.get(node_uuid)
        if not other:
            continue
        labels = [str(label).strip().lower() for label in (getattr(node, "labels", None) or [])]
        entity_type = (getattr(entity, "type", None) or "").strip().lower()
        if entity_type and entity_type not in labels:
            continue
        props = getattr(node, "properties", None) or {}
        if isinstance(props, dict) and props.get("node_kind") not in (None, "concept"):
            continue
        similarity = cosine_similarity(embedding, other)
        if similarity >= min_similarity:
            ranked.append((similarity, node))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[0][1]


def record_alias(existing_properties: Optional[dict], surface_name: str) -> dict:
    props = dict(existing_properties or {})
    aliases = list(props.get("aliases") or [])
    name = (surface_name or "").strip()
    if name and name not in aliases and name != props.get("name"):
        aliases.append(name)
    if aliases:
        props["aliases"] = aliases
    return props
