"""
File: /ingestion.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Wednesday March 4th 2026 9:35:41 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import base64
import datetime
import json
import os
import threading
import tempfile
import time
import tomllib
from collections import deque
from concurrent.futures import Future
from concurrent.futures import (
    TimeoutError as FutureTimeoutError,
)
from contextlib import ExitStack
from contextvars import ContextVar, copy_context
from pathlib import Path
from typing import Any, List, Optional, Tuple, TypedDict
from uuid import uuid4

from src.core.saving.chunk_provenance import (
    observation_chunk_ids,
    remap_enrichment_relationships,
    stamp_ids_or_fallback,
)
from src.core.saving.identity import (
    stable_node_id,
    stable_relationship_id,
    stamp_provenance,
)

from pydantic import BaseModel

from src.config import config
from src.constants.agents import ArchitectAgentRelationship
from src.constants.data import (
    KGChangeLogNodePropertiesUpdated,
    KGChangeLogPredicateUpdatedProperty,
    KGChanges,
    KGChangesType,
    Observation,
    PartialNode,
    StructuredData,
    TextChunk,
)
from src.constants.kg import IdentificationParams, Node, Predicate
from src.constants.prompts.misc import NODE_DESCRIPTION_PROMPT
from src.constants.tasks.ingestion import (
    IngestionTaskArgs,
    IngestionTaskDataType,
    IngestionTaskTextArgs,
)
from src.core.agents.architect_agent import ArchitectAgent
from src.core.agents.kg_agent import KGAgent
from src.core.agents.scout_agent import ScoutAgent, ScoutEntity
from src.core.plugins.prompts import prompt_registry
from celery.exceptions import Ignore
from src.core.backups.fence import write_access
from src.core.saving.ingest_access_gate import guard_worker
from src.core.saving.ingest_staging import crawl_attempt_idempotency_key
from src.core.saving.ingest_cancellation import (
    chain_headers,
    checkpoint,
    record_terminal,
    tracked_worker,
)
from src.core.saving.auto_kg import enrich_kg_from_input
from src.core.saving.chunk_context import stamp_ingest_chunk_metadata
from src.core.saving.document_chunks import (
    split_ingest_passages,
    stamp_document_identity,
)
from src.core.search.context_passages import (
    chunk_index_of,
    document_key_of,
    passage_is_replaced,
)
from src.core.saving.ingestion_manager import IngestionManager
from src.services.api.constants.requests import (
    IngestionStructuredRequestBody,
    IngestionTripleSet,
    PartialNodeFilter,
)
from src.services.data.main import data_adapter
from src.services.input.agents import llm_small_adapter
from src.services.kg_agent.main import (
    cache_adapter,
    embeddings_adapter,
    graph_adapter,
    vector_store_adapter,
)
from src.services.observations.main import observations_agent
from src.utils.dates import normalize_date_string
from src.utils.similarity.vectors import cosine_similarity
from src.lib.tracing.ingest_telemetry import (
    INGEST_DATA_OPERATION,
    INGEST_FILE_OPERATION,
    INGEST_STRUCTURED_OPERATION,
    INGEST_URL_OPERATION,
    kind_for_ingest_data,
    maybe_emit_ingestion_telemetry,
    now_ms,
    stamp_started_at,
    telemetry_extra,
)
from src.core.saving.ingest_task_errors import (
    format_task_error,
    log as ingest_error_log,
    log_task_failure,
    sanitize_task_error_text,
)
from src.workers.app import ingestion_app

PYPROJECT_PATH = Path(__file__).parent.parent.parent.parent / "pyproject.toml"
with open(PYPROJECT_PATH, "rb") as f:
    BRAIN_VERSION = tomllib.load(f)["project"]["version"]

NODE_RESOLUTION_SIMILARITY = 0.9
EVENT_RESOLUTION_NAME_SIMILARITY = 0.7
RELATIONSHIP_DEDUP_MAX_DISTANCE = 0.1

TASK_STATUS_RANK = {
    "queued": 0,
    "started": 1,
    "persisting": 2,
    "consolidating": 3,
    "completed": 4,
    "partial_failed": 4,
    "failed": 4,
}
TERMINAL_TASK_STATUSES = {"completed", "failed", "partial_failed"}


def _completed_ocr_page_count(existing: dict) -> int:
    value = existing.get("ocr_pages_accepted")
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def set_ingestion_task_status(
    task_id: str,
    brain_id: str,
    status: str,
    *,
    stage: Optional[str] = None,
    error: Optional[str] = None,
    errors: Optional[list] = None,
    counts: Optional[dict] = None,
    cost: Optional[dict] = None,
    group_tracking: Optional[str] = None,
    extra: Optional[dict] = None,
) -> dict:
    from src.core.saving.ingest_cost import IngestCostLedger, merge_cost_into_status_payload

    key = f"task:{task_id}"
    existing_raw = cache_adapter.get(key, brain_id=brain_id)
    if not existing_raw:
        getter = getattr(cache_adapter, "get_task", None)
        if callable(getter):
            existing_raw = getter(task_id, brain_id=brain_id)
    existing: dict = {}
    if existing_raw:
        try:
            if isinstance(existing_raw, bytes):
                existing_raw = existing_raw.decode("utf-8")
            existing = json.loads(existing_raw) if isinstance(existing_raw, str) else dict(existing_raw)
        except Exception:
            existing = {}
    previous = existing.get("status")
    if (previous == "partial_failed" or existing.get("ocr_partial")) and status == "completed":
        status = "partial_failed"
    if previous in TERMINAL_TASK_STATUSES and status not in TERMINAL_TASK_STATUSES:
        return existing
    if previous in {"completed", "partial_failed"} and status == "failed":
        return existing
    if _completed_ocr_page_count(existing) > 0 and status == "failed":
        return existing
    if previous and TASK_STATUS_RANK.get(status, -1) < TASK_STATUS_RANK.get(previous, -1):
        return existing
    payload = {
        **existing,
        "status": status,
        "task_id": task_id,
    }
    if stage is not None:
        payload["stage"] = stage
    if counts is not None:
        payload["counts"] = counts
    if status == "completed":
        payload.pop("error", None)
    elif error is not None:
        if isinstance(error, BaseException):
            payload["error"] = format_task_error(error)
        else:
            payload["error"] = sanitize_task_error_text(error, max_length=2000) or (
                "Ingestion failed" if status == "failed" else ""
            )
    elif status == "failed" and not payload.get("error"):
        payload["error"] = "Ingestion failed"
    if errors is not None:
        payload["errors"] = [
            {
                "message": str(item.get("message", item))[:500],
                **(
                    {"relationship": item.get("relationship")}
                    if isinstance(item, dict) and item.get("relationship")
                    else {}
                ),
            }
            for item in errors[:50]
        ]
    if extra:
        for extra_key, value in extra.items():
            if value is None:
                payload.pop(extra_key, None)
            else:
                payload[extra_key] = value
    if status == "started":
        from src.core.saving.effective_dates import INGEST_REFERENCE, enabled

        if enabled():
            payload.setdefault(
                INGEST_REFERENCE,
                existing.get(INGEST_REFERENCE) or payload.get("started_at_ms") or now_ms(),
            )
    stamp_started_at(payload, status)
    if cost is not None:
        payload = merge_cost_into_status_payload(
            payload, IngestCostLedger.from_dict(cost)
        )
    from src.core.saving.ingest_groups import normalize_group_tracking

    stamped = normalize_group_tracking(
        group_tracking if group_tracking is not None else payload.get("group_tracking"),
        strict=False,
    )
    if stamped:
        payload["group_tracking"] = stamped
    else:
        payload.pop("group_tracking", None)
    if status in TERMINAL_TASK_STATUSES:
        payload.pop("remote_ocr_deadline", None)
        record_terminal(brain_id, task_id, status)
    cache_adapter.set(
        key=key,
        value=json.dumps(payload),
        brain_id=brain_id,
        expires_in=3600 * 24 * 7,
    )
    if (
        status in TERMINAL_TASK_STATUSES
        and payload.get("group_tracking")
        and payload.get("cost")
    ):
        try:
            from src.core.saving.ingest_groups import credit_ingest_group

            credit_ingest_group(
                brain_id,
                payload.get("group_tracking"),
                task_id,
                status,
                payload.get("cost"),
            )
        except Exception as exc:
            print(f"[ingest-groups] credit failed for {task_id}: {exc}")
    if os.getenv("PROGRESSIVE_INGESTION_ENABLED") == "1":
        from src.core.saving.ingest_manifest import update_section
        update_section(brain_id, task_id, status, stage, payload.get("cost"), error)
    if previous not in TERMINAL_TASK_STATUSES and status in TERMINAL_TASK_STATUSES:
        maybe_emit_ingestion_telemetry(previous, payload)
    return payload



def nearest_existing_vector(candidates, exclude_id) -> Optional[object]:
    for candidate in candidates or []:
        if exclude_id is not None and str(candidate.id) == str(exclude_id):
            continue
        return candidate
    return None


def should_dedup_relationship(candidate, max_distance: float = RELATIONSHIP_DEDUP_MAX_DISTANCE) -> bool:
    return (
        candidate is not None
        and candidate.distance is not None
        and float(candidate.distance) < max_distance
    )


def _credit_repeated_fact(existing, relationship, brain_id) -> bool:
    from src.core.saving.identity import merge_source_chunk_ids
    from src.core.saving.source_citations import cited_chunk_ids, props_map

    props = props_map(existing)
    if props.get("invalid_at") or props.get("valid_to"):
        return False
    incoming = relationship.properties or {}
    before = cited_chunk_ids(props)
    merged = merge_source_chunk_ids(
        sorted(before), incoming.get("source_chunk_ids"), incoming.get("source_chunk_id"),
    )
    if set(merged) != before and getattr(existing, "uuid", None):
        graph_adapter.update_properties(
            existing.uuid, "relationship", brain_id=brain_id,
            new_properties={"source_chunk_ids": merged},
        )
    return True


def _entity_key(entity) -> Tuple[str, str, str]:
    entity_uuid = (getattr(entity, "uuid", None) or "").strip()
    return (
        entity_uuid,
        (entity.name or "").strip().lower(),
        (entity.type or "").strip().lower(),
    )


def _is_same_graph_node(graph_node: Node, entity) -> bool:
    if graph_node.uuid and graph_node.uuid == getattr(entity, "uuid", None):
        return True
    same_name = (graph_node.name or "").strip().lower() == (
        entity.name or ""
    ).strip().lower()
    labels = [str(label).strip().lower() for label in (graph_node.labels or [])]
    return same_name and (entity.type or "").strip().lower() in labels


def _normalize_relationship_dates(
    relationships: List[ArchitectAgentRelationship],
    reference_time: Optional[str] = None,
) -> None:
    from src.utils.dates import resolve_relative_date

    for relationship in relationships:
        for entity in (relationship.tail, relationship.tip):
            if (entity.type or "").strip().upper() == "DATE":
                entity.name = resolve_relative_date(entity.name, reference_time)
            if getattr(entity, "happened_at", None):
                entity.happened_at = resolve_relative_date(
                    entity.happened_at, reference_time
                )


def _prepare_architect_evidence(relationships, source_timestamp, effective_context):
    """Apply fact evidence while endpoint names still match the original text."""
    from src.core.saving.numeric_literals import retain_numeric_on_relationship

    if effective_context is not None:
        from src.core.saving.effective_dates import (
            EffectiveEvidence,
            apply_effective_stamp,
        )

        evidence = EffectiveEvidence(effective_context["text"], effective_context["metadata"])
        for relationship in relationships:
            props = relationship.properties or {}
            relationship.properties = apply_effective_stamp(
                props,
                source_timestamp=props.get("source_timestamp") or source_timestamp,
                recorded_at=effective_context["recorded_at"],
                extracted=evidence.for_fact(relationship),
                document_valid_at=effective_context["document_valid_at"],
            )

    for relationship in relationships:
        retain_numeric_on_relationship(relationship)


def _stamp_architect_fact(relationship, source_chunk_id, source_timestamp, source_key, effective_context):
    from src.core.saving.validity import (
        format_instant,
        parse_instant,
        stamp_valid_from,
        utc_now,
    )

    relationship.properties = stamp_provenance(
        relationship.properties,
        source_chunk_id=stamp_ids_or_fallback(
            relationship.properties, source_chunk_id
        ),
        source_timestamp=source_timestamp,
        source_key=source_key,
    )
    if effective_context is None:
        if (
            parse_instant(source_timestamp) is not None
            and not (relationship.properties or {}).get("valid_at")
        ):
            relationship.properties = {
                **(relationship.properties or {}),
                "valid_at": source_timestamp,
            }
        relationship.properties = stamp_valid_from(
            relationship.properties,
            source_timestamp,
            recorded_at=format_instant(utc_now()),
        )


def _resolve_relationship_entities(
    relationships: List[ArchitectAgentRelationship],
    brain_id: str,
    source_chunk_id: Optional[str] = None,
    source_timestamp: Optional[str] = None,
    source_key: Optional[str] = None,
    effective_context: Optional[dict] = None,
) -> None:
    unique_entities = {}
    for relationship in relationships:
        for entity in (relationship.tail, relationship.tip):
            unique_entities.setdefault(_entity_key(entity), entity)

    _prepare_architect_evidence(relationships, source_timestamp, effective_context)
    pre_stable_rel_ids = {
        id(relationship): stable_relationship_id(
            relationship.tail.uuid,
            relationship.name,
            relationship.tip.uuid,
            relationship.flow_key,
            getattr(relationship, "amount", None),
        )
        for relationship in relationships
    }

    embeddings_cache: dict = {}

    def _name_embedding(name: str):
        key = (name or "").strip().lower()
        if key not in embeddings_cache:
            try:
                vector = embeddings_adapter.embed_text(name)
                embeddings_cache[key] = vector.embeddings if vector else None
            except Exception:
                embeddings_cache[key] = None
        return embeddings_cache[key]

    def _uuid_match(entity) -> Optional[Node]:
        entity_uuid = (getattr(entity, "uuid", None) or "").strip()
        if not entity_uuid:
            return None
        try:
            return graph_adapter.get_by_uuid(entity_uuid, brain_id=brain_id)
        except Exception:
            return None

    def _exact_match(entity) -> Optional[Node]:
        try:
            return graph_adapter.get_by_identification_params(
                IdentificationParams(name=entity.name, entity_types=[entity.type]),
                brain_id=brain_id,
                entity_types=[entity.type],
            )
        except Exception:
            return None

    def _vector_match(entity) -> Optional[Node]:
        embedding = _name_embedding(entity.name)
        if not embedding:
            return None
        try:
            candidates = vector_store_adapter.search_vectors(
                embedding, brain_id=brain_id, store="nodes", k=5
            )
        except Exception:
            return None
        entity_type = (entity.type or "").strip().lower()
        ranked = []
        for candidate in candidates:
            metadata = candidate.metadata or {}
            candidate_uuid = metadata.get("uuid")
            labels = [
                str(label).strip().lower() for label in metadata.get("labels") or []
            ]
            if not candidate_uuid or entity_type not in labels:
                continue
            candidate_vectors = vector_store_adapter.get_by_ids(
                [candidate.id], store="nodes", brain_id=brain_id
            )
            if not candidate_vectors or not candidate_vectors[0].embeddings:
                continue
            similarity = cosine_similarity(embedding, candidate_vectors[0].embeddings)
            if similarity < NODE_RESOLUTION_SIMILARITY:
                continue
            node = graph_adapter.get_by_uuid(candidate_uuid, brain_id=brain_id)
            if node:
                ranked.append((similarity, node))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0], reverse=True)
        if len(ranked) >= 2 and abs(ranked[0][0] - ranked[1][0]) < 0.02:
            pool_nodes = [node for _, node in ranked[:5]]
            try:
                from src.core.agents.kg_agent import KGAgent

                kg_agent = KGAgent(
                    llm_adapter=llm_small_adapter,
                    cache_adapter=cache_adapter,
                    kg=graph_adapter,
                    vector_store=vector_store_adapter,
                    embeddings=embeddings_adapter,
                    database_desc=graph_adapter.graphdb_description,
                )
                adjudication = kg_agent.verify_entity_existence(
                    entity_name=entity.name,
                    entity_types=[entity.type] if entity.type else [],
                    entity_meta_description=getattr(entity, "description", None),
                    pool_nodes=pool_nodes,
                    brain_id=brain_id,
                )
                if getattr(adjudication, "exists", False) and getattr(
                    adjudication, "node", None
                ):
                    return adjudication.node
            except Exception as exc:
                print(f"[!] Entity adjudication failed for {entity.name}: {exc}")
            return None
        return ranked[0][1]

    resolutions: dict = {}
    for key, entity in unique_entities.items():
        uuid_hit = _uuid_match(entity)
        if uuid_hit:
            resolutions[key] = uuid_hit
            continue
        if key[2] == "event":
            continue
        node = _exact_match(entity) or _vector_match(entity)
        if node:
            resolutions[key] = node

    def _apply_resolutions():
        for relationship in relationships:
            for entity in (relationship.tail, relationship.tip):
                node = resolutions.get(_entity_key(entity))
                if node:
                    entity.uuid = node.uuid
                    entity.name = node.name
                    if getattr(node, "happened_at", None) and not entity.happened_at:
                        entity.happened_at = node.happened_at
                    existing_props = getattr(node, "properties", None) or {}
                    entity.properties = stamp_provenance(
                        entity.properties,
                        source_chunk_id=stamp_ids_or_fallback(
                            entity.properties, source_chunk_id
                        ),
                        source_timestamp=source_timestamp,
                        source_key=source_key,
                        existing_properties=existing_props,
                    )
                    if getattr(node, "description", None):
                        entity.description = _merge_description(
                            node.description, entity.description
                        )
                        aliases = list(existing_props.get("aliases") or [])
                        if entity.name and entity.name not in aliases and entity.name != node.name:
                            aliases.append(entity.name)
                        if aliases:
                            entity.properties = {
                                **(entity.properties or {}),
                                "aliases": aliases,
                            }

    _apply_resolutions()
    resolved_uuids = {node.uuid for node in resolutions.values()}

    for key, event in unique_entities.items():
        if key[2] != "event" or key in resolutions:
            continue
        uuid_hit = _uuid_match(event)
        if uuid_hit:
            resolutions[key] = uuid_hit
            continue
        anchor_uuids = set()
        for relationship in relationships:
            if (
                _entity_key(relationship.tip) == key
                and relationship.tail.uuid in resolved_uuids
            ):
                anchor_uuids.add(relationship.tail.uuid)
            if (
                _entity_key(relationship.tail) == key
                and relationship.tip.uuid in resolved_uuids
            ):
                anchor_uuids.add(relationship.tip.uuid)
        if not anchor_uuids:
            continue
        try:
            neighbor_map = graph_adapter.get_neighbors(
                list(anchor_uuids), of_types=["EVENT"], brain_id=brain_id
            )
        except Exception:
            continue
        candidate_counts: dict = {}
        candidate_nodes: dict = {}
        for pairs in (neighbor_map or {}).values():
            seen = set()
            for _, neighbor in pairs:
                if not neighbor or not neighbor.uuid or neighbor.uuid in seen:
                    continue
                seen.add(neighbor.uuid)
                candidate_nodes[neighbor.uuid] = neighbor
                candidate_counts[neighbor.uuid] = (
                    candidate_counts.get(neighbor.uuid, 0) + 1
                )
        event_embedding = _name_embedding(event.name)
        if not event_embedding:
            continue
        event_date = normalize_date_string(getattr(event, "happened_at", None))
        required_anchors = max(1, (len(anchor_uuids) + 1) // 2)
        best = None
        for candidate_uuid, count in candidate_counts.items():
            if count < required_anchors:
                continue
            candidate = candidate_nodes[candidate_uuid]
            candidate_date = normalize_date_string(
                getattr(candidate, "happened_at", None)
                or (candidate.properties or {}).get("happened_at")
            )
            if event_date and candidate_date and event_date != candidate_date:
                continue
            candidate_embedding = _name_embedding(candidate.name)
            if not candidate_embedding:
                continue
            similarity = cosine_similarity(event_embedding, candidate_embedding)
            if similarity < EVENT_RESOLUTION_NAME_SIMILARITY:
                continue
            if best is not None and abs(similarity - best[0]) < 0.02:
                best = None
                break
            if best is None or similarity > best[0]:
                best = (similarity, candidate)
        if best:
            resolutions[key] = best[1]

    _apply_resolutions()

    for relationship in relationships:
        _stamp_architect_fact(relationship, source_chunk_id, source_timestamp, source_key, effective_context)
        for entity in (relationship.tail, relationship.tip):
            entity.properties = stamp_provenance(
                entity.properties,
                source_chunk_id=stamp_ids_or_fallback(
                    entity.properties, source_chunk_id
                ),
                source_timestamp=source_timestamp,
                source_key=source_key,
            )
            if resolutions.get(_entity_key(entity)):
                continue
            entity.uuid = stable_node_id(
                entity.name,
                entity.type,
                getattr(entity, "happened_at", None),
                getattr(entity, "uuid", None),
            )
        current_uuid = getattr(relationship, "uuid", None)
        pre_stable = pre_stable_rel_ids.get(id(relationship))
        if current_uuid and pre_stable and current_uuid != pre_stable:
            continue
        relationship.uuid = stable_relationship_id(
            relationship.tail.uuid,
            relationship.name,
            relationship.tip.uuid,
            relationship.flow_key,
            getattr(relationship, "amount", None),
        )


def _merge_description(
    existing: Optional[str], incoming: Optional[str]
) -> Optional[str]:
    existing_clean = (existing or "").strip()
    incoming_clean = (incoming or "").strip()
    if not existing_clean:
        return incoming_clean or None
    if not incoming_clean:
        return existing_clean
    if incoming_clean.lower() in existing_clean.lower():
        return existing_clean
    if existing_clean.lower() in incoming_clean.lower():
        return incoming_clean
    return f"{existing_clean} | {incoming_clean}"


def _is_event_entity(entity) -> bool:
    if (getattr(entity, "type", None) or "").strip().lower() == "event":
        return True
    return any(
        (str(label) or "").strip().lower() == "event"
        for label in (getattr(entity, "labels", None) or [])
    )


def _relationship_flow_key(obj) -> str:
    props = getattr(obj, "properties", None) or {}
    return str(getattr(obj, "flow_key", None) or props.get("flow_key") or "").strip()


def _relationship_amount(obj):
    amount = getattr(obj, "amount", None)
    if amount is not None:
        return amount
    props = getattr(obj, "properties", None) or {}
    if isinstance(props, dict):
        return props.get("amount")
    return None


def _relationship_neighbor_map(
    relationship: ArchitectAgentRelationship,
    *,
    brain_id: str,
    neighbors=None,
):
    if neighbors is not None:
        return neighbors
    return graph_adapter.get_neighbors(
        [relationship.tail.uuid], brain_id=brain_id
    )


def _assign_relationship_interval(
    relationship: ArchitectAgentRelationship,
    *,
    brain_id: str,
    neighbors=None,
    superseded_chunk_ids=None,
    canonical_uuid: str | None = None,
) -> None:
    """Keep a closed interval intact when the same fact is observed again.

    Only outgoing same-endpoint edges are considered. Open edges reuse their
    identifier and original ``valid_from`` when the amount also matches.
    Distinct amounts keep separate open edges so a later source cannot
    overwrite a counter-value. Distinct ``flow_key`` values keep separate
    open edges when both sides have a key; otherwise reuse is by endpoints,
    name, and amount. An open edge whose source chunks this ingest just
    superseded is treated as closed so a revised amount cannot overwrite it.
    Closed edges get a new identifier keyed by the new start so MERGE cannot
    overwrite the historical interval. Neighbor lookup failures propagate so
    the caller can retry instead of merging onto a closed interval.
    """
    from src.core.saving.identity import stable_relationship_id, stable_uuid
    from src.core.saving.numeric_literals import amounts_differ
    from src.core.saving.validity import VALID_FROM, is_valid_at
    from src.core.saving.validity_cardinality import existing_edge_from_superseded_source

    amount_id = stable_relationship_id(
        relationship.tail.uuid,
        relationship.name,
        relationship.tip.uuid,
        relationship.flow_key,
        _relationship_amount(relationship),
    )
    base = relationship.uuid or amount_id
    neighbors = _relationship_neighbor_map(
        relationship, brain_id=brain_id, neighbors=neighbors
    )
    open_match = None
    closed_ids: list[str] = []
    rel_flow = _relationship_flow_key(relationship)
    incoming_amount = _relationship_amount(relationship)
    for predicate, neighbor in (neighbors or {}).get(relationship.tail.uuid) or []:
        if not predicate or not neighbor:
            continue
        if (getattr(predicate, "direction", None) or "").strip().lower() != "out":
            continue
        if neighbor.uuid != relationship.tip.uuid:
            continue
        if (predicate.name or "").strip().upper() != (relationship.name or "").strip().upper():
            continue
        pred_flow = _relationship_flow_key(predicate)
        if rel_flow and pred_flow and rel_flow != pred_flow:
            continue
        if amounts_differ(_relationship_amount(predicate), incoming_amount):
            continue
        props = getattr(predicate, "properties", None) or {}
        uuid = getattr(predicate, "uuid", None)
        if existing_edge_from_superseded_source(props, superseded_chunk_ids):
            if uuid:
                closed_ids.append(str(uuid))
            continue
        if is_valid_at(props, None, deprecated=bool(getattr(predicate, "deprecated", False))):
            open_match = predicate
            break
        if uuid:
            closed_ids.append(str(uuid))
    if open_match is not None:
        relationship.uuid = open_match.uuid or base
        existing = getattr(open_match, "properties", None) or {}
        if existing.get(VALID_FROM):
            props = dict(relationship.properties or {})
            if props.get("valid_at_source"):
                from src.core.saving.effective_dates import START_KEYS

                # The open interval already exists. Never label its preserved
                # start using a later observation's date/precision/provenance.
                for key in START_KEYS:
                    if key in existing:
                        props[key] = existing[key]
                    else:
                        props.pop(key, None)
            props[VALID_FROM] = existing[VALID_FROM]
            relationship.properties = props
        return
    if closed_ids:
        start = (relationship.properties or {}).get(VALID_FROM) or (
            relationship.properties or {}
        ).get("source_timestamp")
        token = str(start or "") or "|".join(sorted(closed_ids))
        candidate = stable_uuid("rel-interval", amount_id, token)
        existing = set(closed_ids)
        n = 0
        while candidate in existing:
            n += 1
            candidate = stable_uuid("rel-interval", amount_id, token, str(n))
        relationship.uuid = candidate
        return
    # A batch-resolved duplicate may carry an existing non-standard UUID.
    # An open or closed historical interval above still takes precedence.
    relationship.uuid = canonical_uuid or amount_id


def _invalidate_superseded_relationships(
    relationship: ArchitectAgentRelationship,
    *,
    brain_id: str,
    superseded_chunk_ids: list[str] | tuple[str, ...] | None = None,
    neighbors=None,
) -> None:
    """Close an older outgoing edge only when it is single-valued or source-revision-driven.

    Event hub legs are never invalidated. Multi-valued types such as WORKS_WITH
    and APPLIES_TO accumulate unless the existing edge came from a chunk this
    ingest just superseded.
    """
    if _is_event_entity(relationship.tail) or _is_event_entity(relationship.tip):
        return
    if not (relationship.tail.type or "").strip() or not (
        relationship.tip.type or ""
    ).strip():
        return
    neighbors = _relationship_neighbor_map(
        relationship, brain_id=brain_id, neighbors=neighbors
    )
    from src.core.saving.effective_dates import COARSE_PRECISIONS, enabled
    from src.core.saving.numeric_literals import amounts_differ
    from src.core.saving.source_revision_lock import source_revision_checkpoint
    from src.core.saving.validity_cardinality import (
        existing_edge_from_superseded_source,
        should_close_outgoing_edge,
    )

    if enabled() and (relationship.properties or {}).get("valid_at_precision") in COARSE_PRECISIONS:
        return
    pairs = (neighbors or {}).get(relationship.tail.uuid) or []
    valid_at = (relationship.properties or {}).get("valid_at") or (
        relationship.properties or {}
    ).get("source_timestamp")
    if (relationship.properties or {}).get("valid_at_source"):
        valid_at = (relationship.properties or {}).get("valid_from")
    incoming_amount = _relationship_amount(relationship)
    for predicate, neighbor in pairs:
        if not predicate or not neighbor:
            continue
        if (getattr(predicate, "direction", None) or "").strip().lower() != "out":
            continue
        if _is_event_entity(neighbor):
            continue
        if (predicate.name or "").strip().upper() != (relationship.name or "").strip().upper():
            continue
        props = getattr(predicate, "properties", None) or {}
        superseded = existing_edge_from_superseded_source(props, superseded_chunk_ids)
        if amounts_differ(_relationship_amount(predicate), incoming_amount) and not superseded:
            continue
        if neighbor.uuid == relationship.tip.uuid and not superseded:
            continue
        if getattr(predicate, "uuid", None) == relationship.uuid:
            continue
        if props.get("invalid_at") or props.get("valid_to"):
            continue
        incoming_key = str((relationship.properties or {}).get("source_key") or "").strip()
        if not should_close_outgoing_edge(
            relationship_name=relationship.name,
            existing_properties=props,
            superseded_chunk_ids=superseded_chunk_ids,
            incoming_source_key=incoming_key or None,
            require_same_source=True,
        ):
            continue
        source_revision_checkpoint()
        try:
            from src.core.saving.validity import close_validity, format_instant, parse_instant, utc_now

            closed_at = valid_at or format_instant(utc_now())
            reason = (
                "source revision replaced this edge"
                if existing_edge_from_superseded_source(props, superseded_chunk_ids)
                else "single-valued predicate replaced"
            )
            closed = close_validity(
                props,
                closed_at=closed_at,
                superseded_by=getattr(relationship, "uuid", None),
                reason=reason,
            )
            graph_adapter.update_properties(
                predicate.uuid,
                "relationship",
                brain_id=brain_id,
                new_properties={
                    "invalid_at": closed.get("invalid_at") or closed_at,
                    "deprecated": True,
                    "valid_to": closed.get("valid_to")
                    or format_instant(parse_instant(closed_at) or utc_now()),
                    "superseded_by": closed.get("superseded_by")
                    or getattr(relationship, "uuid", None),
                    "retired_reason": closed.get("retired_reason") or reason,
                },
            )
        except Exception as exc:
            print(f"[!] Failed to invalidate relationship {predicate.uuid}: {exc}")

def format_textual_data(data: dict, include_keys: bool = True) -> str:
    def format_value(v):
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            return ", ".join(str(item) for item in v)
        return str(v)

    if include_keys:
        return "\n".join(f"{k}: {format_value(v)}" for k, v in data.items())
    return "\n".join(format_value(v) for v in data.values())


def source_text_from_payload(payload: IngestionTaskArgs) -> str:
    if payload.data.data_type == IngestionTaskDataType.TEXT.value:
        return payload.data.text_data
    return json.dumps(payload.data.json_data)


def labels_for_graph_node(labels: List[str]) -> List[str]:
    from src.lib.cypher_safety import InvalidCypherIdentifier, clean_label

    if not labels:
        raise InvalidCypherIdentifier(
            "At least one label is required",
            kind="label",
            value=labels,
        )
    clean_label(labels[0])
    kept: List[str] = [labels[0]]
    for extra in labels[1:]:
        try:
            clean_label(extra)
        except InvalidCypherIdentifier:
            continue
        if extra not in kept:
            kept.append(extra)
    return kept


def add_graph_nodes(graph_adapter, nodes: List[Node], brain_id: str):
    from src.lib.cypher_safety import InvalidCypherIdentifier, original_type_properties

    if not nodes:
        return []
    safe: List[Node] = []
    for node in nodes:
        try:
            kept_labels = labels_for_graph_node(list(node.labels or []))
        except InvalidCypherIdentifier as exc:
            print(f"[!] Skipping node {node.uuid} with invalid labels {node.labels}: {exc}")
            continue
        properties = {**(node.properties or {}), **original_type_properties(kept_labels)}
        safe.append(node.model_copy(update={"labels": kept_labels, "properties": properties}))
    if not safe:
        return []
    return graph_adapter.add_nodes(safe, brain_id=brain_id)


def graph_ingest_account(
    relationship,
    *,
    requested_new_nodes: List[Node],
    added_nodes: List[Node],
    subject_exists: bool,
    object_exists: bool,
) -> Tuple[List[dict], Optional[dict], bool]:
    added_ids = {
        node.uuid for node in (added_nodes or []) if getattr(node, "uuid", None)
    }
    skipped = [
        node
        for node in requested_new_nodes
        if getattr(node, "uuid", None) and node.uuid not in added_ids
    ]
    item_errors = [
        {
            "node": node.name or node.uuid,
            "uuid": node.uuid,
            "message": f"invalid graph label on {node.name or node.uuid}",
        }
        for node in skipped
    ]
    skipped_ids = {node.uuid for node in skipped}
    write_edge = (
        relationship.tail.uuid not in skipped_ids
        and relationship.tip.uuid not in skipped_ids
    )
    node_touches = []
    seen_nodes = set()
    for entity, existed in (
        (relationship.tail, subject_exists),
        (relationship.tip, object_exists),
    ):
        if entity.uuid in seen_nodes:
            continue
        seen_nodes.add(entity.uuid)
        if entity.uuid in skipped_ids:
            continue
        if not write_edge and existed:
            continue
        if not write_edge and entity.uuid not in added_ids:
            continue
        node_touches.append(
            {
                "uuid": entity.uuid,
                "created": not existed,
                "v_id": (entity.properties or {}).get("v_id"),
                "name": entity.name,
            }
        )
    ledger = None
    if node_touches or write_edge:
        ledger = {
            "nodes": node_touches,
            "edges": [],
        }
    return item_errors, ledger, write_edge


def _run_ingest_commit_hooks(payload):
    from src.core.saving.ingest_commit_hooks import run_ingest_commit_hooks

    run_ingest_commit_hooks(payload)


def _commit_snapshot(payload):
    return {
        "brain_id": getattr(payload, "brain_id", None),
        "source_timestamp": getattr(payload, "source_timestamp", None),
        "meta_keys": dict(getattr(payload, "meta_keys", None) or {}),
    }


def _payload_from_commit_snapshot(snapshot, brain_id):
    if not snapshot:
        return None
    from types import SimpleNamespace

    return SimpleNamespace(
        brain_id=snapshot.get("brain_id") or brain_id,
        source_timestamp=snapshot.get("source_timestamp"),
        meta_keys=snapshot.get("meta_keys") or {},
    )


def _source_revision_time(source_timestamp, metadata):
    from src.core.saving.effective_dates import enabled

    # Valid-time boundary only. The original source timestamp is passed
    # separately to prepare_source_revision to order document publications.
    meta = metadata or {}
    if enabled() and meta.get("valid_at_source") in {
        "explicit", "extracted", "ingest_fallback",
    }:
        return meta.get("valid_from") or source_timestamp
    return source_timestamp


def _commit_successful_ingest(payload, superseded_ids=None, new_chunk_id=None):
    from src.core.saving.source_revision_lock import source_revision_checkpoint
    from src.core.saving.validity import format_instant, parse_instant, utc_now

    source_revision_checkpoint()
    ids = [str(item) for item in (superseded_ids or []) if item]
    if ids:
        close_at = _source_revision_time(
            getattr(payload, "source_timestamp", None), getattr(payload, "meta_keys", None),
        ) or format_instant(utc_now())
        data_adapter.mark_text_chunks_superseded(
            ids,
            close_at,
            payload.brain_id,
            superseded_by=str(new_chunk_id) if new_chunk_id else None,
            valid_to=format_instant(parse_instant(close_at) or utc_now()),
        )
    _run_ingest_commit_hooks(payload)


def _unpublish_failed_revision(brain_id, chunk_id):
    if not brain_id or not chunk_id:
        return
    from src.core.saving.validity import format_instant, utc_now

    if isinstance(chunk_id, (list, tuple, set)):
        ids = [str(item) for item in chunk_id if item]
    else:
        ids = [str(chunk_id)]
    if not ids:
        return
    stamp = format_instant(utc_now())
    data_adapter.mark_text_chunks_superseded(
        ids,
        stamp,
        brain_id,
        valid_to=stamp,
    )


def _lookup_previous_document_chunk(
    brain_id, document_key, chunk_index, saved_in_memory
):
    cached = saved_in_memory.get(int(chunk_index))
    if cached is not None:
        return cached
    getter = getattr(data_adapter, "get_text_chunks", None)
    if getter is None:
        return None
    lookups = [{"document_key": document_key}, {"source_key": document_key}]
    for metadata_eq in lookups:
        try:
            chunks, _total = getter(
                brain_id,
                limit=80,
                skip=0,
                metadata_eq=metadata_eq,
            )
        except Exception:  # pylint: disable=broad-exception-caught
            continue
        for chunk in chunks or []:
            meta = getattr(chunk, "metadata", None) or {}
            if passage_is_replaced(meta):
                continue
            if document_key_of(meta) not in {None, document_key}:
                continue
            if chunk_index_of(meta) == int(chunk_index):
                return chunk
    return None


def _embed_saved_passage(brain_id, text_chunk, chunk_meta):
    from src.core.saving.source_revision_lock import source_revision_checkpoint

    text_chunk_vector = embeddings_adapter.embed_text(text_chunk.text)
    text_chunk_vector.metadata = {
        **chunk_meta,
        "resource_id": text_chunk.id,
    }
    source_revision_checkpoint()
    stored = vector_store_adapter.add_vectors(
        [text_chunk_vector],
        "data",
        brain_id=brain_id,
    )
    if stored:
        return str(stored[0])
    return None


def _persist_source_passages(payload, source_text, metadata, created_ids):
    passages = split_ingest_passages(source_text, metadata)
    source_key = str(metadata.get("source_key") or "").strip() or None
    saved_chunks = []
    vector_ids = {}
    saved_in_memory: dict[int, Any] = {}

    def _lookup_previous_chunk(document_key, chunk_index):
        return _lookup_previous_document_chunk(
            payload.brain_id, document_key, chunk_index, saved_in_memory
        )

    for chunk_index, piece in passages:
        chunk_meta = stamp_ingest_chunk_metadata(
            piece,
            stamp_document_identity(
                metadata,
                source_key=source_key,
                chunk_index=chunk_index,
            ),
            lookup_previous=_lookup_previous_chunk,
        )
        text_chunk = data_adapter.save_text_chunk(
            TextChunk(
                text=piece,
                metadata=chunk_meta or None,
                brain_version=BRAIN_VERSION,
            ),
            brain_id=payload.brain_id,
        )
        saved_chunks.append(text_chunk)
        saved_in_memory[int(chunk_index)] = text_chunk
        created_ids.append(str(text_chunk.id))
        _append_created_chunk(text_chunk)
        vector_id = _embed_saved_passage(payload.brain_id, text_chunk, chunk_meta)
        if vector_id:
            vector_ids[text_chunk.id] = vector_id
    return saved_chunks, vector_ids


_CREATED_CHUNK_IDS: ContextVar[list[str] | None] = ContextVar(
    "created_chunk_ids", default=None
)
_CREATED_CHUNKS: ContextVar[list[Any] | None] = ContextVar(
    "created_chunks", default=None
)


def _append_created_chunk(text_chunk):
    created_chunks = _CREATED_CHUNKS.get()
    if created_chunks is not None:
        created_chunks.append(text_chunk)


def _save_source_with_created_chunks(
    payload, source_text, task_id, created_chunk_ids, created_chunks
):
    token = _CREATED_CHUNK_IDS.set(created_chunk_ids)
    chunk_token = _CREATED_CHUNKS.set(created_chunks)
    try:
        return _save_source(payload, source_text, task_id)
    finally:
        _CREATED_CHUNK_IDS.reset(token)
        _CREATED_CHUNKS.reset(chunk_token)


def _mapped_observation_rows(
    observations, source_text, created_chunks, created_chunk_ids, text_chunk, metadata
):
    fallback_ids = list(created_chunk_ids) or [str(text_chunk.id)]
    rows = []
    for observation in observations or []:
        mapped_ids = observation_chunk_ids(
            observation,
            source_text,
            created_chunks,
            fallback_ids,
        )
        for chunk_id in mapped_ids or [str(text_chunk.id)]:
            rows.append(
                Observation(
                    text=observation,
                    metadata=metadata,
                    resource_id=chunk_id,
                )
            )
    return rows


def _save_source(payload, source_text, task_id=None):
    created_ids = _CREATED_CHUNK_IDS.get()
    from src.core.saving.ingest_effects import remember, stamp_task_ids
    from src.core.saving.source_revision_lock import source_revision_checkpoint

    source_revision_checkpoint()
    metadata = dict(payload.meta_keys or {})
    if task_id:
        metadata["ingest_task_ids"] = stamp_task_ids(metadata.get("ingest_task_ids"), task_id)
    tracked_ids = created_ids if created_ids is not None else []
    try:
        saved_chunks, vector_ids = _persist_source_passages(
            payload, source_text, metadata, tracked_ids
        )
    except Exception:
        _unpublish_failed_revision(payload.brain_id, tracked_ids)
        raise
    if task_id:
        remember(
            payload.brain_id,
            task_id,
            {
                "created_chunk_ids": [str(chunk.id) for chunk in saved_chunks],
                "chunk_vector_ids": vector_ids,
            },
        )

    return saved_chunks[0]


@ingestion_app.task(bind=True, acks_late=True, reject_on_worker_lost=True)
@guard_worker(lambda args: args.get("brain_id", "default"))
@tracked_worker(lambda args: args.get("brain_id", "default"))
def ingest_data(self, args: dict):
    """
    Ingest a payload into the system, persist its content and metadata, generate embeddings and observations, and trigger knowledge-graph enrichment.

    Parameters:
        args (dict): Raw task arguments parsed into an IngestionTaskArgs model; must include a brain_id and data payload.

    Returns:
        task_id (str): The identifier of the ingestion task (Celery request id) that was created/updated.
    """

    staged_root = (getattr(self.request, "headers", None) or {}).get("staged_ingestion_root")
    if isinstance(staged_root, str) and staged_root:
        from src.core.saving.ingest_worker import execute_staged_unit

        execute_staged_unit(
            args.get("brain_id", "default"),
            staged_root,
            self.request.id,
            lambda: _ingest_data(self, args, staged=True),
        )
        return self.request.id

    return _ingest_data(self, args)


@ingestion_app.task(bind=True, acks_late=True, reject_on_worker_lost=True)
@guard_worker(lambda args: args.get("brain_id", "default"))
@tracked_worker(lambda args: args.get("brain_id", "default"))
def ingest_batch_extract(self, args: dict):
    """Only new workers recognize this task. Never fall back to per-unit resolution."""
    from src.core.saving.batch_resolve_lock import batch_enabled, batch_extract_slot
    from src.core.saving.ingest_worker import execute_staged_unit

    root = (getattr(self.request, "headers", None) or {}).get("staged_ingestion_root")
    if not batch_enabled() or not isinstance(root, str) or not root:
        raise Ignore()
    brain_id = args.get("brain_id", "default")
    with batch_extract_slot(brain_id) as acquired:
        if not acquired:
            # No claim taken; the staged dispatcher will retry pending work.
            return self.request.id
        execute_staged_unit(
            brain_id, root, self.request.id,
            lambda: _ingest_data(self, args, staged=True, resolve_mode="batch"),
        )
    return self.request.id


def _effective_ingest_started_at(args, status, fallback_ms, *, precise=False):
    from src.core.saving.effective_dates import INGEST_REFERENCE
    from src.core.saving.validity import format_instant, parse_instant

    # New tasks carry a broker-/staging-persisted reference. In-flight messages
    # without it use their first worker start from existing task status.
    accepted = parse_instant(args.get(INGEST_REFERENCE))
    first_ms = (status or {}).get(INGEST_REFERENCE) or fallback_ms
    started_at = accepted or parse_instant(first_ms / 1000)
    if precise:
        return started_at.isoformat().replace("+00:00", "Z")
    return format_instant(started_at)


def _ingest_data(self, args, *, staged=False, resolve_mode=None):
    if resolve_mode == "batch":
        from src.core.saving.batch_resolve_lock import batch_enabled, extract_checkpoint
        from src.core.saving.ingest_write_buffer import writes_are_staged

        if not staged or not batch_enabled() or not writes_are_staged():
            raise RuntimeError("Batch extraction requires an enabled staged claim")
    if not staged and os.getenv("PROGRESSIVE_INGESTION_ENABLED") == "1":
        from src.core.saving.ingest_manifest import claim_section_execution
        if not claim_section_execution(args.get("brain_id", "default"), self.request.id, bool((getattr(self.request, "delivery_info", None) or {}).get("redelivered"))):
            return self.request.id
    payload = None
    started_at_ms = now_ms()
    cost_ledger = None
    new_chunk_id = None
    created_chunk_ids: list[str] = []
    created_chunks: list[Any] = []
    revision_guards = ExitStack()
    try:
        payload = IngestionTaskArgs(**args)
        from src.config import validate_pipeline_mode

        validate_pipeline_mode(config.pipeline_mode)
        source_text = source_text_from_payload(payload)

        initial_status = set_ingestion_task_status(
            self.request.id,
            payload.brain_id,
            "started",
            stage="source",
            group_tracking=payload.group_tracking,
            extra=telemetry_extra(
                operation=INGEST_DATA_OPERATION,
                kind=kind_for_ingest_data(payload),
                pipeline_mode=config.pipeline_mode,
                started_at_ms=started_at_ms,
                size_chars=len(source_text or ""),
            ),
        )

        payload.meta_keys = (
            {
                f"{k.replace(' ', '_').lower()}": v
                for k, v in payload.meta_keys.items()
                if v is not None
            }
            if payload.meta_keys
            else None
        )

        payload.identification_params = (
            {
                f"{k.replace(' ', '_').lower()}": v
                for k, v in payload.identification_params.items()
                if v is not None
            }
            if payload.identification_params
            else None
        )

        from src.core.saving.source_passages import (
            assign_revision_source_key,
            prepare_source_revision,
            shared_source_key,
            source_key_from_meta,
        )
        from src.core.saving.validity import format_instant, parse_instant, stamp_valid_from, utc_now

        from src.core.saving.effective_dates import (
            REVISION_HINT, EffectiveEvidence, apply_effective_stamp, enabled as effective_dates_enabled,
        )

        superseded_ids: list[str] = []
        effective_dates = effective_dates_enabled()
        accepted_at = (
            _effective_ingest_started_at(args, initial_status, started_at_ms, precise=True)
            if effective_dates else None
        )
        recorded_at = format_instant(parse_instant(accepted_at) or utc_now())
        original_validity = dict(payload.meta_keys or {})
        original_source_timestamp = payload.source_timestamp
        source_instant = parse_instant(payload.source_timestamp)
        if source_instant is not None:
            payload.source_timestamp = format_instant(source_instant)
        if not payload.meta_keys:
            payload.meta_keys = {}
        assign_revision_source_key(
            payload.meta_keys,
            source_text,
            brain_id=payload.brain_id,
        )
        effective_context = None
        if effective_dates:
            source_metadata = {
                k: original_validity[k]
                for k in ("document_date", "session_date")
                if k in original_validity
            }
            effective_context = {
                "text": source_text,
                "metadata": source_metadata,
                "recorded_at": recorded_at,
                "source_timestamp": original_source_timestamp,
                "document_valid_at": (
                    original_validity.get("valid_at") or original_validity.get("valid_from")
                ),
            }
            evidence = EffectiveEvidence(source_text, source_metadata)
            payload.meta_keys = apply_effective_stamp(
                payload.meta_keys,
                source_timestamp=original_source_timestamp,
                recorded_at=recorded_at,
                extracted=evidence.for_passage(),
            )
        shared_key = shared_source_key(payload.meta_keys) if effective_dates or resolve_mode == "batch" else None
        if shared_key and not staged:
            from src.core.saving.source_revision_lock import source_revision_guard

            revision_guards.enter_context(source_revision_guard(payload.brain_id, shared_key))
            # A staged publisher on another host may have reserved the brain
            # while this direct worker waited for the source lease.
            if os.getenv("STAGED_INGESTION_ENABLED") == "1":
                from src.core.saving import ingest_access_gate
                from src.core.saving.source_revision_lock import (
                    LOCK_TIMEOUT,
                    SourceRevisionLockUnavailable,
                )

                gate = ingest_access_gate._gates(payload.brain_id).find_one({"_id": "publication"})
                if gate and gate.get("publication"):
                    raise SourceRevisionLockUnavailable(LOCK_TIMEOUT)

        def capture_basis(key, chunk_ids):
            from src.core.saving.ingest_write_buffer import capture_operation

            if not capture_operation(payload.brain_id, {
                "adapter": "revision",
                "method": "check_basis",
                "args": {"source_key": key, "chunk_ids": chunk_ids},
            }):
                raise RuntimeError("Missing staging buffer for source revision")

        revision = prepare_source_revision(
            data_adapter,
            brain_id=payload.brain_id,
            source_text=source_text,
            meta_keys=payload.meta_keys,
            source_timestamp=original_source_timestamp if effective_dates else payload.source_timestamp,
            recorded_at=accepted_at or recorded_at,
            effective_close_at=_source_revision_time(payload.source_timestamp, payload.meta_keys)
            if effective_dates else None,
            order_by_publication=effective_dates,
            revision_override=bool(
                shared_key and payload.revision_override
                and str(payload.meta_keys.get("source_id") or "").strip() == shared_key
            ),
            crawl_revision=payload.crawl_revision,
            on_revision_basis=capture_basis if staged and shared_key else None,
            out_superseded=superseded_ids,
        )
        if revision in {"unchanged", "skipped_stale", "skipped_ambiguous"}:
            from src.core.saving.ingest_effects import remember

            remember(payload.brain_id, self.request.id, {})
            skipped = revision != "unchanged"
            if skipped:
                print(f"[ingest] task={self.request.id} revision_status={revision}")
            else:
                _commit_successful_ingest(payload)
            set_ingestion_task_status(
                self.request.id,
                payload.brain_id,
                "completed",
                stage="completed",
                group_tracking=payload.group_tracking,
                **({
                    "extra": {
                        "revision_status": revision,
                        **({"revision_hint": REVISION_HINT} if revision == "skipped_ambiguous" else {}),
                    },
                } if skipped else {}),
            )
            return revision if staged and skipped else self.request.id

        if not effective_dates:
            payload.meta_keys = stamp_valid_from(
                payload.meta_keys, payload.source_timestamp, recorded_at=recorded_at
            )

        checkpoint()
        text_chunk = _save_source_with_created_chunks(
            payload,
            source_text,
            self.request.id,
            created_chunk_ids,
            created_chunks,
        )
        new_chunk_id = str(text_chunk.id)

        if config.pipeline_mode == "lightweight":
            print("[DEBUG (ingest_data)]: Lightweight pipeline mode selected")

        from src.core.saving.ingest_cost import IngestCostLedger, estimate_tokens, track_stage

        cost_ledger = IngestCostLedger()
        with track_stage(cost_ledger, "embed"):
            cost_ledger.embed.add_usage(calls=max(len(created_chunk_ids), 1))

        if payload.skip_enrichment:
            _commit_successful_ingest(payload, superseded_ids, new_chunk_id)
            set_ingestion_task_status(
                self.request.id,
                payload.brain_id,
                "completed",
                stage="completed",
                cost=cost_ledger.to_dict(),
            )
            return self.request.id

        if config.pipeline_mode == "accurate" and config.run_observations:
            with track_stage(cost_ledger, "observations"):
                observations = observations_agent.observe(
                    text=source_text,
                    observate_for=payload.observate_for,
                    context=None,
                )
                cost_ledger.observations.add_usage(
                    input_tokens=estimate_tokens(source_text),
                    output_tokens=estimate_tokens("\n".join(observations or [])),
                    calls=1,
                )

            checkpoint()
            saved_observations = data_adapter.save_observations(
                _mapped_observation_rows(
                    observations,
                    source_text,
                    created_chunks,
                    created_chunk_ids,
                    text_chunk,
                    payload.meta_keys,
                ),
                brain_id=payload.brain_id,
            )
            from src.core.saving.ingest_effects import remember

            remember(
                payload.brain_id,
                self.request.id,
                {
                    "observations": [
                        {
                            "id": item.id,
                            "resource_id": getattr(item, "resource_id", text_chunk.id),
                        }
                        for item in saved_observations or []
                        if getattr(item, "id", None)
                    ]
                },
            )

        checkpoint()
        enrich_result = enrich_kg_from_input(
            source_text,
            brain_id=payload.brain_id,
            source_chunk_id=text_chunk.id,
            source_timestamp=payload.source_timestamp,
            source_key=source_key_from_meta(payload.meta_keys),
            preferred_extraction_entities=payload.preferred_extraction_entities,
        )
        remap_enrichment_relationships(
            enrich_result.enrichment_relationships,
            source_text,
            created_chunks,
            created_chunk_ids,
        )
        cost_ledger.merge(
            IngestCostLedger.from_dict(getattr(enrich_result, "cost", None))
        )
        parent_task_id = self.request.id
        set_ingestion_task_status(
            parent_task_id,
            payload.brain_id,
            "started",
            stage="enriched",
            cost=cost_ledger.to_dict(),
        )
        if resolve_mode == "batch":
            extract_checkpoint()
            checkpoint()
            with track_stage(cost_ledger, "embed"):
                extracted = extract_architect_relationships(
                    enrich_result.enrichment_relationships,
                    brain_id=payload.brain_id,
                    parent_task_id=parent_task_id,
                    source_chunk_id=new_chunk_id,
                    source_key=source_key_from_meta(payload.meta_keys),
                    source_timestamp=payload.source_timestamp,
                    effective_context=effective_context,
                    superseded_chunk_ids=superseded_ids,
                    session_id=enrich_result.session_id,
                    cost_ledger=cost_ledger,
                )
            extract_checkpoint()
            checkpoint()
            from src.core.saving.ingest_write_buffer import capture_operation

            if not capture_operation(payload.brain_id, {
                "adapter": "batch", "method": "extract", "args": extracted,
            }):
                raise RuntimeError("Missing staging buffer for batch extract")
            # No consolidator, graph reads/writes or child tasks before the
            # identity lease. Supersessions are still buffered under this claim.
            _commit_successful_ingest(payload, superseded_ids, new_chunk_id)
            set_ingestion_task_status(
                parent_task_id, payload.brain_id, "started", stage="extracted",
                counts={"relationships": len(extracted["relationships"])},
                cost=cost_ledger.to_dict(),
            )
            return parent_task_id
        steps = []
        if enrich_result.enrichment_relationships:
            set_ingestion_task_status(
                parent_task_id,
                payload.brain_id,
                "persisting",
                stage="persisting",
                counts={
                    "relationships": len(enrich_result.enrichment_relationships),
                },
                cost=cost_ledger.to_dict(),
            )
            steps.append(
                process_architect_relationships.si(
                    {
                        "relationships": enrich_result.enrichment_relationships,
                        "brain_id": enrich_result.brain_id,
                        "session_id": enrich_result.session_id,
                        "parent_task_id": parent_task_id,
                        "superseded_chunk_ids": superseded_ids,
                        **({"effective_context": effective_context}
                           if effective_context is not None else {}),
                    }
                )
            )
        if enrich_result.should_consolidate:
            set_ingestion_task_status(
                parent_task_id,
                payload.brain_id,
                "consolidating",
                stage="consolidating",
                cost=cost_ledger.to_dict(),
            )
            steps.append(
                consolidate_graph_async.si(
                    enrich_result.session_id,
                    enrich_result.brain_id,
                    enrich_result.ingestion_session_id,
                    enrich_result.enrichment_relationships,
                )
            )
        steps.append(
            finalize_ingestion_task.si(
                parent_task_id,
                payload.brain_id,
                "completed",
                None,
                None,
                None,
                cost_ledger.to_dict(),
                _commit_snapshot(payload),
                list(superseded_ids),
                new_chunk_id,
            )
        )
        if staged or shared_key:
            # Named direct revisions must keep the same guard through closure
            # and finalization, not release it before a queued child starts.
            for step in steps:
                checkpoint()
                step.type.run(*step.args, **step.kwargs)
            return parent_task_id

        from celery import chain

        from src.core.saving.pipeline_runtime import _context
        context = _context.get()
        headers = chain_headers()
        if context:
            headers["pipeline_operation"] = context
        if headers:
            for step in steps:
                step.set(headers=headers)
        checkpoint()
        chain(*steps).apply_async(
            link_error=mark_ingestion_chain_failed.s(
                parent_task_id, payload.brain_id, created_chunk_ids or new_chunk_id
            )
        )
        return parent_task_id

    except Ignore:
        raise
    except Exception as e:
        brain_id = payload.brain_id if payload else args.get("brain_id", "default")
        _unpublish_failed_revision(brain_id, created_chunk_ids or new_chunk_id)
        extra = telemetry_extra(
            operation=INGEST_DATA_OPERATION,
            kind=kind_for_ingest_data(payload) if payload else "text",
            pipeline_mode=config.pipeline_mode,
            started_at_ms=started_at_ms,
        )
        error_code = getattr(e, "code", None)
        if error_code:
            extra["error_code"] = str(error_code)
        if getattr(e, "retryable", False):
            extra["retryable"] = True
        log_task_failure(self.request.id, "extract", e)
        set_ingestion_task_status(
            self.request.id,
            brain_id,
            "failed",
            stage="extract",
            error=format_task_error(e),
            cost=cost_ledger.to_dict() if cost_ledger is not None else None,
            extra=extra,
        )
        raise
    finally:
        revision_guards.close()


@ingestion_app.task(bind=True)
@guard_worker(lambda parent_task_id, brain_id="default", *args, **kwargs: brain_id)
@tracked_worker(lambda parent_task_id, brain_id="default", *args, **kwargs: brain_id)
def finalize_ingestion_task(
    self,
    parent_task_id: str,
    brain_id: str = "default",
    status: str = "completed",
    error: Optional[str] = None,
    errors: Optional[list] = None,
    counts: Optional[dict] = None,
    cost: Optional[dict] = None,
    commit_payload: Optional[dict] = None,
    superseded_ids: Optional[list] = None,
    new_chunk_id: Optional[str] = None,
):
    try:
        try:
            graph_adapter.rebuild_topic_index(brain_id)
        except Exception as e:
            print(f"[!] Topic index rebuild failed: {e}")
        if status == "completed":
            snapshot = _payload_from_commit_snapshot(commit_payload, brain_id)
            if snapshot is not None:
                _commit_successful_ingest(snapshot, superseded_ids, new_chunk_id)
        set_ingestion_task_status(
            parent_task_id,
            brain_id,
            status,
            stage=status,
            error=error,
            errors=errors,
            counts=counts,
            cost=cost,
        )
        return parent_task_id
    except Ignore:
        raise
    except Exception as exc:
        log_task_failure(parent_task_id, "save", exc)
        set_ingestion_task_status(
            parent_task_id,
            brain_id,
            "failed",
            stage="save",
            error=format_task_error(exc),
            counts=counts,
            cost=cost,
        )
        raise


RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS = 180
RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES = 1
EMBEDDING_MAX_WORKERS = 10
_embedding_slots = None
_embedding_slots_lock = threading.Lock()


def _abandoned_embed_count():
    return sum(
        1
        for thread in threading.enumerate()
        if thread.name == "ingest-embed" and thread.is_alive()
    )


def _capacity_exhausted_message(abandoned=None):
    if abandoned is None:
        abandoned = _abandoned_embed_count()
    return (
        f"embedding capacity exhausted ({abandoned} abandoned embeddings still running)"
    )


class _EmbeddingSlotsFull(Exception):
    def __init__(self, abandoned=None):
        self.abandoned = _abandoned_embed_count() if abandoned is None else abandoned
        super().__init__(_capacity_exhausted_message(self.abandoned))


def _embedding_limiter():
    global _embedding_slots
    with _embedding_slots_lock:
        if _embedding_slots is None:
            _embedding_slots = threading.BoundedSemaphore(EMBEDDING_MAX_WORKERS)
        return _embedding_slots


class _EmbeddingSlot:
    def __init__(self):
        self._released = False
        self._lock = threading.Lock()
        self._limiter = _embedding_limiter()
        if not self._limiter.acquire(timeout=RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS):
            raise _EmbeddingSlotsFull()

    def release(self):
        with self._lock:
            if not self._released:
                self._released = True
                self._limiter.release()


def _start_embedding(fn, *args):
    slot = _EmbeddingSlot()
    future = Future()
    ctx = copy_context()

    def run():
        try:
            future.set_result(ctx.run(fn, *args))
        except BaseException as exc:
            try:
                future.set_exception(exc)
            except Exception:
                pass
        finally:
            slot.release()

    thread = threading.Thread(target=run, daemon=True, name="ingest-embed")
    thread.start()
    return thread, future, slot


def _await_started_embedding(
    thread,
    future,
    slot,
    resubmit=None,
    timeout_seconds=None,
    retries=None,
):
    timeout_seconds = (
        RELATIONSHIP_EMBEDDING_TIMEOUT_SECONDS
        if timeout_seconds is None
        else timeout_seconds
    )
    retries = RELATIONSHIP_EMBEDDING_TIMEOUT_RETRIES if retries is None else retries
    attempts = 1 + max(0, int(retries))
    current_thread, current_future, current_slot = thread, future, slot
    last_timeout = None
    for attempt in range(attempts):
        try:
            return current_future.result(timeout=timeout_seconds)
        except FutureTimeoutError as exc:
            last_timeout = exc
            if current_thread is not None and current_thread.is_alive():
                abandoned = _abandoned_embed_count()
                print(
                    f"[!] Embedding timed out; {abandoned} abandoned ingest-embed "
                    f"thread(s) still running"
                )
            if resubmit is None or attempt + 1 >= attempts:
                break
            try:
                current_thread, current_future, current_slot = resubmit()
            except _EmbeddingSlotsFull:
                break
    raise last_timeout


def _vector_lookup_keys(vector_id):
    keys = {str(vector_id)}
    try:
        from src.lib.postgresql.vectors import string_to_int64

        keys.add(str(string_to_int64(str(vector_id))))
    except Exception:
        pass
    try:
        keys.add(str(int(vector_id)))
    except (TypeError, ValueError):
        pass
    return keys


def _vector_already_stored(ids, store, brain_id):
    wanted = [item for item in ids if item is not None]
    if not wanted:
        return set()
    lookup_ids = []
    seen = set()
    for item in wanted:
        for key in _vector_lookup_keys(item):
            if key in seen:
                continue
            seen.add(key)
            try:
                lookup_ids.append(int(key))
            except (TypeError, ValueError):
                lookup_ids.append(key)
    try:
        existing = vector_store_adapter.get_by_ids(
            lookup_ids, store=store, brain_id=brain_id
        ) or []
    except Exception as exc:
        print(
            f"[!] Vector lookup failed for {wanted} in store {store}; "
            f"not tracking for rollback: {exc}"
        )
        return None
    found = set()
    for vector in existing:
        vid = getattr(vector, "id", None)
        if vid is not None:
            found.update(_vector_lookup_keys(vid))
    return found


def _vector_was_preexisting(stable_id, found):
    if not found:
        return False
    return bool(_vector_lookup_keys(stable_id) & found)


def _node_created_this_write(node) -> bool:
    meta = getattr(node, "metadata", None) or {}
    return bool(meta.get("_created_this_write"))


def _entity_as_dict(entity):
    if hasattr(entity, "model_dump"):
        return entity.model_dump(mode="json")
    return dict(entity)


def _unique_ids(values):
    seen = set()
    unique = []
    for value in values:
        if value is None or value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _rollback_persisted_relationships(
    written,
    brain_id,
    rel_vector_ids=None,
    created_node_uuids=None,
    node_vector_ids=None,
):
    from src.core.saving.ingest_write_buffer import writes_are_staged

    if writes_are_staged():
        return
    triples = [
        (
            _entity_as_dict(item["subject"]),
            _entity_as_dict(item["predicate"]),
            _entity_as_dict(item["object"]),
        )
        for item in (written or [])
    ]
    vector_ids = _unique_ids(list(rel_vector_ids or []))
    node_ids = _unique_ids(created_node_uuids or [])
    node_vids = _unique_ids(node_vector_ids or [])
    if triples:
        try:
            graph_adapter.remove_relationships(triples, brain_id=brain_id)
        except Exception as exc:
            print(f"[!] Failed to roll back persisted relationships: {exc}")
    if vector_ids:
        try:
            vector_store_adapter.remove_vectors(
                vector_ids, store="relationships", brain_id=brain_id
            )
        except Exception as exc:
            print(f"[!] Failed to roll back relationship vectors: {exc}")
    removed_node_uuids: set[str] = set()
    if node_ids:
        try:
            remover = getattr(graph_adapter, "remove_orphan_nodes", None)
            if not callable(remover):
                remover = graph_adapter.remove_nodes
            removed = remover(node_ids, brain_id=brain_id) or []
            for node in removed:
                uuid = getattr(node, "uuid", None)
                if uuid:
                    removed_node_uuids.add(uuid)
        except Exception as exc:
            print(f"[!] Failed to roll back newly created nodes: {exc}")
    if node_vids:
        kept = set(node_ids) - removed_node_uuids
        if kept:
            node_vids = [
                vid
                for vid in node_vids
                if not any(vid == f"node:{uuid}" for uuid in kept)
            ]
        try:
            if node_vids:
                vector_store_adapter.remove_vectors(
                    node_vids, store="nodes", brain_id=brain_id
                )
        except Exception as exc:
            print(f"[!] Failed to roll back node vectors: {exc}")


def extract_architect_relationships(
    rows, *, brain_id, parent_task_id, source_chunk_id, source_key, source_timestamp,
    effective_context=None, superseded_chunk_ids=(), session_id=None, cost_ledger=None,
):
    """Produce a JSON-only extraction, without consulting the identity stores.

    Architect UUIDs describe the extraction, not graph membership. Even identical
    surfaces can denote distinct objects; only intern an identical input record.
    Unit-level effective_context holds the original text once, not once per edge.
    """
    from src.core.saving.batch_identity import strong_ids, type_family
    from src.core.saving.batch_resolve_lock import extract_checkpoint
    from src.core.saving.identity import stable_uuid
    from src.core.search.catalog_graph import relationship_embed_text

    relationships = [ArchitectAgentRelationship(**row) for row in rows]
    _normalize_relationship_dates(relationships, reference_time=source_timestamp)
    _prepare_architect_evidence(relationships, source_timestamp, effective_context)
    mentions = {}
    facts = []
    provenance = {
        "source_chunk_id": source_chunk_id, "source_key": source_key,
        "source_timestamp": source_timestamp,
    }
    context = (
        {key: value for key, value in effective_context.items() if key != "text"}
        if effective_context is not None else None
    )

    def mention_id(entity):
        data = entity.model_dump(mode="json")
        key = json.dumps(data, sort_keys=True, separators=(",", ":"))
        if key not in mentions:
            data["source_uuid"] = data.pop("uuid")
            data["surface"] = data.pop("name")
            data["mention_id"] = stable_uuid("mention", parent_task_id, str(len(mentions)))
            data["strong_ids"] = strong_ids(data)
            mention_provenance = dict(provenance)
            mention_provenance["source_chunk_id"] = stamp_ids_or_fallback(
                data.get("properties"), source_chunk_id
            )
            data["properties"] = stamp_provenance(
                data.get("properties"), **mention_provenance
            )
            # Never trust a model-supplied vector pointer.
            data["properties"].pop("v_id", None)
            mentions[key] = data
        return mentions[key]["mention_id"]

    for rel in relationships:
        _stamp_architect_fact(rel, source_chunk_id, source_timestamp, source_key, effective_context)
        data = rel.model_dump(mode="json", exclude={"tail", "tip", "uuid"})
        data["properties"].pop("v_id", None)
        data["properties"].pop("flow_key", None)
        data["source_flow_key"] = data["flow_key"]
        data["flow_key"] = ""
        for side in ("tail", "tip"):
            entity = getattr(rel, side)
            mid = mention_id(entity)
            data[side + "_mention_id"] = mid
            if type_family(entity.type) == "EVENT":
                data["flow_mention_id"] = mid
        facts.append({**data, **provenance, "effective_context": context})

    def fact_text(row):
        return relationship_embed_text(
            row["name"], row.get("description"), row.get("properties")
        )

    texts = list(dict.fromkeys(
        [m["surface"] for m in mentions.values()] + [fact_text(row) for row in facts]
    ))
    vectors = {}
    for start in range(0, len(texts), 64):
        extract_checkpoint()
        checkpoint()
        group = texts[start:start + 64]
        embedded = embeddings_adapter.embed_texts(group)
        if cost_ledger is not None:
            cost_ledger.embed.add_usage(calls=1)
        if len(embedded) != len(group) or any(not v.embeddings for v in embedded):
            raise ValueError("Incomplete batch embeddings; retry this unit")
        for text, vector in zip(group, embedded, strict=True):
            vectors[text] = list(vector.embeddings)
    for mention in mentions.values():
        mention["name_embedding"] = vectors[mention["surface"]]
    for row in facts:
        row["description_embedding"] = vectors[fact_text(row)]
    return {
        "brain_id": brain_id, "parent_task_id": parent_task_id, "session_id": session_id,
        **provenance, "effective_context": effective_context,
        "superseded_chunk_ids": list(superseded_chunk_ids),
        "mentions": list(mentions.values()), "relationships": facts,
    }


def _capture_batch_vectors(brain_id, store, rows):
    """Create just the new vectors. Rollback must never delete a published vector."""
    from src.constants.embeddings import Vector

    if not rows:
        return
    vectors = []
    for model, embedding, metadata in rows:
        if not embedding:
            raise ValueError("Batch persistence requires precomputed embeddings")
        vectors.append(Vector(
            id=("node:" if store == "nodes" else "rel:") + model.uuid,
            embeddings=embedding,
            metadata={
                **metadata, "uuid": model.uuid,
                "ingest_task_ids": model.properties["ingest_task_ids"],
            },
        ))
    ids = vector_store_adapter.add_vectors(vectors, store=store, brain_id=brain_id)
    if len(ids) != len(rows):
        raise RuntimeError("Missing staged vector identifiers")
    for (model, _, _), vector_id in zip(rows, ids, strict=True):
        model.properties["v_id"] = vector_id


def persist_batch_extract(payload, by_mention, nodes):
    """Project one resolved unit through the same interval and graph write helpers.

    Caller owns the brain lease and supplies a canonical map and pre-deduplicated
    facts. Nodes are repeated per unit so skipping an earlier unit is safe.
    """
    from src.core.saving.batch_resolve_lock import identity_checkpoint
    from src.core.saving.identity import merge_source_chunk_ids
    from src.core.saving.ingest_write_buffer import writes_are_staged

    if not writes_are_staged():
        raise RuntimeError("Batch persistence requires capture_writes")
    identity_checkpoint()
    brain_id = payload["brain_id"]
    task_id = payload["parent_task_id"]
    mentions = {m["mention_id"]: m for m in payload["mentions"]}
    labels = {}

    def endpoint(mid):
        uid = by_mention[mid]
        node = nodes[uid]
        m = mentions[mid]
        props = {**(m.get("properties") or {}), **(node.get("properties") or {})}
        props.update({
            key: node[key] for key in ("ckey", "aliases_norm", "aliases", "strong_ids")
            if key in node
        })
        props = stamp_provenance(
            props,
            source_chunk_id=stamp_ids_or_fallback(props, payload["source_chunk_id"]),
            source_timestamp=payload.get("source_timestamp"), source_key=payload.get("source_key"),
            existing_properties=m.get("properties"),
        )
        labels[uid] = labels_for_graph_node(list(node.get("labels") or [node["type"]]))
        return {
            "uuid": uid, "name": node["name"], "type": node["type"],
            "description": node.get("description"), "happened_at": node.get("happened_at"),
            "properties": props, "polarity": m.get("polarity") or "neutral",
        }

    resolved = []
    for row in payload["relationships"]:
        tail = endpoint(row["tail_mention_id"])
        tip = endpoint(row["tip_mention_id"])
        if tail["uuid"] == tip["uuid"]:
            continue
        flow_key = row.get("flow_key") or by_mention.get(row.get("flow_mention_id"), "")
        uid = row.get("uuid") or stable_relationship_id(
            tail["uuid"], row["name"], tip["uuid"], flow_key, row.get("amount"),
        )
        rel = ArchitectAgentRelationship(**{
            **row, "uuid": uid, "flow_key": flow_key, "tail": tail, "tip": tip,
        })
        resolved.append((rel, row))
    if not resolved:
        graph_adapter.rebuild_topic_index(brain_id)
        return
    _stamp_architect_task_ids([rel for rel, _ in resolved], task_id)
    superseded = payload.get("superseded_chunk_ids") or []
    neighbors = graph_adapter.get_neighbors(
        sorted({rel.tail.uuid for rel, _ in resolved}), brain_id=brain_id,
    )
    published = {
        pred.uuid: pred for pairs in (neighbors or {}).values() for pred, _ in pairs
        if pred and pred.uuid and pred.direction == "out"
    }
    endpoints, edges = {}, {}
    for rel, row in resolved:
        supplied_uuid = rel.uuid
        _assign_relationship_interval(
            rel, brain_id=brain_id, neighbors=neighbors, superseded_chunk_ids=superseded,
            canonical_uuid=supplied_uuid,
        )
        # Reopening a closed interval requires a fresh vector, not a reference
        # to a historical vector that a later rollback might remove.
        if rel.uuid != supplied_uuid:
            rel.properties.pop("v_id", None)
            row = {**row, "existing": False}
        if rel.uuid in published:
            old = published[rel.uuid].properties or {}
            rel.properties = stamp_provenance(rel.properties, existing_properties=old)
            if old.get("v_id") is not None:
                rel.properties["v_id"] = old["v_id"]
            row = {**row, "existing": True}
        if rel.uuid in edges:
            prior = edges[rel.uuid][0]
            prior.properties["source_chunk_ids"] = merge_source_chunk_ids(
                prior.properties.get("source_chunk_ids"), rel.properties.get("source_chunk_ids"),
            )
            continue
        for entity in (rel.tail, rel.tip):
            endpoints.setdefault(entity.uuid, entity)
        edges[rel.uuid] = rel, row

    _capture_batch_vectors(brain_id, "nodes", [
        (node, nodes[uid].get("name_embedding"), {"name": node.name, "labels": labels[uid]})
        for uid, node in sorted(endpoints.items())
        if not nodes[uid].get("existing") and node.properties.get("v_id") is None
    ])
    graph_nodes = [
        Node(
            uuid=uid, name=node.name, labels=labels[uid], description=node.description,
            happened_at=node.happened_at, polarity=node.polarity,
            properties={k: v for k, v in node.properties.items() if v is not None},
        )
        for uid, node in sorted(endpoints.items())
    ]
    identity_checkpoint()
    if len(add_graph_nodes(graph_adapter, graph_nodes, brain_id)) != len(graph_nodes):
        raise ValueError("Incomplete canonical endpoint set")
    _capture_batch_vectors(brain_id, "relationships", [
        (rel, row["description_embedding"], {
            "node_ids": [rel.tail.uuid, rel.tip.uuid], "predicate": rel.name,
            **({"amount": rel.amount} if rel.amount is not None else {}),
        })
        for rel, row in edges.values()
        if not row.get("existing") and rel.properties.get("v_id") is None
    ])
    for rel, _ in edges.values():
        rel.tail, rel.tip = endpoints[rel.tail.uuid], endpoints[rel.tip.uuid]
        _persist_architect_edge(rel, brain_id, rel.properties.get("v_id"), labels=labels)
        _invalidate_superseded_relationships(
            rel, brain_id=brain_id, superseded_chunk_ids=superseded, neighbors=neighbors,
        )
    touched = sorted(uid for uid, node in endpoints.items() if not _is_event_entity(node))
    if touched:
        graph_adapter.refresh_hub_bridges_for_entities(touched, brain_id=brain_id)
    else:
        graph_adapter.rebuild_hub_bridge_index(brain_id)
    graph_adapter.rebuild_topic_index(brain_id)
    identity_checkpoint()


def _stamp_architect_task_ids(relationships, status_task_id):
    from src.core.saving.ingest_effects import stamp_task_ids

    for relationship in relationships:
        relationship.properties = {
            **(relationship.properties or {}),
            "ingest_task_ids": stamp_task_ids(
                (relationship.properties or {}).get("ingest_task_ids"),
                status_task_id,
            ),
        }
        for entity in (relationship.tail, relationship.tip):
            entity.properties = {
                **(entity.properties or {}),
                "ingest_task_ids": stamp_task_ids(
                    (entity.properties or {}).get("ingest_task_ids"),
                    status_task_id,
                ),
            }


def _persist_architect_edge(relationship, brain_id, v_rel_id, *, labels=None):
    """Common graph projection for inline and batch-resolved facts."""
    def endpoint(entity):
        return Node(
            uuid=entity.uuid,
            labels=labels[entity.uuid] if labels else [entity.type],
            name=entity.name,
            polarity=entity.polarity or "neutral",
            **({"happened_at": entity.happened_at} if entity.happened_at else {}),
            properties={**(entity.properties or {})},
        )

    subject_node = endpoint(relationship.tail)
    predicate = Predicate(
        uuid=relationship.uuid,
        flow_key=relationship.flow_key,
        name=relationship.name,
        description=relationship.description or "",
        properties={
            **{
                k: v
                for k, v in (relationship.properties or {}).items()
                if v is not None
            },
            **(
                {"v_id": v_rel_id}
                if v_rel_id is not None
                else {}
            ),
            **(
                {"amount": relationship.amount}
                if getattr(relationship, "amount", None) is not None
                else {}
            ),
        },
        last_updated=datetime.datetime.now(),
        amount=relationship.amount,
    )
    object_node = endpoint(relationship.tip)
    graph_adapter.add_relationship(
        subject_node,
        predicate,
        object_node,
        brain_id=brain_id,
    )
    return subject_node, predicate, object_node


@ingestion_app.task(bind=True)
@guard_worker(lambda args: args.get("brain_id", "default"))
@tracked_worker(lambda args: args.get("brain_id", "default"))
def process_architect_relationships(self, args: dict):
    """
    Process a batch of architect relationships and ingest corresponding nodes, vectors, and graph edges.

    Parameters:
        args (dict): Task payload containing:
            - "relationships" (List[dict]): List of relationship payloads convertible to ArchitectAgentRelationship.
            - "brain_id" (str, optional): Target brain identifier; defaults to "default".

    Description:
        For each relationship in `args["relationships"]`, the task generates embeddings for the relationship (and for any missing subject/object nodes), creates or updates graph nodes, and adds the relationship edge to the knowledge graph. Progress and final status are stored in the task cache under the current task id. Individual relationship or node failures (including timeouts) are skipped so remaining items continue processing.

    Returns:
        str: The Celery task id for the ingestion run.

    Raises:
        Exception: Any unhandled exception is recorded to the task cache with status "failed" and then re-raised.
    """

    print(
        "[DEBUG (process_architect_relationships)]: Processing ",
        len(args.get("relationships", [])),
        " architect relationships",
    )

    relationships_data: List[dict] = args.get("relationships", [])
    brain_id: str = args.get("brain_id", "default")
    session_id: Optional[str] = args.get("session_id")
    parent_task_id: Optional[str] = args.get("parent_task_id")
    status_task_id = parent_task_id or self.request.id

    try:
        set_ingestion_task_status(
            status_task_id,
            brain_id,
            "persisting",
            stage="persisting",
            counts={"relationships": len(relationships_data)},
        )

        ingestion_manager = IngestionManager(
            embeddings_adapter, vector_store_adapter, graph_adapter
        )

        relationships = [
            ArchitectAgentRelationship(**rel_data) for rel_data in relationships_data
        ]
        from src.core.saving.effective_dates import enabled as effective_dates_enabled

        effective_context = args.get("effective_context") if effective_dates_enabled() else None
        reference_time = effective_context["source_timestamp"] if effective_context is not None else None
        source_chunk_id = None
        source_key = None
        for rel in relationships:
            props = rel.properties or {}
            if effective_context is None and not reference_time:
                reference_time = props.get("source_timestamp") or props.get("valid_at")
            if not source_chunk_id:
                ids = props.get("source_chunk_ids") or []
                if ids:
                    source_chunk_id = ids[-1]
                elif props.get("source_chunk_id"):
                    source_chunk_id = props.get("source_chunk_id")
            if not source_key:
                source_key = props.get("source_key")
        _normalize_relationship_dates(relationships, reference_time=reference_time)
        _resolve_relationship_entities(
            relationships,
            brain_id,
            source_chunk_id=source_chunk_id,
            source_timestamp=reference_time,
            source_key=source_key,
            **({"effective_context": effective_context} if effective_context is not None else {}),
        )
        _stamp_architect_task_ids(relationships, status_task_id)

        item_errors: List[dict] = []
        written: List[dict] = []
        rel_vector_ids: List = []
        created_node_uuids: List = []
        node_vector_ids: List = []
        queued_rels = deque()
        for relationship in relationships:
            if not isinstance(relationship, ArchitectAgentRelationship):
                print(
                    f"[!] Skipping invalid relationship type: {type(relationship)}"
                )
                item_errors.append(
                    {
                        "relationship": str(type(relationship)),
                        "message": "invalid relationship type",
                    }
                )
                continue
            if relationship.tail.uuid == relationship.tip.uuid:
                print(
                    f"[!] Skipping self-relationship {relationship.name} on {relationship.tail.name}"
                )
                continue
            queued_rels.append(relationship)

        in_flight = deque()

        def _fill_rel_jobs():
            while queued_rels and len(in_flight) < EMBEDDING_MAX_WORKERS:
                rel = queued_rels[0]
                try:
                    thread, future, slot = _start_embedding(
                        ingestion_manager.embed_rel_vector,
                        rel,
                    )
                except _EmbeddingSlotsFull as exc:
                    print(f"[!] {exc}")
                    break
                queued_rels.popleft()
                in_flight.append((thread, future, slot, rel))

        _fill_rel_jobs()
        from src.core.saving.source_revision_lock import (
            SourceRevisionLockError,
            source_revision_checkpoint,
        )

        while in_flight:
            source_revision_checkpoint()
            thread, future, slot, relationship = in_flight.popleft()
            print(f"> Processing relationship {relationship.name}")
            try:
                vector = _await_started_embedding(
                    thread,
                    future,
                    slot,
                    resubmit=lambda rel=relationship: _start_embedding(
                        ingestion_manager.embed_rel_vector,
                        rel,
                    ),
                )
                v_rel_id = None
                newly_written_rel = False
                if vector is not None:
                    stable_id = getattr(vector, "id", None) or f"rel:{relationship.uuid}"
                    preexisting = _vector_already_stored(
                        [stable_id], "relationships", brain_id
                    )
                    v_rel_id = ingestion_manager.persist_vector(
                        vector, "relationships", brain_id, owner=relationship
                    )
                    if preexisting is not None and not _vector_was_preexisting(
                        stable_id, preexisting
                    ):
                        newly_written_rel = True
                        rel_vector_ids.append(v_rel_id)
                elif (relationship.properties or {}).get("v_id") is not None:
                    v_rel_id = relationship.properties["v_id"]

                subject_exists = graph_adapter.check_node_existence(
                    uuid=relationship.tail.uuid,
                    name=relationship.tail.name,
                    labels=[relationship.tail.type],
                    brain_id=brain_id,
                )
                object_exists = graph_adapter.check_node_existence(
                    uuid=relationship.tip.uuid,
                    name=relationship.tip.name,
                    labels=[relationship.tip.type],
                    brain_id=brain_id,
                )
                similar_v_rels = []
                if v_rel_id is not None:
                    rel_vectors = vector_store_adapter.get_by_ids(
                        [v_rel_id],
                        store="relationships",
                        brain_id=brain_id,
                    )
                    if rel_vectors and getattr(rel_vectors[0], "embeddings", None):
                        similar_v_rels = vector_store_adapter.search_vectors(
                            rel_vectors[0].embeddings,
                            brain_id=brain_id,
                            store="relationships",
                            k=10,
                        )
                nearest_existing = nearest_existing_vector(
                    similar_v_rels, v_rel_id
                )
                if should_dedup_relationship(nearest_existing):
                    similar_rel = graph_adapter.get_triples_by_uuid(
                        [nearest_existing.metadata.get("uuid")],
                        brain_id=brain_id,
                    )
                    if similar_rel:
                        similar_tail, similar_pred, similar_tip = similar_rel[0]
                        from src.core.saving.numeric_literals import amounts_differ

                        if amounts_differ(
                            getattr(similar_pred, "amount", None),
                            getattr(relationship, "amount", None),
                        ):
                            similar_rel = None
                        elif (
                            (
                                _is_same_graph_node(similar_tail, relationship.tail)
                                and _is_same_graph_node(similar_tip, relationship.tip)
                            ) or (
                                _is_same_graph_node(similar_tail, relationship.tip)
                                and _is_same_graph_node(similar_tip, relationship.tail)
                            )
                        ) and _credit_repeated_fact(similar_pred, relationship, brain_id):
                            if newly_written_rel:
                                vector_store_adapter.remove_vectors(
                                    [v_rel_id],
                                    store="relationships",
                                    brain_id=brain_id,
                                )
                                if v_rel_id in rel_vector_ids:
                                    rel_vector_ids.remove(v_rel_id)
                            continue

                nodes_to_embed = []
                print(f"> Subject exists: {subject_exists}")
                print(f"> Object exists: {object_exists}")
                if not subject_exists:
                    nodes_to_embed.append(relationship.tail)
                if not object_exists:
                    nodes_to_embed.append(relationship.tip)

                graph_nodes = []

                for node_data in nodes_to_embed:
                    print(f"> Processing node {node_data.name}")
                    try:
                        node_thread, node_future, node_slot = _start_embedding(
                            ingestion_manager.embed_node_vector,
                            node_data,
                        )
                        node_vector = _await_started_embedding(
                            node_thread,
                            node_future,
                            node_slot,
                            resubmit=lambda node=node_data: _start_embedding(
                                ingestion_manager.embed_node_vector,
                                node,
                            ),
                        )
                        if node_vector is not None:
                            node_stable_id = (
                                getattr(node_vector, "id", None)
                                or f"node:{node_data.uuid}"
                            )
                            node_preexisting = _vector_already_stored(
                                [node_stable_id], "nodes", brain_id
                            )
                            node_vid = ingestion_manager.persist_vector(
                                node_vector, "nodes", brain_id, owner=node_data
                            )
                            if node_preexisting is not None and not _vector_was_preexisting(
                                node_stable_id, node_preexisting
                            ):
                                node_vector_ids.append(node_vid)
                        props = {
                            k: v
                            for k, v in (node_data.properties or {}).items()
                            if v is not None
                        }
                        labels = [node_data.type]
                        extra = props.get("catalog_labels") or []
                        if isinstance(extra, str):
                            extra = [extra]
                        for item in extra:
                            label = str(item).strip()
                            if label and label not in labels:
                                labels.append(label)
                        graph_nodes.append(
                            Node(
                                uuid=node_data.uuid,
                                labels=labels,
                                name=node_data.name,
                                description=node_data.description,
                                properties=props,
                                polarity=(
                                    node_data.polarity
                                    if node_data.polarity
                                    else "neutral"
                                ),
                            )
                        )
                    except SourceRevisionLockError:
                        raise
                    except _EmbeddingSlotsFull as exc:
                        print(
                            f"[!] Node embedding skipped for {node_data.name}: {exc}"
                        )
                        continue
                    except FutureTimeoutError:
                        print(
                            f"[!] Node embedding future timed out for {node_data.name}, skipping"
                        )
                        continue
                    except Exception as e:
                        print(
                            f"[!] Node embedding future failed for {node_data.name}: {e}"
                        )
                        continue

                source_revision_checkpoint()
                added = add_graph_nodes(graph_adapter, graph_nodes, brain_id)
                print(f"> Added {len(added or [])} nodes")
                for node in added or []:
                    if getattr(node, "uuid", None) and _node_created_this_write(node):
                        created_node_uuids.append(node.uuid)
                node_errors, ledger, write_edge = graph_ingest_account(
                    relationship,
                    requested_new_nodes=graph_nodes,
                    added_nodes=added if isinstance(added, list) else [],
                    subject_exists=subject_exists,
                    object_exists=object_exists,
                )
                item_errors.extend(node_errors)
                if write_edge:
                    neighbors = _relationship_neighbor_map(
                        relationship, brain_id=brain_id
                    )
                    _assign_relationship_interval(
                        relationship,
                        brain_id=brain_id,
                        neighbors=neighbors,
                        superseded_chunk_ids=args.get("superseded_chunk_ids")
                        or [],
                    )
                    try:
                        edge_created = not graph_adapter.get_triples_by_uuid(
                            [relationship.uuid], brain_id=brain_id
                        )
                    except Exception:
                        edge_created = (not subject_exists) and (not object_exists)
                    source_revision_checkpoint()
                    subject_node, predicate, object_node = _persist_architect_edge(
                        relationship, brain_id, v_rel_id
                    )
                    written.append(
                        {
                            "subject": subject_node,
                            "predicate": predicate,
                            "object": object_node,
                            "v_id": v_rel_id,
                        }
                    )
                    if ledger is not None:
                        ledger["edges"] = [
                            {
                                "uuid": relationship.uuid,
                                "created": edge_created,
                                "v_id": (relationship.properties or {}).get("v_id"),
                                "name": relationship.name,
                            }
                        ]
                    _invalidate_superseded_relationships(
                        relationship,
                        brain_id=brain_id,
                        superseded_chunk_ids=args.get("superseded_chunk_ids") or [],
                        neighbors=neighbors,
                    )
                from src.core.saving.ingest_effects import remember

                if ledger:
                    remember(
                        brain_id,
                        status_task_id,
                        ledger,
                    )
            except SourceRevisionLockError:
                raise
            except FutureTimeoutError:
                rel_name = getattr(relationship, "name", "unknown")
                item_errors.append(
                    {
                        "relationship": rel_name,
                        "message": "relationship embedding timed out",
                    }
                )
            except Exception as e:
                rel_name = getattr(relationship, "name", "unknown")
                item_errors.append(
                    {"relationship": rel_name, "message": str(e)}
                )
            _fill_rel_jobs()

        leftover_message = _capacity_exhausted_message()
        while queued_rels:
            rel = queued_rels.popleft()
            item_errors.append(
                {
                    "relationship": getattr(rel, "name", "unknown"),
                    "message": leftover_message,
                }
            )

        if item_errors:
            status = (
                "partial_failed"
                if len(item_errors) < len(relationships_data)
                else "failed"
            )
            print(
                f"[!] Relationship persistence failures ({len(item_errors)}): "
                f"{item_errors}"
            )
            first_error = item_errors[0].get("message") if item_errors else None
            set_ingestion_task_status(
                status_task_id,
                brain_id,
                status,
                stage="persisting",
                error=first_error or "Relationship persistence failed",
                errors=item_errors,
                counts={
                    "relationships": len(relationships_data),
                    "failed": len(item_errors),
                },
            )
            _rollback_persisted_relationships(
                written,
                brain_id,
                rel_vector_ids=rel_vector_ids,
                created_node_uuids=created_node_uuids,
                node_vector_ids=node_vector_ids,
            )
            raise RuntimeError(
                f"{len(item_errors)} relationship persistence failures"
            )

        try:
            import time as _time

            touched_entities: set[str] = set()
            for relationship in relationships:
                for endpoint in (relationship.tail, relationship.tip):
                    typ = (getattr(endpoint, "type", None) or "").strip().upper()
                    if typ and typ != "EVENT" and getattr(endpoint, "uuid", None):
                        touched_entities.add(str(endpoint.uuid))
            started = _time.perf_counter()
            if touched_entities:
                graph_adapter.refresh_hub_bridges_for_entities(
                    list(touched_entities), brain_id=brain_id
                )
            else:
                graph_adapter.rebuild_hub_bridge_index(brain_id)
            index_ms = (_time.perf_counter() - started) * 1000.0
            if parent_task_id:
                from src.core.saving.ingest_cost import IngestCostLedger

                ledger = IngestCostLedger()
                ledger.index_rebuild.add_usage(latency_ms=index_ms, calls=1)
                set_ingestion_task_status(
                    parent_task_id,
                    brain_id,
                    "persisting",
                    stage="indexing",
                    cost=ledger.to_dict(),
                )
        except Exception as e:
            print(f"[!] Hub bridge index rebuild failed: {e}")

        if session_id:
            from src.lib.redis.client import _redis_client

            remaining = _redis_client.client.decr(
                f"{brain_id}:session:{session_id}:pending_tasks"
            )
            print(
                f"[DEBUG (process_architect_relationships)]: Session {session_id} has {remaining} remaining tasks"
            )

        try:
            from src.core.saving.conflicts import maybe_detect_after_ingest

            maybe_detect_after_ingest(
                brain_id,
                [
                    str(getattr(rel, "uuid", "") or "")
                    for rel in relationships
                    if getattr(rel, "uuid", None)
                ],
                subject_uuids=[
                    str(getattr(getattr(rel, "tail", None), "uuid", "") or "")
                    for rel in relationships
                    if getattr(getattr(rel, "tail", None), "uuid", None)
                ],
            )
        except Exception as exc:
            print(f"[!] Incremental conflict detection skipped: {exc}")

        return self.request.id

    except Ignore:
        raise
    except Exception as e:
        current = cache_adapter.get(f"task:{status_task_id}", brain_id=brain_id)
        current_status = None
        if current:
            try:
                parsed = json.loads(
                    current.decode("utf-8") if isinstance(current, bytes) else current
                )
                current_status = parsed.get("status")
            except Exception:
                current_status = None
        if current_status not in TERMINAL_TASK_STATUSES:
            log_task_failure(status_task_id, "persisting", e)
            set_ingestion_task_status(
                status_task_id,
                brain_id,
                "failed",
                stage="persisting",
                error=format_task_error(e),
            )
        if session_id:
            from src.lib.redis.client import _redis_client

            _redis_client.client.decr(f"{brain_id}:session:{session_id}:pending_tasks")
        raise


@ingestion_app.task(bind=True)
@guard_worker(lambda args: args.get("brain_id", "default"))
@tracked_worker(lambda args: args.get("brain_id", "default"))
def ingest_structured_data(self, args: dict):
    """
    Ingest event-centric information triples into the knowledge graph enriching subgraphs and registering the information in the memory.

    Parses `args` into an IngestionStructuredRequestBody and for each element:
    -

    Parameters:
        args (dict): The raw task payload parsed into IngestionStructuredRequestBody.

    Returns:
        str: The task id for this ingestion (self.request.id).

    Exceptions:
        On exception, stores a "failed" task status with error details in the cache and re-raises the exception.
    """
    staged_root = (getattr(self.request, "headers", None) or {}).get("staged_ingestion_root")
    if isinstance(staged_root, str) and staged_root:
        from src.core.saving.ingest_worker import execute_staged_unit

        execute_staged_unit(
            args.get("brain_id", "default"), staged_root, self.request.id,
            lambda: _ingest_structured_data(self, args, staged=True),
        )
        return self.request.id
    return _ingest_structured_data(self, args)


def _ingest_structured_data(self, args, *, staged=False):
    payload = None
    started_at_ms = now_ms()
    try:
        payload = IngestionStructuredRequestBody(**args)
        mode = payload.resolved_mode()
        source_chars = len(payload.text or "")

        initial_status = set_ingestion_task_status(
            self.request.id,
            payload.brain_id,
            "started",
            stage="source",
            counts={"triples": len(payload.data), "mode": mode},
            extra=telemetry_extra(
                operation=INGEST_STRUCTURED_OPERATION,
                kind="structured",
                pipeline_mode=config.pipeline_mode,
                started_at_ms=started_at_ms,
                size_chars=source_chars,
                unit_count=len(payload.data),
            ),
        )

        if mode == "deterministic" and payload.anchor is not None:
            if not payload.anchor.uuid and not (
                payload.anchor.name and payload.anchor.type
            ):
                error = (
                    "deterministic mode requires anchor.uuid or exact name+type; "
                    "LLM entity verification is not allowed"
                )
                set_ingestion_task_status(
                    self.request.id,
                    payload.brain_id,
                    "failed",
                    stage="anchor",
                    error=error,
                )
                raise ValueError(error)

        anchor = None
        ingestion_manager = IngestionManager(
            embeddings_adapter, vector_store_adapter, graph_adapter
        )

        anchor = None
        anchor_created = False
        if payload.anchor is None:
            pass
        elif payload.anchor.uuid:
            anchor = graph_adapter.get_by_uuid(
                payload.anchor.uuid, brain_id=payload.brain_id
            )
            if not anchor:
                error = f"Anchor node with uuid {payload.anchor.uuid} not found"
                set_ingestion_task_status(
                    self.request.id,
                    payload.brain_id,
                    "failed",
                    stage="anchor",
                    error=error,
                )
                raise ValueError(error)
        else:
            anchor = graph_adapter.get_by_identification_params(
                IdentificationParams(
                    name=payload.anchor.name, entity_types=[payload.anchor.type]
                ),
                brain_id=payload.brain_id,
                entity_types=[payload.anchor.type] if payload.anchor.type else None,
            )
            if not anchor:
                if mode == "deterministic":
                    error = (
                        "deterministic mode: anchor not found by exact name+type; "
                        "provide anchor.uuid or create the node first "
                        "(LLM verify_entity_existence is disabled)"
                    )
                    set_ingestion_task_status(
                        self.request.id,
                        payload.brain_id,
                        "failed",
                        stage="anchor",
                        error=error,
                    )
                    raise ValueError(error)
                txt = (
                    payload.anchor.name + "; " + (payload.anchor.meta_description or "")
                )
                embedded_anchor = embeddings_adapter.embed_text(txt)
                matching_vector_nodes = vector_store_adapter.search_vectors(
                    embedded_anchor.embeddings,
                    store="nodes",
                    brain_id=payload.brain_id,
                    k=10,
                )
                matching_nodes = graph_adapter.get_by_uuids(
                    [v.metadata.get("uuid") for v in matching_vector_nodes],
                    brain_id=payload.brain_id,
                )
                kg_agent = KGAgent(
                    llm_adapter=llm_small_adapter,
                    cache_adapter=cache_adapter,
                    kg=graph_adapter,
                    vector_store=vector_store_adapter,
                    embeddings=embeddings_adapter,
                    database_desc=graph_adapter.graphdb_description,
                )
                kg_agent_anchor_result = kg_agent.verify_entity_existence(
                    entity_name=payload.anchor.name,
                    entity_types=[payload.anchor.type],
                    entity_meta_description=payload.anchor.meta_description,
                    pool_nodes=matching_nodes,
                    brain_id=payload.brain_id,
                )
                if kg_agent_anchor_result.exists:
                    anchor = kg_agent_anchor_result.node
                else:
                    from src.core.saving.ingest_effects import stamp_task_ids

                    anchor_entity = ScoutEntity(
                        name=payload.anchor.name,
                        type=payload.anchor.type,
                        description=payload.anchor.meta_description,
                        properties={"ingest_task_ids": stamp_task_ids(None, self.request.id)},
                    )
                    ingestion_manager.process_node_vectors(
                        anchor_entity, payload.brain_id
                    )
                    added_nodes = add_graph_nodes(
                        graph_adapter,
                        [
                            Node(
                                uuid=anchor_entity.uuid,
                                labels=[payload.anchor.type],
                                name=anchor_entity.name,
                                description=anchor_entity.description,
                                properties=anchor_entity.properties,
                            )
                        ],
                        payload.brain_id,
                    )
                    if not added_nodes:
                        from src.lib.cypher_safety import InvalidCypherIdentifier

                        raise InvalidCypherIdentifier(
                            "Anchor entity type is not a valid graph label",
                            kind="label",
                            value=payload.anchor.type,
                        )
                    anchor = added_nodes[0]
                    anchor_created = True

        if anchor is not None and getattr(anchor, "uuid", None):
            from src.core.saving.ingest_effects import remember

            properties = getattr(anchor, "properties", None) or {}
            remember(
                payload.brain_id,
                self.request.id,
                {
                    "nodes": [
                        {
                            "uuid": anchor.uuid,
                            "created": anchor_created,
                            "name": getattr(anchor, "name", "") or "",
                            "v_id": properties.get("v_id") if isinstance(properties, dict) else None,
                        }
                    ]
                },
            )

        checkpoint()
        data_adapter.save_structured_data(
            StructuredData(
                id=self.request.id,
                data={
                    "triples": [t.model_dump(mode="json") for t in payload.data],
                    "text": payload.text,
                    "mode": mode,
                    "anchor": (
                        payload.anchor.model_dump(mode="json")
                        if payload.anchor
                        else None
                    ),
                },
                types=["ingestion_structured"],
                metadata={"task_id": self.request.id, "mode": mode},
                brain_version=BRAIN_VERSION,
            ),
            brain_id=payload.brain_id,
        )
        from src.core.saving.ingest_effects import remember

        remember(payload.brain_id, self.request.id, {"structured_data_id": self.request.id})

        current_triples: List[IngestionTripleSet] = []
        partial_triples: List[IngestionTripleSet] = []
        for triple in payload.data:
            if triple.subject and triple.subj_event:
                current_triples.append(triple)
            else:
                partial_triples.append(triple)

        from src.core.agents.architect_agent import ingestion_triples_to_relationships

        required_relationships, _ = ingestion_triples_to_relationships(
            current_triples, partial_triples
        )
        for rel in required_relationships:
            props = dict(rel.properties or {})
            props.setdefault("source", "structured_deterministic")
            rel.properties = props
        persistence_batches = [
            rel.model_dump(mode="json") for rel in required_relationships
        ]
        session_id = None

        run_llm_enrichment = mode in ("hybrid", "enrich") and bool(payload.text)
        if mode == "deterministic":
            run_llm_enrichment = False

        if run_llm_enrichment:
            scout_agent = ScoutAgent(
                llm_adapter=llm_small_adapter,
                cache_adapter=cache_adapter,
                kg=graph_adapter,
                vector_store=vector_store_adapter,
                embeddings=embeddings_adapter,
            )
            architect_agent = ArchitectAgent(
                llm_adapter=llm_small_adapter,
                cache_adapter=cache_adapter,
                kg=graph_adapter,
                vector_store=vector_store_adapter,
                embeddings=embeddings_adapter,
                ingestion_manager=ingestion_manager,
            )
            scout_agent_response = scout_agent.run_structured(
                text=payload.text,
                brain_id=payload.brain_id,
                timeout=180,
                max_retries=3,
                ingestion_session_id=self.request.id,
                partial_triples=partial_triples,
                current_triples=current_triples,
            )
            architect_agent.run_structured(
                text=payload.text,
                entities=scout_agent_response.entities,
                targeting=anchor,
                brain_id=payload.brain_id,
                timeout=180,
                max_retries=3,
                ingestion_session_id=self.request.id,
                partial_triples=partial_triples,
                current_triples=current_triples,
                persist_submitted=False,
            )
            enrichment = architect_agent.take_pending_relationships()
            session_id = architect_agent.session_id
            for rel in enrichment:
                props = dict(rel.properties or {})
                props["source"] = "llm_enrichment"
                rel.properties = props
            persistence_batches.extend(
                rel.model_dump(mode="json") for rel in enrichment
            )

        from src.core.saving.effective_dates import enabled as effective_dates_enabled

        effective_context = (
            {
                "text": payload.text or "",
                "metadata": {},
                "recorded_at": _effective_ingest_started_at(args, initial_status, started_at_ms),
                "source_timestamp": None,
                "document_valid_at": None,
            }
            if effective_dates_enabled() else None
        )
        parent_task_id = self.request.id
        steps = []
        if persistence_batches:
            set_ingestion_task_status(
                parent_task_id,
                payload.brain_id,
                "persisting",
                stage="persisting",
                counts={"relationships": len(persistence_batches)},
            )
            steps.append(
                process_architect_relationships.si(
                    {
                        "relationships": persistence_batches,
                        "brain_id": payload.brain_id,
                        "session_id": session_id,
                        "parent_task_id": parent_task_id,
                        **({"effective_context": effective_context}
                           if effective_context is not None else {}),
                    }
                )
            )
        steps.append(
            finalize_ingestion_task.si(
                parent_task_id,
                payload.brain_id,
                "completed",
            )
        )
        if staged:
            for step in steps:
                checkpoint()
                step.type.run(*step.args, **step.kwargs)
            return parent_task_id

        from celery import chain

        headers = chain_headers()
        if headers:
            for step in steps:
                step.set(headers=headers)
        checkpoint()
        chain(*steps).apply_async(link_error=mark_ingestion_chain_failed.s(parent_task_id, payload.brain_id))
        return parent_task_id

    except Ignore:
        raise
    except Exception as e:
        brain_id = payload.brain_id if payload else args.get("brain_id", "default")
        log_task_failure(self.request.id, "extract", e)
        set_ingestion_task_status(
            self.request.id,
            brain_id,
            "failed",
            stage="extract",
            error=format_task_error(e),
            extra=telemetry_extra(
                operation=INGEST_STRUCTURED_OPERATION,
                kind="structured",
                pipeline_mode=config.pipeline_mode,
                started_at_ms=started_at_ms,
            ),
        )
        raise


@ingestion_app.task(bind=True)
@guard_worker(lambda session_id, brain_id="default", *args, **kwargs: brain_id)
@tracked_worker(lambda session_id, brain_id="default", *args, **kwargs: brain_id)
def consolidate_graph_async(
    self,
    session_id: str,
    brain_id: str = "default",
    ingestion_session_id: str = None,
    relationships: Optional[List[dict]] = None,
):
    """
    Consolidate graph after all processing tasks complete.
    """
    from src.config import config
    from src.core.layers.graph_consolidation.graph_consolidation import (
        consolidate_graph,
    )
    from src.lib.redis.client import _redis_client

    print(
        f"[DEBUG (consolidate_graph_async)]: Starting consolidation for session {session_id}"
    )

    if not config.run_graph_consolidator:
        print(
            "[DEBUG (consolidate_graph_async)]: Graph consolidator is disabled, skipping"
        )
        return

    relationships_data = relationships
    if not relationships_data:
        relationships_data_str = _redis_client.get(
            f"session:{session_id}:relationships", brain_id=brain_id
        )
        if relationships_data_str:
            relationships_data = json.loads(relationships_data_str)
    if not relationships_data:
        print(
            f"[DEBUG (consolidate_graph_async)]: No relationships data found for session {session_id}"
        )
        return

    relationship_models = [
        ArchitectAgentRelationship(**rel_data) for rel_data in relationships_data
    ]

    print(
        f"[DEBUG (consolidate_graph_async)]: Consolidating graph with {len(relationship_models)} relationships"
    )

    try:
        from src.core.saving.pipeline_runtime import _stage
        token = _stage.set("consolidation")
        try:
            consolidate_graph(relationship_models, brain_id=brain_id)
        finally:
            _stage.reset(token)
        print(
            f"[DEBUG (consolidate_graph_async)]: Consolidation completed for session {session_id}"
        )
        _redis_client.delete(f"session:{session_id}:relationships", brain_id=brain_id)
        _redis_client.client.delete(f"{brain_id}:session:{session_id}:pending_tasks")
        return None
    except Exception as e:
        print(
            f"[DEBUG (consolidate_graph_async)]: Consolidation failed for session {session_id}: {e}"
        )
        raise



FILE_INGEST_MAX_RETRIES = 3
FILE_INGEST_RETRY_DELAY = 0.1


def _extract_file_pages(content_b64, filename):
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise RuntimeError(
            "OCR_MODE=docling requires the 'docling-ocr' optional dependency group. "
            "Install it with: `python scripts/install_extras.py docling-ocr` "
            "(or `make install-extras`). "
            "Alternatively set OCR_MODE=docparser in your .env to use the remote OCR pipeline."
        ) from exc

    content = base64.b64decode(content_b64)
    suffix = ""
    if filename:
        for ext in (".pdf", ".docx", ".pptx", ".html", ".htm"):
            if filename.lower().endswith(ext):
                suffix = ext
                break
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    try:
        converter = DocumentConverter()
        result = converter.convert(tmp_path)
        num_pages = len(result.document.pages)
        if num_pages == 0:
            markdown = result.document.export_to_markdown()
            page_markdowns = [markdown] if markdown.strip() else []
        else:
            page_markdowns = [
                result.document.export_to_markdown(page_no=p)
                for p in range(1, num_pages + 1)
            ]
    finally:
        os.unlink(tmp_path)
    return page_markdowns


@ingestion_app.task(bind=True)
@guard_worker(lambda content_b64, filename, brain_id, *args, **kwargs: brain_id)
def ingest_file(
    self,
    content_b64: str,
    filename: str,
    brain_id: str,
    group_tracking: Optional[str] = None,
    content_parts: Optional[int] = None,
    source_id: Optional[str] = None,
):
    """
    Ingest a file via Docling: convert to markdown (per page), enqueue one
    ingest_data task per page.
    """
    from celery.exceptions import OperationalError

    staged_root = (getattr(self.request, "headers", None) or {}).get("staged_ingestion_root")
    if isinstance(staged_root, str) and staged_root:
        from src.core.saving.ingest_worker import execute_staged_unit

        def discover():
            from src.core.saving.ingest_staged_input import load_file

            content = content_b64 if content_parts is None else load_file(
                brain_id, staged_root, content_parts,
            )
            pages = [
                markdown
                for markdown in _extract_file_pages(content, filename)
                if markdown.strip()
            ]
            total = len(pages)
            return [
                {"payload": build_file_page_ingest_payload(
                    brain_id,
                    markdown,
                    group_tracking=group_tracking,
                    source_id=_page_source_id(source_id, index, total),
                    filename=filename,
                )}
                for index, markdown in enumerate(pages, start=1)
            ]

        execute_staged_unit(brain_id, staged_root, self.request.id, discover, discovery=True)
        return self.request.id

    started_at_ms = now_ms()
    try:
        set_ingestion_task_status(
            self.request.id,
            brain_id,
            "started",
            stage="source",
            group_tracking=group_tracking,
            extra=telemetry_extra(
                operation=INGEST_FILE_OPERATION,
                kind="file",
                pipeline_mode=config.pipeline_mode,
                started_at_ms=started_at_ms,
            ),
        )
        page_markdowns = _extract_file_pages(content_b64, filename)
    except Exception as exc:
        log_task_failure(self.request.id, "extract", exc)
        set_ingestion_task_status(
            self.request.id,
            brain_id,
            "failed",
            stage="extract",
            error=format_task_error(exc),
            group_tracking=group_tracking,
            extra=telemetry_extra(
                operation=INGEST_FILE_OPERATION,
                kind="file",
                pipeline_mode=config.pipeline_mode,
                started_at_ms=started_at_ms,
            ),
        )
        raise
    task_ids = [str(uuid4()) for _ in page_markdowns]
    for page_task_id in task_ids:
        set_ingestion_task_status(
            page_task_id,
            brain_id,
            "queued",
            stage="queued",
            group_tracking=group_tracking,
        )
    total_pages = len(page_markdowns)
    for index, (page_task_id, markdown) in enumerate(
        zip(task_ids, page_markdowns), start=1
    ):
        payload = build_file_page_ingest_payload(
            brain_id,
            markdown,
            group_tracking=group_tracking,
            source_id=_page_source_id(source_id, index, total_pages),
            filename=filename,
        )
        for attempt in range(FILE_INGEST_MAX_RETRIES):
            try:
                ingest_data.apply_async(
                    args=[payload],
                    task_id=page_task_id,
                    **child_pipeline_headers(self, page_task_id),
                )
                break
            except OperationalError:
                if attempt == FILE_INGEST_MAX_RETRIES - 1:
                    raise
                time.sleep(FILE_INGEST_RETRY_DELAY * (attempt + 1))
    set_ingestion_task_status(
        self.request.id,
        brain_id,
        "completed",
        counts={"pages": len(task_ids), "task_ids": task_ids},
        group_tracking=group_tracking,
        extra=telemetry_extra(
            operation=INGEST_FILE_OPERATION,
            kind="file",
            pipeline_mode=config.pipeline_mode,
            started_at_ms=started_at_ms,
            size_chars=sum(len(page or "") for page in page_markdowns),
            size_pages=len(task_ids),
            unit_count=len(task_ids),
        ),
    )
    return {"task_id": self.request.id, "task_ids": task_ids}



def build_url_page_ingest_payload(
    brain_id: str,
    page,
    group_tracking: Optional[str] = None,
    skip_enrichment: bool = False,
    crawl_root: Optional[str] = None,
) -> dict:
    from src.core.saving.help_center_crawl import crawl_root_key, page_source_key
    from src.core.saving.ingest_groups import normalize_group_tracking

    meta_keys = {}
    if getattr(page, "url", None):
        meta_keys["source_url"] = page.url
    source_key = page_source_key(page)
    if source_key:
        meta_keys["source_key"] = source_key
    root = crawl_root_key(crawl_root) if crawl_root else None
    if root:
        meta_keys["crawl_root"] = root
    if getattr(page, "title", None):
        meta_keys["source_title"] = page.title
    if getattr(page, "content_hash", None):
        meta_keys["content_hash"] = page.content_hash
    if getattr(page, "page_type", None):
        meta_keys["page_type"] = page.page_type
    payload = {
        "data": IngestionTaskTextArgs(
            data_type="text", text_data=page.text
        ).model_dump(),
        "brain_id": brain_id,
        "skip_enrichment": skip_enrichment,
        "kind": "url",
    }
    if meta_keys:
        payload["meta_keys"] = meta_keys
    key = normalize_group_tracking(group_tracking, strict=False)
    if key:
        payload["group_tracking"] = key
    from src.core.saving.effective_dates import with_ingest_reference

    return with_ingest_reference(payload)



@ingestion_app.task(bind=True, acks_late=True, reject_on_worker_lost=True)
@guard_worker(lambda args: args.get("brain_id", "default"))
def ingest_url(self, args: dict):
    from celery.exceptions import OperationalError

    from src.adapters.interfaces.crawler import CrawlRequest
    from src.core.instances import crawler_adapter
    from src.lib.crawler.errors import (
        CrawlerConfigError,
        CrawlerFailedError,
        CrawlerQuotaError,
        CrawlerTimeoutError,
    )

    brain_id = args.get("brain_id", "default")
    group_tracking = args.get("group_tracking")
    skip_enrichment = bool(args.get("skip_enrichment", False))
    staged_root = (getattr(self.request, "headers", None) or {}).get("staged_ingestion_root")
    if isinstance(staged_root, str) and staged_root:
        from src.core.saving.ingest_worker import execute_staged_unit

        def discover():
            if args.get("sync"):
                from src.core.saving.url_sync import plan_sync

                plan_sync(
                    brain_id, staged_root, {
                        **args,
                        "group_tracking": group_tracking,
                        "crawl_idempotency_key": crawl_attempt_idempotency_key(
                            staged_root, brain_id, staged_root, self.request.id,
                        ),
                    },
                    crawler_adapter, staged=True,
                )
                return []
            pages = crawler_adapter.crawl_pages(CrawlRequest(
                url=args["url"],
                max_pages=int(args.get("max_pages") or 10),
                allowed_domains=args.get("allowed_domains") or [],
                allowed_path_prefixes=args.get("allowed_path_prefixes") or [],
                idempotency_key=crawl_attempt_idempotency_key(
                    self.request.id, brain_id, staged_root, self.request.id,
                ),
            ))
            if args.get("progressive"):
                from src.core.saving.ingest_manifest import create_manifest

                create_manifest(brain_id, staged_root, pages, {**args, "staged": True})
                return []
            return [
                {"payload": build_url_page_ingest_payload(
                    brain_id,
                    page,
                    group_tracking=group_tracking,
                    skip_enrichment=skip_enrichment,
                    crawl_root=args.get("url"),
                )}
                for page in pages if (page.text or "").strip()
            ]

        execute_staged_unit(
            brain_id, staged_root, self.request.id, discover,
            discovery=True, wait_for_sections=bool(args.get("progressive")),
        )
        if args.get("sync"):
            _seal_empty_sync(brain_id, staged_root)
        return self.request.id

    started_at_ms = now_ms()
    try:
        set_ingestion_task_status(
            self.request.id,
            brain_id,
            "started",
            stage="crawling",
            group_tracking=group_tracking,
            extra=telemetry_extra(
                operation=INGEST_URL_OPERATION,
                kind="url",
                pipeline_mode=config.pipeline_mode,
                started_at_ms=started_at_ms,
            ),
        )
        if args.get("sync"):
            from src.core.saving.url_sync import plan_sync, request_finalize

            plan_sync(
                brain_id, self.request.id, args, crawler_adapter,
                on_progress=lambda event: set_ingestion_task_status(
                    self.request.id, brain_id, "started", stage=event["stage"],
                ),
            )
            set_ingestion_task_status(
                self.request.id, brain_id, "started", stage="ingesting",
                counts={"manifest_version": "sections-v1"}, group_tracking=group_tracking,
            )
            request_finalize(brain_id, self.request.id)
            return {"task_id": self.request.id, "manifest_version": "sections-v1"}
        pages = crawler_adapter.crawl_pages(
            CrawlRequest(
                url=args["url"],
                max_pages=int(args.get("max_pages") or 10),
                allowed_domains=args.get("allowed_domains") or [],
                allowed_path_prefixes=args.get("allowed_path_prefixes") or [],
                idempotency_key=self.request.id,
                on_progress=(lambda event: set_ingestion_task_status(self.request.id, brain_id, "started", stage=event["stage"])) if args.get("progressive") else None,
            )
        )
        if args.get("progressive"):
            from src.core.saving.ingest_manifest import create_manifest
            create_manifest(brain_id, self.request.id, pages, args)
            set_ingestion_task_status(self.request.id, brain_id, "started", stage="ingesting", counts={"manifest_version":"sections-v1"}, group_tracking=group_tracking)
            return {"task_id": self.request.id, "manifest_version": "sections-v1"}
        ingestible = [page for page in pages if (page.text or "").strip()]
        task_ids = [str(uuid4()) for _ in ingestible]
        for page_task_id in task_ids:
            set_ingestion_task_status(
                page_task_id,
                brain_id,
                "queued",
                stage="queued",
                group_tracking=group_tracking,
            )
        for page_task_id, page in zip(task_ids, ingestible):
            payload = build_url_page_ingest_payload(
                brain_id,
                page,
                group_tracking=group_tracking,
                skip_enrichment=skip_enrichment,
                crawl_root=args.get("url"),
            )
            for attempt in range(FILE_INGEST_MAX_RETRIES):
                try:
                    ingest_data.apply_async(
                        args=[payload],
                        task_id=page_task_id,
                        **child_pipeline_headers(self, page_task_id),
                    )
                    break
                except OperationalError:
                    if attempt == FILE_INGEST_MAX_RETRIES - 1:
                        raise
                    time.sleep(FILE_INGEST_RETRY_DELAY * (attempt + 1))
        set_ingestion_task_status(
            self.request.id,
            brain_id,
            "completed",
            counts={"pages": len(task_ids), "task_ids": task_ids},
            group_tracking=group_tracking,
            extra=telemetry_extra(
                operation=INGEST_URL_OPERATION,
                kind="url",
                pipeline_mode=config.pipeline_mode,
                started_at_ms=started_at_ms,
                size_chars=sum(len(page.text or "") for page in ingestible),
                size_pages=len(task_ids),
                unit_count=len(task_ids),
            ),
        )
        return {"task_id": self.request.id, "task_ids": task_ids}
    except (
        CrawlerConfigError,
        CrawlerQuotaError,
        CrawlerFailedError,
        CrawlerTimeoutError,
    ) as exc:
        log_task_failure(self.request.id, "extract", exc)
        set_ingestion_task_status(
            self.request.id,
            brain_id,
            "failed",
            stage="extract",
            error=format_task_error(exc),
            group_tracking=group_tracking,
            extra=telemetry_extra(
                operation=INGEST_URL_OPERATION,
                kind="url",
                pipeline_mode=config.pipeline_mode,
                started_at_ms=started_at_ms,
            ),
        )
        raise
    except Exception as exc:
        log_task_failure(self.request.id, "extract", exc)
        set_ingestion_task_status(
            self.request.id,
            brain_id,
            "failed",
            stage="extract",
            error=format_task_error(exc),
            group_tracking=group_tracking,
            extra=telemetry_extra(
                operation=INGEST_URL_OPERATION,
                kind="url",
                pipeline_mode=config.pipeline_mode,
                started_at_ms=started_at_ms,
            ),
        )
        raise



def _seal_empty_sync(brain_id, root_id):
    from src.core.saving import ingest_staging
    from src.core.saving.ingest_manifest import collection, sections_collection

    manifest = collection(brain_id).find_one({"_id": root_id})
    if manifest and not sections_collection(brain_id).count_documents({"import_id": root_id}):
        ingest_staging.seal_units(brain_id, root_id)


@ingestion_app.task(bind=True, acks_late=True, reject_on_worker_lost=True, max_retries=4)
@guard_worker(lambda args: args.get("brain_id", "default"))
def finalize_url_sync(self, args: dict):
    from src.core.saving.url_sync import finalize_sync

    try:
        return finalize_sync(args["brain_id"], args["import_id"])
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30 * (2 ** self.request.retries))


@ingestion_app.task(bind=True, acks_late=True, reject_on_worker_lost=True, max_retries=4)
@guard_worker(lambda args: args.get("brain_id", "default"))
def undo_url_sync(self, args: dict):
    from src.core.saving.sync_undo import undo_sync

    try:
        return undo_sync(args["brain_id"], args["import_id"])
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30 * (2 ** self.request.retries))


def _page_source_id(source_id: Optional[str], index: int, total: int) -> Optional[str]:
    supplied = str(source_id or "").strip() or None
    if not supplied:
        return None
    if total <= 1:
        return supplied
    return f"{supplied}:p{index}"


def build_file_page_ingest_payload(
    brain_id: str,
    markdown: str,
    group_tracking: Optional[str] = None,
    source_id: Optional[str] = None,
    filename: Optional[str] = None,
) -> dict:
    from src.core.saving.ingest_groups import normalize_group_tracking
    from src.core.saving.source_passages import assign_revision_source_key

    payload = {
        "data": IngestionTaskTextArgs(
            data_type="text", text_data=markdown
        ).model_dump(),
        "brain_id": brain_id,
        "kind": "file",
    }
    key = normalize_group_tracking(group_tracking, strict=False)
    if key:
        payload["group_tracking"] = key
    supplied = str(source_id or "").strip() or None
    if supplied:
        meta_keys: dict = {"source_id": supplied}
        if filename:
            meta_keys["filename"] = filename
        assign_revision_source_key(
            meta_keys,
            markdown,
            brain_id=brain_id,
            filename=filename,
            source_id=supplied,
        )
        payload["meta_keys"] = meta_keys
    from src.core.saving.effective_dates import with_ingest_reference

    return with_ingest_reference(payload)



from src.core.saving.pipeline_runtime import child_pipeline_headers
from src.core.saving.ingest_manifest import install_task_context
install_task_context()

@ingestion_app.task
def mark_ingestion_chain_failed(
    request, exc, traceback, parent_task_id, brain_id, new_chunk_id=None
):
    with write_access(brain_id, wait_seconds=3600):
        _unpublish_failed_revision(brain_id, new_chunk_id)
    if isinstance(exc, BaseException):
        log_task_failure(parent_task_id, "save", exc)
        error = format_task_error(exc)
    else:
        error = format_task_error(exc) if exc else "Ingestion failed"
        if traceback:
            ingest_error_log.error(
                "Ingestion task %s failed at stage save\n%s",
                parent_task_id,
                traceback,
            )
    set_ingestion_task_status(
        parent_task_id, brain_id, "failed", stage="save", error=error,
    )
