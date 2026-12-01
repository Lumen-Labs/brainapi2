"""One-time, resumable name_key / pred_key backfill per brain.

Fills missing Neo4j keys in batches until none remain. Completion is stored
on the brain registry document so it survives process restarts. Graphs that
do not persist those keys (NetworkX) mark done immediately. See
``docs/self-host.md``.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from src.constants.conflicts import (
    normalize_conflict_detect_mode,
    normalize_conflict_keys_backfill,
    parse_conflict_keys_backfill,
)

logger = logging.getLogger(__name__)

DEFAULT_BACKFILL_BATCH = 500

_ENABLED_DETECT_MODES = frozenset({"scan", "scan_llm"})


def backfill_status_for(brain: Any | None) -> str:
    if brain is None:
        return "pending"
    return normalize_conflict_keys_backfill(
        getattr(brain, "conflict_keys_backfill", None)
    )


def set_conflict_keys_backfill(adapter: Any, brain_id: str, status: str) -> Any:
    parsed = parse_conflict_keys_backfill(status)
    setter = getattr(adapter, "set_conflict_keys_backfill", None)
    if not callable(setter):
        data = getattr(adapter, "data", None)
        setter = getattr(data, "set_conflict_keys_backfill", None)
    if not callable(setter):
        raise NotImplementedError("set_conflict_keys_backfill method not implemented")
    return setter(str(brain_id).strip(), status=parsed)


def _graph_client(graph: Any) -> Any:
    inner = getattr(graph, "graph", None)
    return inner if inner is not None else graph


def run_conflict_key_backfill(
    graph: Any,
    adapter: Any,
    brain_id: str,
    *,
    batch_size: int = DEFAULT_BACKFILL_BATCH,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Fill missing keys until done or ``max_batches`` is reached.

    Idempotent: already-keyed rows are never overwritten. Interrupted runs
    leave the marker ``running``; the next call continues from remaining
    ``IS NULL`` rows. When a batch writes nothing, the marker is ``done``.
    """
    brain_id = str(brain_id or "").strip() or "default"
    method = getattr(_graph_client(graph), "backfill_conflict_keys", None)
    if not callable(method):
        try:
            set_conflict_keys_backfill(adapter, brain_id, "done")
        except (NotImplementedError, KeyError):
            pass
        logger.info(
            "conflict-key backfill skipped brain=%s (graph has no stored keys)",
            brain_id,
        )
        return {
            "brain_id": brain_id,
            "nodes": 0,
            "relationships": 0,
            "batches": 0,
            "status": "done",
        }

    try:
        set_conflict_keys_backfill(adapter, brain_id, "running")
    except KeyError:
        logger.warning(
            "conflict-key backfill brain=%s has no registry row; continuing",
            brain_id,
        )

    nodes_updated = 0
    rels_updated = 0
    batches = 0
    status = "running"
    while max_batches is None or batches < max_batches:
        summary = method(
            brain_id, batch_size=batch_size, max_batches=1
        ) or {}
        node_count = int(summary.get("nodes", 0) or 0)
        rel_count = int(summary.get("relationships", 0) or 0)
        nodes_updated += node_count
        rels_updated += rel_count
        batches += 1
        logger.info(
            "conflict-key backfill brain=%s batch=%s nodes=%s relationships=%s "
            "total_nodes=%s total_relationships=%s",
            brain_id,
            batches,
            node_count,
            rel_count,
            nodes_updated,
            rels_updated,
        )
        if node_count == 0 and rel_count == 0:
            status = "done"
            break
    if status == "done":
        try:
            set_conflict_keys_backfill(adapter, brain_id, "done")
        except (NotImplementedError, KeyError):
            pass
    return {
        "brain_id": brain_id,
        "nodes": nodes_updated,
        "relationships": rels_updated,
        "batches": batches,
        "status": status,
    }


def enqueue_conflict_key_backfill(brain_id: str) -> str:
    from src.workers.tasks.conflicts import backfill_conflict_keys

    task_id = str(uuid4())
    backfill_conflict_keys.apply_async(
        args=[{"brain_id": str(brain_id).strip() or "default"}],
        task_id=task_id,
    )
    return task_id


def maybe_enqueue_on_conflict_detect_enable(
    brain: Any,
    previous_mode: str,
    new_mode: str,
) -> str | None:
    """Enqueue backfill when detection is switched on and keys are not done."""
    previous = normalize_conflict_detect_mode(previous_mode)
    current = normalize_conflict_detect_mode(new_mode)
    if current not in _ENABLED_DETECT_MODES:
        return None
    if previous in _ENABLED_DETECT_MODES:
        return None
    if backfill_status_for(brain) == "done":
        return None
    brain_id = getattr(brain, "name_key", None) or ""
    if not str(brain_id).strip():
        return None
    try:
        task_id = enqueue_conflict_key_backfill(str(brain_id).strip())
    except Exception:
        logger.exception(
            "conflict-key backfill enqueue failed brain=%s", brain_id
        )
        return None
    logger.info(
        "conflict-key backfill enqueued brain=%s task_id=%s",
        brain_id,
        task_id,
    )
    return task_id
