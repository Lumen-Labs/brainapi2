"""Celery queue names and worker selection for ingest vs conflict_scan."""

from __future__ import annotations

import os

CONFLICT_SCAN_QUEUE = "conflict_scan"
CONFLICT_SCAN_WORKER_ROLE = "conflict_scan"
INGEST_WORKER_ROLE = "ingest"
CONFLICT_SCAN_WORKER_SERVICE = "brainapi-conflict-worker"
INGEST_WORKER_SERVICE = "brainapi-worker"

EXTRACT_QUEUE = "ingest_extract"
PUBLISH_QUEUE = "ingest_publish"

CORE_WORKER_QUEUE_NAMES = (
    "ingest_data",
    "process_architect_relationships",
    "ingest_structured_data",
    "consolidate_graph",
    "finalize_ingestion",
    "ingest_file",
    EXTRACT_QUEUE,
    PUBLISH_QUEUE,
    CONFLICT_SCAN_QUEUE,
)

CONFLICT_SCAN_TASK_NAMES = (
    "src.workers.tasks.conflicts.scan_conflicts",
    "src.workers.tasks.conflicts.backfill_conflict_keys",
    "src.workers.tasks.conflicts.detect_conflicts_incremental",
)


def env_flag_enabled(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def conflict_scan_dedicated_worker_enabled() -> bool:
    return env_flag_enabled("CONFLICT_SCAN_DEDICATED_WORKER", default=False)


def worker_role() -> str:
    raw = (os.getenv("CELERY_WORKER_ROLE") or "").strip().lower()
    if raw in {CONFLICT_SCAN_WORKER_ROLE, "conflict"}:
        return CONFLICT_SCAN_WORKER_ROLE
    if raw in {"extract", "publish"}:
        return raw
    return INGEST_WORKER_ROLE


def worker_service_name() -> str:
    if worker_role() == CONFLICT_SCAN_WORKER_ROLE:
        return CONFLICT_SCAN_WORKER_SERVICE
    return INGEST_WORKER_SERVICE


def conflict_scan_worker_concurrency() -> int:
    raw = (os.getenv("CONFLICT_SCAN_WORKER_CONCURRENCY") or "1").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 1
    return max(1, value)


def unique_queue_names(*groups: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    names: list[str] = []
    for group in groups:
        for name in group:
            if not name or name in seen:
                continue
            seen.add(name)
            names.append(name)
    return tuple(names)


def selected_worker_queue_names(
    declared_queue_names: tuple[str, ...] | list[str],
) -> tuple[str, ...]:
    names = unique_queue_names(declared_queue_names)
    if worker_role() == "extract":
        return (EXTRACT_QUEUE,)
    if worker_role() == "publish":
        return (PUBLISH_QUEUE,)
    if worker_role() == CONFLICT_SCAN_WORKER_ROLE:
        return (CONFLICT_SCAN_QUEUE,)
    if conflict_scan_dedicated_worker_enabled():
        return tuple(name for name in names if name != CONFLICT_SCAN_QUEUE)
    return names


def should_run_ingest_side_effects() -> bool:
    return worker_role() != CONFLICT_SCAN_WORKER_ROLE


def apply_worker_queue_selection(
    instance,
    options=None,
    declared_queue_names: tuple[str, ...] | list[str] = (),
) -> tuple[str, ...] | None:
    options = options or {}
    if options.get("queues"):
        return None
    names = selected_worker_queue_names(declared_queue_names)
    amqp = getattr(getattr(instance, "app", None), "amqp", None)
    queues = getattr(amqp, "queues", None)
    select = getattr(queues, "select", None)
    if callable(select):
        select(names)
    return names
