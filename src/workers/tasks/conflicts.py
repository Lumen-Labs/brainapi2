"""On-demand and incremental conflict-detection jobs."""

from src.core.backups.fence import pause_during_backup
from src.workers.app import ingestion_app


def _brain_id(args: dict | None = None) -> str:
    return (args or {}).get("brain_id") or "default"


@ingestion_app.task(
    bind=True,
    name="src.workers.tasks.conflicts.scan_conflicts",
    acks_late=True,
    reject_on_worker_lost=True,
)
@pause_during_backup(_brain_id)
def scan_conflicts(self, args: dict | None = None):
    payload = args or {}
    brain_id = payload.get("brain_id") or "default"
    use_llm = payload.get("use_llm")
    from src.core.saving.conflicts import detect_conflicts
    from src.services.data.main import data_adapter
    from src.services.kg_agent.main import graph_adapter
    from src.workers.tasks.ingestion import set_ingestion_task_status

    set_ingestion_task_status(
        self.request.id, brain_id, "started", stage="conflict_scan"
    )
    stored = detect_conflicts(
        data_adapter,
        graph_adapter,
        brain_id,
        use_llm=use_llm,
    )
    payload_out = stored.to_dict() if hasattr(stored, "to_dict") else {
        "count": len(stored),
        "conflict_ids": [item.id for item in stored],
    }
    set_ingestion_task_status(
        self.request.id,
        brain_id,
        "completed",
        stage="conflict_scan",
        counts={
            "conflicts": payload_out.get("count", len(stored)),
            "truncated": payload_out.get("truncated", False),
            "scanned_relationships": payload_out.get("scanned_relationships", 0),
            "total_relationships": payload_out.get("total_relationships"),
            "llm_truncated": payload_out.get("llm_truncated", False),
            "stale_resolved": payload_out.get("stale_resolved", 0),
        },
    )
    return {"brain_id": brain_id, **payload_out}


@ingestion_app.task(
    bind=True,
    name="src.workers.tasks.conflicts.backfill_conflict_keys",
    acks_late=True,
    reject_on_worker_lost=True,
)
@pause_during_backup(_brain_id)
def backfill_conflict_keys(self, args: dict | None = None):
    payload = args or {}
    brain_id = payload.get("brain_id") or "default"
    max_batches = payload.get("max_batches")
    batch_size = payload.get("batch_size")
    from src.core.saving.conflict_key_backfill import (
        DEFAULT_BACKFILL_BATCH,
        run_conflict_key_backfill,
    )
    from src.services.data.main import data_adapter
    from src.services.kg_agent.main import graph_adapter
    from src.workers.tasks.ingestion import set_ingestion_task_status

    set_ingestion_task_status(
        self.request.id, brain_id, "started", stage="conflict_key_backfill"
    )
    kwargs: dict = {}
    if max_batches is not None:
        kwargs["max_batches"] = max_batches
    kwargs["batch_size"] = (
        batch_size if batch_size is not None else DEFAULT_BACKFILL_BATCH
    )
    summary = run_conflict_key_backfill(
        graph_adapter,
        data_adapter,
        brain_id,
        **kwargs,
    )
    set_ingestion_task_status(
        self.request.id,
        brain_id,
        "completed" if summary.get("status") == "done" else "started",
        stage="conflict_key_backfill",
        counts={
            "nodes": summary.get("nodes", 0),
            "relationships": summary.get("relationships", 0),
            "batches": summary.get("batches", 0),
        },
    )
    return summary


@ingestion_app.task(
    bind=True,
    name="src.workers.tasks.conflicts.detect_conflicts_incremental",
    acks_late=True,
    reject_on_worker_lost=True,
)
@pause_during_backup(_brain_id)
def detect_conflicts_incremental(self, args: dict | None = None):
    payload = args or {}
    brain_id = payload.get("brain_id") or "default"
    fact_ids = list(payload.get("fact_ids") or [])
    subject_uuids = list(payload.get("subject_uuids") or [])
    from src.core.saving.conflicts import detect_conflicts
    from src.services.data.main import data_adapter
    from src.services.kg_agent.main import graph_adapter

    stored = detect_conflicts(
        data_adapter,
        graph_adapter,
        brain_id,
        fact_ids=fact_ids or None,
        subject_uuids=subject_uuids or None,
        use_llm=payload.get("use_llm"),
    )
    payload_out = stored.to_dict() if hasattr(stored, "to_dict") else {
        "count": len(stored),
        "conflict_ids": [item.id for item in stored],
    }
    return {"brain_id": brain_id, **payload_out}
