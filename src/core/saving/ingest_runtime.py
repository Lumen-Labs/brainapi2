"""Reconciliation runtime for workers sharing one deployment's lock directory."""

import logging

from src.core.backups.fence import BrainFenced, write_access
from src.core.saving import ingest_access_gate, ingest_cancellation, ingest_staging
from src.core.saving.ingest_batch import BATCH_ACTIVE
from src.core.saving.batch_resolve_lock import (
    BatchLeaseUnavailable,
    batch_enabled,
    batch_identity_guard,
    identity_checkpoint,
)
from src.core.saving.ingest_publication import publish_staged_run, rollback_published_run
from src.core.saving.ingest_recovery import cleanup_abandoned_staging, reconcile_run
from src.core.saving.ingest_worker import dispatch_staged_source

log = logging.getLogger(__name__)


def recover_brain(brain_id, data_client, vector_client, graph_client):
    try:
        with write_access(brain_id):
            _recover_brain(brain_id, data_client, vector_client, graph_client)
    except BrainFenced:
        pass


def _recover_brain(brain_id, data_client, vector_client, graph_client):
    def publish(brain, root):
        run = ingest_cancellation._runs(brain).find_one({"_id": root})
        batch = bool(run and run.get("resolve_mode") == "batch")
        if not batch_enabled():
            if batch:
                raise ingest_access_gate.BrainPublicationBusy("Batch resolution is disabled")
            return publish_staged_run(
                brain, root, ingest_access_gate.publication_gate, data_client, vector_client, graph_client
            )

        try:
            # All staged publishers on a batch-enabled installation share the
            # identity lease; no legacy publish can race a batch graph read.
            with batch_identity_guard(brain):
                if batch:
                    from src.core.instances import vector_store_adapter
                    from src.core.saving.batch_resolution import resolve_sealed_batch

                    gate = ingest_access_gate._gates(brain).find_one({"_id": "publication"})
                    if gate and gate.get("publication") not in {None, root}:
                        raise ingest_access_gate.BrainPublicationBusy("Another run owns publication")
                    resolve_sealed_batch(brain, root, graph_client, vector_store_adapter, data_client)
                identity_checkpoint()
                return publish_staged_run(
                    brain, root, ingest_access_gate.publication_gate, data_client, vector_client, graph_client
                )
        except BatchLeaseUnavailable as exc:
            raise ingest_access_gate.BrainPublicationBusy(str(exc)) from exc

    def rollback(brain, root):
        rollback_published_run(brain, root, data_client, vector_client, graph_client)

    runs = ingest_cancellation._runs(brain_id)
    indexer = getattr(runs, "create_index", None)
    if callable(indexer):
        try:
            try:
                indexer("pending_cleanup", partialFilterExpression={"pending_cleanup": True})
            except TypeError:
                indexer("pending_cleanup")
        except Exception:
            log.exception("Could not create pending_cleanup index on ingest_runs for brain %s", brain_id)
    active = {"staging", "publishing", "discarding", "publish_partial"}
    if batch_enabled():
        active.update(BATCH_ACTIVE)
    gate = ingest_access_gate._gates(brain_id).find_one({"_id": "publication"})
    owner = gate.get("publication") if gate else None
    if owner:
        run = runs.find_one({"_id": owner})
        if run and run["status"] in {"completed", "partial_failed", "cancelled", "failed", "rollback_failed"}:
            try:
                with ingest_access_gate.publication_gate(brain_id, owner):
                    pass
            except ingest_access_gate.BrainPublicationBusy:
                pass

    for run in runs.find({"status": {"$in": sorted(active)}}):
        try:
            reconcile_run(brain_id, run["_id"], dispatch_staged_source, publish, rollback)
        except ingest_access_gate.BrainPublicationBusy:
            continue
        except Exception:
            log.exception("Staged ingestion reconciliation failed")

    for run in runs.find({"pending_cleanup": True}):
        if not ingest_staging.needs_abandoned_cleanup(run):
            continue
        try:
            cleanup_abandoned_staging(brain_id, run["_id"])
        except Exception:
            log.exception(
                "Staged ingestion leftover cleanup failed for %s in brain %s",
                run["_id"], brain_id,
            )
