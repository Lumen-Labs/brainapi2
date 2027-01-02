"""Durable cooperative cancellation for explicitly tracked ingestion roots."""

import os
from contextvars import ContextVar
from functools import wraps
from uuid import uuid4

from celery.exceptions import Ignore

from src.core.saving.ingest_batch import active_status, ingest_phase
from src.core.saving.pipeline_store import collection

TERMINAL = {"completed", "failed", "partial_failed", "cancelled"}
_current = ContextVar("ingestion_cancellation", default=None)


def _runs(brain_id):
    return collection(brain_id, "ingest_runs")


def _graph_touches(brain_id):
    return collection(brain_id, "ingest_graph_touches")


def load_run(brain_id, task_id):
    """Return the stored ingestion run document, if it exists."""
    return _runs(brain_id).find_one({"_id": task_id})


def enabled():
    return os.getenv("INGESTION_CANCELLATION_ENABLED") == "1"


def task_control_enabled():
    return enabled() or os.getenv("STAGED_INGESTION_ENABLED") == "1"


def register(brain_id, task_id):
    if not enabled():
        return {}
    _runs(brain_id).update_one(
        {"_id": task_id},
        {"$setOnInsert": {"status": "active", "workers": [], "revision": ""}},
        upsert=True,
    )
    return {"ingestion_root": task_id}


def _change(brain_id, task_id, transition, *, store=None):
    runs = (store or _runs)(brain_id)
    while True:
        run = runs.find_one({"_id": task_id})
        if run is None:
            return None
        changes = transition(run)
        if changes is None:
            return run
        changes["revision"] = uuid4().hex
        result = runs.update_one(
            {"_id": task_id, "revision": run["revision"]}, {"$set": changes}
        )
        if result.modified_count:
            return {**run, **changes}


class CancellationConflict(Exception):
    pass


def request_cancellation(brain_id, task_id, mode):
    def transition(run):
        if run.get("mode") == mode:
            return None
        if ingest_phase(run) == "staging":
            return {"mode": mode, "status": "discarding" if mode == "rollback" else active_status(run, "publishing")}
        if run["status"] != "active" or mode != "keep_saved":
            raise CancellationConflict
        return {
            "mode": mode,
            "status": "cancelling" if run["workers"] else "cancelled",
        }

    return _change(brain_id, task_id, transition)


def cancellation_status(run):
    if run.get("mode") and ingest_phase(run) in {"publishing", "discarding"}:
        return "cancelling"
    return ingest_phase(run)


def public_state(brain_id, task_id, payload):
    if not task_control_enabled():
        return payload
    run = _runs(brain_id).find_one({"_id": task_id})
    if run and run.get("text_batch"):
        from src.core.saving.ingest_batch import public_items

        payload = {**payload, "items": public_items(run)}
    if run and run.get("resolve_mode") == "batch":
        payload = {
            **payload, "resolve_mode": "batch", "resolve_state": run["resolve_state"],
        }
    if run and run.get("mode"):
        status = cancellation_status(run)
        return {**payload, "status": status, "stage": status, "cancellation_mode": run["mode"]}
    if run and run.get("staged") and ingest_phase(run) in {
        "publishing", "discarding", "completed", "failed", "rollback_failed",
        "publish_partial", "partial_failed",
    }:
        status = "processing" if ingest_phase(run) in {"publishing", "discarding"} else ingest_phase(run)
        extra = {"status": status, "stage": run.get("stage") or ingest_phase(run)}
        units = run.get("units") or {}
        if not run.get("text_batch") and len(units) == 1:
            unit = next(iter(units.values()))
            revision_status = unit.get("revision_status")
            if revision_status:
                extra["revision_status"] = revision_status
                if unit.get("retryable"):
                    extra.update(error=unit["error"], error_code=unit["error_code"], retryable=True)
                if revision_status == "skipped_ambiguous":
                    from src.core.saving.effective_dates import REVISION_HINT

                    extra["revision_hint"] = REVISION_HINT
        if run.get("rollback_reason"):
            extra["rollback_reason"] = run["rollback_reason"]
        error = run.get("error") or payload.get("error")
        if not error and status in {"failed", "rollback_failed", "partial_failed"}:
            error = next(
                (
                    unit.get("error")
                    for unit in units.values()
                    if isinstance(unit, dict) and unit.get("error")
                ),
                None,
            ) or "Ingestion failed"
        if error:
            extra["error"] = error
        if run.get("ocr_pages_accepted") or run.get("ocr_pages_failed") or run.get("ocr_total_pages"):
            extra["ocr_pages_accepted"] = int(run.get("ocr_pages_accepted") or 0)
            extra["ocr_pages_failed"] = int(run.get("ocr_pages_failed") or 0)
            if run.get("ocr_total_pages"):
                extra["ocr_total_pages"] = run["ocr_total_pages"]
        return {**payload, **extra}
    if run and ingest_phase(run) in {"active", "staging"}:
        modes = ["keep_saved", "rollback"] if ingest_phase(run) == "staging" else ["keep_saved"]
        pages = run.get("ocr_pages") or {}
        accepted = int(run.get("ocr_pages_accepted") or 0) or sum(
            1 for state in pages.values() if state == "accepted"
        )
        failed = int(run.get("ocr_pages_failed") or 0) or sum(
            1 for state in pages.values() if state == "failed"
        )
        if run.get("callback_deadline") and (accepted or failed or run.get("units")):
            closed = run.get("ocr_partial") and run.get("sealed")
            extra = {
                "status": "partial_failed" if closed else "processing",
                "stage": "partial_failed" if closed else "processing",
                "ocr_pages_accepted": accepted,
                "ocr_pages_failed": failed,
                "cancellation_modes": modes,
            }
            if run.get("ocr_total_pages"):
                extra["ocr_total_pages"] = run["ocr_total_pages"]
            if closed and run.get("error"):
                extra["error"] = run["error"]
            return {**payload, **extra}
        return {"status": "queued", **payload, "cancellation_modes": modes}
    return payload


def record_terminal(brain_id, task_id, status):
    if not enabled():
        return
    _change(
        brain_id, task_id,
        lambda run: {"status": status} if run["status"] == "active" else None,
    )


def checkpoint():
    from src.core.saving.ingest_write_buffer import check_staged_claim
    from src.core.saving.source_revision_lock import source_revision_checkpoint

    check_staged_claim()
    source_revision_checkpoint()
    scope = _current.get()
    if scope and _runs(scope[0]).find_one({"_id": scope[1]})["status"] != "active":
        raise Ignore()


def chain_headers():
    scope = _current.get()
    return {"ingestion_root": scope[1]} if scope else {}


def tracked_worker(brain_from_args):
    def decorate(fn):
        @wraps(fn)
        def wrapped(task, *args, **kwargs):
            root = (getattr(task.request, "headers", None) or {}).get("ingestion_root")
            if not isinstance(root, str) or not root:
                return fn(task, *args, **kwargs)

            brain_id = brain_from_args(*args, **kwargs)
            worker = uuid4().hex
            run = _change(
                brain_id, root,
                lambda row: {"workers": [*row["workers"], worker]}
                if row["status"] == "active" else None,
            )
            if not run or worker not in run["workers"]:
                raise Ignore()

            def leave(row):
                workers = [entry for entry in row["workers"] if entry != worker]
                changes = {"workers": workers}
                if not workers and row["status"] == "cancelling":
                    changes["status"] = "cancelled"
                return changes

            token = _current.set((brain_id, root))
            try:
                return fn(task, *args, **kwargs)
            finally:
                _current.reset(token)
                _change(brain_id, root, leave)

        return wrapped

    return decorate
