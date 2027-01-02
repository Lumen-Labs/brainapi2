"""State transitions for imports whose workers write only to staging."""

import logging
from time import time
from uuid import NAMESPACE_URL, uuid4, uuid5

from src.core.saving import ingest_cancellation
from src.core.saving.ingest_batch import active_status, ingest_phase
from src.core.saving.effective_dates import stamp_dispatch

CLAIM_SECONDS = 120
DISPATCH_RETRY_SECONDS = 30
MAX_UNIT_FAILURES = 3
MAX_SETTLEMENT_FAILURES = 5
MAX_ROLLBACK_FAILURES = MAX_SETTLEMENT_FAILURES
REMOTE_OCR_DEADLINE_SECONDS = 3600
SMALL_REMOTE_OCR_DEADLINE_SECONDS = 300
SMALL_REMOTE_OCR_MAX_BYTES = 1024 * 1024
OCR_PAGE_IDLE_SECONDS = 120
REMOTE_OCR_TIMEOUT_ERROR = "Document parser did not return a result before the deadline"
REMOTE_OCR_SUBMIT_TIMEOUT_ERROR = "Document parser did not respond before the timeout"
REMOTE_OCR_REJECTED_ERROR = "Document parser rejected the ingestion request"
REMOTE_OCR_EMPTY_ERROR = "Ingestion produced no text"
TERMINAL_TASK_STATUSES = {"completed", "failed", "partial_failed"}
_SOFT_PAGE_FAILURE_MARKERS = (
    "ingestion produced no text",
    "success callback rejected",
    "success callback failed",
)
log = logging.getLogger(__name__)


def create_run(
    brain_id, root_id, *, callback_deadline=None, upload_deadline=None,
    message=None, discovery=False, small_remote_ocr=False,
):
    """Create the run and, for direct submissions, its first dispatch intent."""
    unit_id = None
    units = {}
    if message is not None:
        key = "discovery" if discovery else "source"
        unit_id = uuid5(NAMESPACE_URL, f"brainapi:ingest:{root_id}:{key}").hex
        units[unit_id] = {"state": "pending", "ordinal": 0, "message": stamp_dispatch(message)}
    inserted = {
        "status": "staging",
        "staged": True,
        "revision": "",
        "units": units,
        "publication_cursor": 0,
        "sealed": message is not None and not discovery,
        "callback_deadline": callback_deadline,
        "upload_deadline": upload_deadline,
    }
    if small_remote_ocr:
        inserted["small_remote_ocr"] = True
    ingest_cancellation._runs(brain_id).update_one(
        {"_id": root_id},
        {"$setOnInsert": inserted},
        upsert=True,
    )
    return unit_id


def _unit_failure_error(run, fallback="Ingestion failed"):
    for unit in (run.get("units") or {}).values():
        if isinstance(unit, dict) and unit.get("error"):
            return unit["error"]
    return run.get("error") or fallback


def expire_file_upload(brain_id, root_id):
    def transition(run):
        deadline = run.get("upload_deadline")
        if ingest_phase(run) == "staging" and not run["units"] and deadline and deadline <= time():
            return {
                "status": "discarding",
                "discard_result": "failed",
                "error": "File upload expired before ingestion started",
                "stage": "save",
            }
        return None

    return ingest_cancellation._change(brain_id, root_id, transition)


def register_unit(brain_id, root_id, key, message, *, seal=False, task_id=None):
    """Persist a dispatch intent before sending its broker message."""
    unit_id = task_id or uuid5(NAMESPACE_URL, f"brainapi:ingest:{root_id}:{key}").hex

    message = stamp_dispatch(message)

    def transition(run):
        if ingest_phase(run) != "staging" or run.get("sealed") or unit_id in run["units"]:
            return None
        return {"sealed": seal, "units": {
            **run["units"],
            unit_id: {
                "state": "pending",
                "ordinal": len(run["units"]),
                "message": message,
            },
        }}

    run = ingest_cancellation._change(brain_id, root_id, transition)
    if run and ingest_phase(run) == "staging" and unit_id in run["units"]:
        return unit_id
    return None


def ocr_unit_id(root_id, page_index):
    return uuid5(NAMESPACE_URL, f"brainapi:ingest:{root_id}:ocr:{page_index}").hex


def _ocr_counts(run):
    pages = (run or {}).get("ocr_pages") or {}
    accepted = sum(1 for state in pages.values() if state == "accepted")
    failed = sum(1 for state in pages.values() if state == "failed")
    return accepted, failed


def _ocr_page_key(page_index, pages):
    if page_index is None:
        return f"anon:{len(pages)}"
    return str(int(page_index))


def _ocr_touch(run, total_pages=None):
    now = time()
    changes = {
        "ocr_last_callback_at": now,
        "ocr_idle_seal_after": now + OCR_PAGE_IDLE_SECONDS,
    }
    stored = int(run.get("ocr_total_pages") or 0)
    if total_pages:
        incoming = int(total_pages)
        if incoming > stored:
            changes["ocr_total_pages"] = incoming
    if run.get("small_remote_ocr") and not (run.get("ocr_pages") or {}):
        changes["callback_deadline"] = now + SMALL_REMOTE_OCR_DEADLINE_SECONDS
    return now, changes


def _ocr_incomplete(run, accepted, failed):
    total = run.get("ocr_total_pages")
    if failed:
        return True
    return bool(total) and (accepted + failed) < int(total)


def _ocr_close_action(run, now, *, rejected=False):
    accepted, failed = _ocr_counts(run)
    accounted = accepted + failed
    total = run.get("ocr_total_pages")
    past_deadline = run.get("callback_deadline") is not None and run["callback_deadline"] <= now
    finished = (total and accounted >= int(total)) or rejected or past_deadline
    if not finished:
        if total:
            return None
        idle_after = run.get("ocr_idle_seal_after")
        if idle_after is None or idle_after > now or not accounted:
            return None
    if not accepted:
        return "fail"
    if _ocr_incomplete(run, accepted, failed):
        return "partial"
    return "seal"


def _ocr_partial_error(accepted, failed, total):
    total = int(total or (accepted + failed))
    missing = max(0, total - accepted - failed)
    return (
        f"OCR finished with {accepted} of {total} pages accepted; "
        f"{failed} failed, {missing} missing"
    )


def _apply_ocr_close(changes, run, now, *, rejected=False):
    merged = {**run, **changes}
    if "ocr_pages" in changes:
        merged["ocr_pages"] = changes["ocr_pages"]
    action = _ocr_close_action(merged, now, rejected=rejected)
    if action in {"seal", "partial"} and not merged.get("sealed"):
        changes["sealed"] = True
        accepted, failed = _ocr_counts(merged)
        changes["ocr_pages_accepted"] = accepted
        changes["ocr_pages_failed"] = failed
        if action == "partial":
            changes["ocr_partial"] = True
            changes["error"] = _ocr_partial_error(
                accepted, failed, merged.get("ocr_total_pages"),
            )
    elif action == "fail" and merged.get("status") == "staging":
        changes["status"] = "failed"
        changes["error"] = merged.get("last_ocr_error") or REMOTE_OCR_TIMEOUT_ERROR
    return changes


def register_ocr_callback(brain_id, root_id, message, page_index=None, total_pages=None):
    """Accept one page of OCR text. Replays of the same page_index stay idempotent."""
    outcome = {"unit_id": None, "created": False, "rejected": True}

    def transition(run):
        deadline = run.get("callback_deadline")
        pages = dict(run.get("ocr_pages") or {})
        closed = (
            ingest_phase(run) != "staging"
            or run.get("sealed")
            or (deadline is not None and deadline <= time())
        )
        if page_index is not None:
            unit_id = ocr_unit_id(root_id, int(page_index))
            key = _ocr_page_key(page_index, pages)
            if unit_id in run.get("units", {}) or pages.get(key) == "accepted":
                outcome.update(unit_id=unit_id, created=False, rejected=closed)
                return None
            if closed:
                return None
        else:
            if closed:
                return None
            accepted, failed = _ocr_counts(run)
            unit_id = ocr_unit_id(root_id, accepted + failed)
            key = _ocr_page_key(None, pages)
            while unit_id in run.get("units", {}):
                accepted += 1
                unit_id = ocr_unit_id(root_id, accepted + failed)
        unit = {
            "state": "pending",
            "ordinal": len(run["units"]),
            "message": message,
        }
        pages[key] = "accepted"
        now, changes = _ocr_touch(run, total_pages)
        changes["units"] = {**run["units"], unit_id: unit}
        changes["ocr_pages"] = pages
        accepted, failed = _ocr_counts({**run, "ocr_pages": pages})
        changes["ocr_pages_accepted"] = accepted
        changes["ocr_pages_failed"] = failed
        changes = _apply_ocr_close(changes, run, now)
        outcome.update(unit_id=unit_id, created=True, rejected=False)
        return changes

    run = ingest_cancellation._change(brain_id, root_id, transition)
    if outcome["rejected"] or not outcome["unit_id"]:
        return None
    if outcome["created"]:
        _sync_ocr_task_status(brain_id, root_id, run)
        maybe_finish_remote_ocr(brain_id, root_id)
    return outcome["unit_id"], outcome["created"]


def _ocr_status_extra(run):
    accepted, failed = _ocr_counts(run)
    if not accepted:
        accepted = _accepted_ocr_count(run, run)
    if not failed:
        try:
            failed = int(run.get("ocr_pages_failed") or 0)
        except (TypeError, ValueError):
            failed = 0
    extra = {
        "ocr_pages_failed": failed,
        "remote_ocr_deadline": run.get("callback_deadline") or run.get("remote_ocr_deadline"),
    }
    if accepted:
        extra["ocr_pages_accepted"] = accepted
    total = run.get("ocr_total_pages")
    if total:
        extra["ocr_total_pages"] = total
    if run.get("ocr_partial"):
        extra["ocr_partial"] = True
    return extra, accepted, failed


def _sync_ocr_task_status(brain_id, task_id, run):
    if not run:
        return None
    extra, accepted, failed = _ocr_status_extra(run)
    try:
        from src.workers.tasks.ingestion import set_ingestion_task_status

        if run.get("ocr_partial"):
            return set_ingestion_task_status(
                task_id,
                brain_id,
                "partial_failed",
                stage="partial_failed",
                error=_ocr_partial_error(accepted, failed, run.get("ocr_total_pages")),
                extra=extra,
                counts={
                    "ocr_pages_accepted": accepted,
                    "ocr_pages_failed": failed,
                    "ocr_total_pages": run.get("ocr_total_pages"),
                },
            )
        return set_ingestion_task_status(
            task_id,
            brain_id,
            "started",
            stage="processing",
            extra=extra,
        )
    except Exception:
        log.debug("Could not record OCR status for %s", task_id, exc_info=True)
        return None


def _update_unit(brain_id, root_id, unit_id, update):
    def transition(run):
        unit = run.get("units", {}).get(unit_id)
        if ingest_phase(run) != "staging" or unit is None:
            return None
        replacement = update(unit)
        if replacement is None:
            return None
        return {"units": {**run["units"], unit_id: replacement}}

    run = ingest_cancellation._change(brain_id, root_id, transition)
    if run and ingest_phase(run) == "staging":
        return run["units"].get(unit_id)
    return None


def claim_unit(brain_id, root_id, unit_id):
    token = uuid4().hex

    def claim(unit):
        now = time()
        if unit["state"] in {"complete", "failed"} or unit.get("expires_at", 0) > now:
            return None
        return {**unit, "state": "running", "token": token, "expires_at": now + CLAIM_SECONDS}

    unit = _update_unit(brain_id, root_id, unit_id, claim)
    return token if unit and unit.get("token") == token else None


def renew_claim(brain_id, root_id, unit_id, token):
    def renew(unit):
        now = time()
        if unit["state"] != "running" or unit.get("token") != token:
            return None
        return {**unit, "expires_at": now + CLAIM_SECONDS}

    unit = _update_unit(brain_id, root_id, unit_id, renew)
    return bool(unit and unit.get("token") == token and unit["expires_at"] > time())


def complete_unit(brain_id, root_id, unit_id, token, output_ref, *, revision_status=None):
    """Commit a reference to immutable, attempt-scoped staged output."""
    def complete(unit):
        if unit.get("token") != token or unit["expires_at"] <= time():
            return None
        return {
            "state": "complete",
            "ordinal": unit["ordinal"],
            "attempt": token,
            "output_ref": output_ref,
            **({"revision_status": revision_status} if revision_status else {}),
        }

    unit = _update_unit(brain_id, root_id, unit_id, complete)
    if not (unit and unit.get("attempt") == token and unit.get("output_ref") == output_ref):
        return False
    close_staging(brain_id, root_id)
    return True


def crawl_attempt_idempotency_key(base, brain_id, root_id, unit_id):
    """Return a crawl idempotency key that changes after a recorded unit failure."""
    failures = 0
    run = ingest_cancellation.load_run(brain_id, root_id)
    if run:
        unit = (run.get("units") or {}).get(unit_id) or {}
        try:
            failures = int(unit.get("failures") or 0)
        except (TypeError, ValueError):
            failures = 0
    return f"{base}:{failures}"


def record_unit_failure(brain_id, root_id, unit_id, token, *, error=None, stage=None):
    """Retry failed work with backoff, then discard an exhausted run."""
    captured = error or "processing_failed"

    def transition(run):
        unit = run.get("units", {}).get(unit_id, {})
        now = time()
        if (
            ingest_phase(run) != "staging"
            or unit.get("token") != token
            or unit["expires_at"] <= now
        ):
            return None
        failures = unit.get("failures", 0) + 1
        if failures >= MAX_UNIT_FAILURES:
            failed = {
                "state": "failed",
                "ordinal": unit["ordinal"],
                "error": captured,
            }
            if run.get("text_batch"):
                return {"units": {**run["units"], unit_id: failed}}
            changes = {
                "status": "discarding",
                "discard_result": "failed",
                "units": {**run["units"], unit_id: failed},
                "error": captured,
            }
            if stage:
                changes["stage"] = stage
            return changes
        retry = {
            **unit,
            "state": "pending",
            "failures": failures,
            "expires_at": 0,
            "dispatch_after": now + DISPATCH_RETRY_SECONDS,
            "error": captured,
        }
        if stage:
            retry["stage"] = stage
        return {"units": {**run["units"], unit_id: retry}}

    return ingest_cancellation._change(brain_id, root_id, transition)


def reserve_dispatch(brain_id, root_id, unit_id):
    """Return the persisted message once per dispatch retry window."""
    dispatch_id = uuid4().hex

    def reserve(unit):
        now = time()
        if (
            unit["state"] in {"complete", "failed"}
            or unit.get("expires_at", 0) > now
            or unit.get("dispatch_after", 0) > now
        ):
            return None
        return {
            **unit,
            "dispatch_id": dispatch_id,
            "dispatch_after": now + DISPATCH_RETRY_SECONDS,
        }

    unit = _update_unit(brain_id, root_id, unit_id, reserve)
    if unit and unit.get("dispatch_id") == dispatch_id:
        return unit["message"]
    return None


def pending_dispatches(brain_id, root_id):
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    if not run or ingest_phase(run) != "staging":
        return []
    now = time()
    return [
        (unit_id, unit["message"])
        for unit_id, unit in run["units"].items()
        if unit["state"] not in {"complete", "failed"}
        and unit.get("expires_at", 0) <= now
        and unit.get("dispatch_after", 0) <= now
    ]


def close_staging(brain_id, root_id, mode=None):
    """Freeze the set of completed units before publishing or discarding."""
    if mode not in (None, "keep_saved", "rollback"):
        raise ValueError("Unknown cancellation mode")

    def transition(run):
        if ingest_phase(run) != "staging":
            return None
        terminal_units = {"complete", "failed"} if run.get("text_batch") else {"complete"}
        if mode is None and (
            not run.get("sealed")
            or (not run["units"] and "discovered" not in run)
            or any(unit["state"] not in terminal_units for unit in run["units"].values())
        ):
            return None
        if mode is None and run.get("text_batch") and not _completed_units(run):
            # No live writes to undo; the cleanup sweep removes abandoned attempt output.
            return {
                "status": "failed",
                "units": _terminal_units(run),
                "pending_cleanup": True,
                "error": _unit_failure_error(run),
                "stage": run.get("stage") or "save",
            }
        return {"status": "discarding" if mode == "rollback" else active_status(run, "publishing"), "mode": mode}

    return ingest_cancellation._change(brain_id, root_id, transition)


def seal_units(brain_id, root_id):
    """Close discovery after every dispatch intent has been registered."""
    return ingest_cancellation._change(
        brain_id, root_id,
        lambda run: {"sealed": True}
        if ingest_phase(run) == "staging" and not run.get("sealed") else None,
    )


def _completed_units(run):
    units = (run or {}).get("units") or {}
    if not isinstance(units, dict):
        return []
    return sorted(
        (
            unit
            for unit in units.values()
            if isinstance(unit, dict) and unit.get("state") == "complete"
        ),
        key=lambda unit: unit.get("ordinal", 0),
    )


def publication_operation_id(root_id, cursor):
    return uuid5(NAMESPACE_URL, f"brainapi:publish:{root_id}:{cursor}").hex


def next_publication_unit(brain_id, root_id):
    """Read the durable cursor. Replaying the same position uses the same ID."""
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    if not run or ingest_phase(run) != "publishing":
        return None
    if run.get("resolve_mode") == "batch" and run.get("resolve_state") != "resolved":
        raise RuntimeError("Batch extraction is not publishable until resolution commits")
    cursor = run["publication_cursor"]
    units = _completed_units(run)
    if cursor >= len(units):
        return None
    unit = units[cursor]
    return {
        "cursor": cursor,
        "operation_id": publication_operation_id(root_id, cursor),
        "output_ref": unit["output_ref"],
        "unit_id": next(key for key, value in run["units"].items() if value is unit),
    }


def record_revision_publication_check(brain_id, root_id, cursor, unit_id, outcome):
    """Persist the decision before replay; a crash must not recheck its own writes."""
    from src.core.saving.source_revision_lock import LOCK_FAILURES

    failure = {
        "revision_status": "failed", "error_code": outcome,
        "error": LOCK_FAILURES[outcome], "retryable": True,
    } if outcome in LOCK_FAILURES else {}
    def transition(run):
        unit = run.get("units", {}).get(unit_id, {})
        if (
            ingest_phase(run) != "publishing"
            or run["publication_cursor"] != cursor
            or unit.get("state") != "complete"
            or unit.get("revision_publication_check") is not None
        ):
            return None
        revised = {
            **unit,
            "revision_publication_check": outcome,
            **({"revision_status": outcome} if outcome != "approved" else {}),
            **failure,
        }
        return {"units": {**run["units"], unit_id: revised}}

    run = ingest_cancellation._change(brain_id, root_id, transition)
    decided = (run or {}).get("units", {}).get(unit_id, {}).get("revision_publication_check")
    if decided is None:
        raise RuntimeError("Could not record staged source revision check")
    return decided


def advance_publication(brain_id, root_id, cursor):
    """Advance after the adapter confirms the operation is durable."""
    def transition(run):
        if ingest_phase(run) != "publishing" or run["publication_cursor"] != cursor:
            return None
        if cursor >= len(_completed_units(run)):
            return None
        return {"publication_cursor": cursor + 1}

    return ingest_cancellation._change(brain_id, root_id, transition)


def published_units_before_cursor(brain_id, root_id):
    """Completed units already applied before the current publication cursor."""
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    if not run or ingest_phase(run) != "publishing":
        return []
    units = _completed_units(run)
    cursor = int(run.get("publication_cursor") or 0)
    return units[: max(0, min(len(units), cursor))]


def units_to_unpublish(brain_id, root_id):
    """Units that reached live stores, including the partially applied cursor unit."""
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    if not run or ingest_phase(run) not in {"publish_partial", "rollback_failed"}:
        return []
    units = _completed_units(run)
    if not units:
        return []
    cursor = run.get("publication_cursor", 0)
    return units[: min(len(units), cursor + 1)]


def _terminal_units(run):
    terminal = {}
    for unit_id, unit in run["units"].items():
        kept = {
            k: unit[k]
            for k in ("state", "ordinal", "error", "error_code", "retryable", "revision_status")
            if k in unit
        }
        if kept.get("state") not in {"complete", "failed"}:
            kept["state"] = "failed"
        terminal[unit_id] = kept
    return terminal


def _published_status(run):
    if run.get("mode"):
        return "cancelled"
    units = run["units"].values()
    failures = sum(u.get("revision_status") == "failed" for u in units)
    if failures and all(
        u.get("revision_status") == "failed" or u["state"] == "failed" for u in units
    ):
        return "failed"
    partial = run.get("ocr_partial") or failures or (
        run.get("text_batch") and any(u["state"] == "failed" for u in units)
    )
    return "partial_failed" if partial else "completed"


def finish_publication(brain_id, root_id):
    """Record completion once every selected unit has been applied."""
    def transition(run):
        if ingest_phase(run) != "publishing":
            return None
        if run["publication_cursor"] != len(_completed_units(run)):
            return None
        terminal = _published_status(run)
        return {
            "status": terminal,
            "units": _terminal_units(run),
            "pending_cleanup": True,
        }

    return ingest_cancellation._change(brain_id, root_id, transition)


def finish_discard(brain_id, root_id):
    """Record cancellation after staged output cleanup is durable."""
    def transition(run):
        if ingest_phase(run) != "discarding":
            return None
        status = run.get("discard_result", "cancelled")
        changes = {"status": status, "units": _terminal_units(run)}
        if status == "failed":
            changes["error"] = run.get("error") or _unit_failure_error(run)
            changes["stage"] = run.get("stage") or "save"
        return changes

    return ingest_cancellation._change(brain_id, root_id, transition)


def _terminal_settlement_status(run):
    if ingest_phase(run) == "publishing":
        if run.get("resolve_mode") == "batch" and run.get("resolve_state") != "resolved":
            return "failed"  # No graph publication can precede the atomic bind.
        if run.get("publication_cursor", 0) >= len(_completed_units(run)):
            return _published_status(run)
        return "publish_partial"
    if ingest_phase(run) == "publish_partial":
        return "rollback_failed"
    if ingest_phase(run) == "discarding" and run.get("mode") == "rollback":
        return "rollback_failed"
    if ingest_phase(run) == "discarding":
        return run.get("discard_result", "failed")
    return "failed"


def record_settlement_failure(brain_id, root_id, phase, error=None, stage=None):
    """Bound discard and publish retries, then fail without holding the brain gate."""
    def transition(run):
        if ingest_phase(run) != phase or phase not in {"discarding", "publishing", "publish_partial"}:
            return None
        failures = run.get("settlement_failures", 0) + 1
        changes = {"settlement_failures": failures}
        if error:
            changes["error"] = error
        if stage:
            changes["stage"] = stage
        if failures >= MAX_SETTLEMENT_FAILURES:
            status = _terminal_settlement_status(run)
            changes["status"] = active_status(run, status)
            if status == "publish_partial":
                changes["settlement_failures"] = 0
            elif status == "rollback_failed" and ingest_phase(run) == "publish_partial":
                changes["pending_cleanup"] = False
                if run.get("rollback_reason"):
                    changes["rollback_reason"] = run["rollback_reason"]
            else:
                changes.update(units=_terminal_units(run), pending_cleanup=True)
            if status in {"failed", "rollback_failed", "partial_failed"}:
                changes["error"] = error or run.get("error") or _unit_failure_error(run)
                changes["stage"] = stage or run.get("stage") or "save"
        return changes

    run = ingest_cancellation._change(brain_id, root_id, transition)
    return bool(run and ingest_phase(run) != phase)


def finish_publish_rollback(brain_id, root_id):
    """Mark a partial publish failed only after live writes have been undone."""
    return ingest_cancellation._change(
        brain_id, root_id,
        lambda run: {
            "status": "failed",
            "units": _terminal_units(run),
            "pending_cleanup": True,
            "error": (
                run.get("error")
                or run.get("rollback_reason")
                or "Publication rollback completed after a save failure"
            ),
            "stage": run.get("stage") or "save",
        } if ingest_phase(run) in {"publish_partial", "rollback_failed"} else None,
    )


def _save_graph_touch(store, root_id, operation_id, touches):
    store.update_one(
        {"_id": f"{root_id}:{operation_id}"},
        {"$setOnInsert": {
            "import_id": root_id, "operation_id": operation_id, "touches": touches,
        }},
        upsert=True,
    )


def graph_touch(brain_id, root_id, operation_id):
    row = ingest_cancellation._graph_touches(brain_id).find_one({"_id": f"{root_id}:{operation_id}"})
    if row is not None:
        return row["touches"]
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    return ((run or {}).get("graph_touches") or {}).get(operation_id)


def graph_touches(brain_id, root_id):
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    ledger = dict((run or {}).get("graph_touches") or {})
    for row in ingest_cancellation._graph_touches(brain_id).find({"import_id": root_id}):
        ledger[row["operation_id"]] = row["touches"]
    return ledger


def record_graph_touch(brain_id, root_id, operation_id, touches):
    """Persist created/reused markers before a graph MERGE is applied."""
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    if not run or ingest_phase(run) not in {"publishing", "publish_partial"}:
        return
    if operation_id in (run.get("graph_touches") or {}):
        return
    _save_graph_touch(
        ingest_cancellation._graph_touches(brain_id), root_id, operation_id, touches
    )


def update_graph_touch(brain_id, root_id, operation_id, touches):
    """Replace recorded markers after the published store value is known."""
    ingest_cancellation._graph_touches(brain_id).update_one(
        {"_id": f"{root_id}:{operation_id}"},
        {"$set": {"touches": touches}},
    )


def move_graph_touches(brain_id, root_id):
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    ledger = (run or {}).get("graph_touches")
    if not ledger:
        return
    store = ingest_cancellation._graph_touches(brain_id)
    for operation_id, touches in ledger.items():
        _save_graph_touch(store, root_id, operation_id, touches)
    ingest_cancellation._change(
        brain_id, root_id,
        lambda current: {"graph_touches": {}} if current.get("graph_touches") == ledger else None,
    )
    log.info("Moved %s graph markers out of ingest run %s", len(ledger), root_id)


def discard_graph_touches(brain_id, root_id):
    ingest_cancellation._graph_touches(brain_id).delete_many({"import_id": root_id})


def rollback_done_ids(brain_id, root_id):
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    if not run:
        return []
    return list(run.get("rollback_done") or [])


def mark_rollback_done(brain_id, root_id, item_ids):
    def transition(run):
        if ingest_phase(run) not in {"publish_partial", "rollback_failed"}:
            return None
        done = list(run.get("rollback_done") or [])
        known = set(done)
        added = False
        for item_id in item_ids:
            if item_id in known:
                continue
            done.append(item_id)
            known.add(item_id)
            added = True
        if not added:
            return None
        return {"rollback_done": done}

    return ingest_cancellation._change(brain_id, root_id, transition)


def set_rollback_reason(brain_id, root_id, reason):
    def transition(run):
        if ingest_phase(run) not in {"publish_partial", "rollback_failed"}:
            return None
        if run.get("rollback_reason") == reason:
            return None
        return {"rollback_reason": reason}

    return ingest_cancellation._change(brain_id, root_id, transition)


def abort_publish_rollback(brain_id, root_id, reason):
    """Fail closed without mutating live data when undo cannot be completed safely."""
    def transition(run):
        if ingest_phase(run) not in {"publish_partial", "rollback_failed"}:
            return None
        if (
            ingest_phase(run) == "rollback_failed"
            and run.get("rollback_reason") == reason
            and run.get("pending_cleanup") is False
        ):
            return None
        return {
            "status": "rollback_failed",
            "pending_cleanup": False,
            "rollback_reason": reason,
        }

    return ingest_cancellation._change(brain_id, root_id, transition)


def record_rollback_failure(brain_id, root_id):
    """Report exhausted cleanup retries without holding the brain gate indefinitely."""
    return record_settlement_failure(brain_id, root_id, "discarding")


def needs_abandoned_cleanup(run):
    return bool(run.get("staged") and run.get("pending_cleanup") is True)


def mark_cleanup_complete(brain_id, root_id):
    return ingest_cancellation._change(
        brain_id, root_id,
        lambda run: {"pending_cleanup": False} if run.get("pending_cleanup") is not False else None,
    )


def complete_discovery(brain_id, root_id, unit_id, token, messages, *, wait_for_sections=False):
    """Atomically register discovered source units and seal the run."""
    messages = [stamp_dispatch(message) for message in messages]

    def transition(run):
        if ingest_phase(run) != "staging" or run.get("sealed"):
            return None
        units = run["units"]
        discovery = units.get(unit_id, {})
        if discovery.get("token") != token or discovery["expires_at"] <= time():
            return None
        children = {
            uuid5(NAMESPACE_URL, f"brainapi:ingest:{root_id}:page:{index}").hex: {
                "state": "pending",
                "ordinal": index,
                "message": message,
            }
            for index, message in enumerate(messages)
        }
        return {"units": children, "sealed": not wait_for_sections, "discovered": len(children)}

    return ingest_cancellation._change(brain_id, root_id, transition)


def is_remote_ocr_run(brain_id, root_id):
    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    return bool(run and run.get("callback_deadline"))


def is_small_remote_ocr(size_bytes):
    return size_bytes is not None and size_bytes <= SMALL_REMOTE_OCR_MAX_BYTES


def remote_ocr_callback_deadline(size_bytes=None):
    return time() + REMOTE_OCR_DEADLINE_SECONDS


def is_soft_ocr_page_failure(error):
    lowered = str(error or "").lower()
    return any(marker in lowered for marker in _SOFT_PAGE_FAILURE_MARKERS)


def has_accepted_ocr_pages(run=None, cached=None):
    cached = cached or {}
    if cached.get("ocr_pages_accepted"):
        return True
    run = run or {}
    if int(run.get("ocr_pages_accepted") or 0) > 0:
        return True
    pages = run.get("ocr_pages") or {}
    return any(state == "accepted" for state in pages.values())


def _mark_remote_ocr_failed(brain_id, task_id, error):
    try:
        from src.workers.tasks.ingestion import set_ingestion_task_status

        return set_ingestion_task_status(
            task_id,
            brain_id,
            "failed",
            stage="failed",
            error=error,
            extra={"remote_ocr_deadline": None},
        )
    except Exception:
        log.exception("Could not record failed ingest status for %s", task_id)
        return None


def _accepted_ocr_count(run, cached):
    run = run or {}
    cached = cached or {}
    accepted, _failed = _ocr_counts(run)
    if accepted:
        return accepted
    value = cached.get("ocr_pages_accepted")
    if value is True:
        return 1
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _should_report_ocr_partial(run, cached):
    run = run or {}
    cached = cached or {}
    if run.get("ocr_partial") or cached.get("ocr_partial"):
        return True
    accepted = _accepted_ocr_count(run, cached)
    failed = int(run.get("ocr_pages_failed") or 0) or sum(
        1 for state in (run.get("ocr_pages") or {}).values() if state == "failed"
    )
    if not failed:
        failed = int(cached.get("ocr_pages_failed") or 0)
    total = run.get("ocr_total_pages") or cached.get("ocr_total_pages")
    deadline = run.get("callback_deadline")
    if deadline is None:
        deadline = cached.get("remote_ocr_deadline")
    closed = bool(run.get("sealed")) or (deadline is not None and deadline <= time())
    if not accepted or not closed:
        return False
    return _ocr_incomplete({**cached, **run, "ocr_total_pages": total}, accepted, failed)


def expire_remote_ocr(brain_id, root_id, *, rejected=False):
    default_error = REMOTE_OCR_REJECTED_ERROR if rejected else REMOTE_OCR_TIMEOUT_ERROR

    def transition(run):
        deadline = run.get("callback_deadline")
        if ingest_phase(run) != "staging" or not deadline:
            return None
        now = time()
        changes = _apply_ocr_close({}, run, now, rejected=rejected)
        if not changes:
            return None
        if changes.get("status") == "failed" and not changes.get("error"):
            changes["error"] = run.get("last_ocr_error") or default_error
        return changes

    return ingest_cancellation._change(brain_id, root_id, transition)


def maybe_finish_remote_ocr(brain_id, root_id, *, rejected=False):
    run = expire_remote_ocr(brain_id, root_id, rejected=rejected)
    if run and run.get("status") == "staging" and run.get("sealed"):
        closed = close_staging(brain_id, root_id)
        return closed or run
    return run


def record_ocr_page_failure(
    brain_id, root_id, error=None, page_index=None, total_pages=None,
):
    """Keep accepted pages. Fail the run only when nothing usable has arrived."""

    def transition(run):
        if ingest_phase(run) != "staging":
            return None
        pages = dict(run.get("ocr_pages") or {})
        key = _ocr_page_key(page_index, pages)
        if pages.get(key) in {"accepted", "failed"}:
            now, changes = _ocr_touch(run, total_pages)
            return _apply_ocr_close(changes, run, now)
        pages[key] = "failed"
        now, changes = _ocr_touch(run, total_pages)
        changes["ocr_pages"] = pages
        accepted, failed = _ocr_counts({**run, "ocr_pages": pages})
        changes["ocr_pages_accepted"] = accepted
        changes["ocr_pages_failed"] = failed
        if error:
            changes["last_ocr_error"] = error
        merged = {**run, **changes}
        if not accepted and not is_soft_ocr_page_failure(error):
            total = merged.get("ocr_total_pages")
            if not total or failed >= int(total):
                changes["status"] = "failed"
                changes["error"] = error or REMOTE_OCR_REJECTED_ERROR
                return changes
        return _apply_ocr_close(changes, run, now)

    run = ingest_cancellation._change(brain_id, root_id, transition)
    if run and run.get("status") == "failed":
        _mark_remote_ocr_failed(
            brain_id, root_id, run.get("error") or error or REMOTE_OCR_REJECTED_ERROR
        )
        return run
    if run:
        _sync_ocr_task_status(brain_id, root_id, run)
    maybe_finish_remote_ocr(brain_id, root_id)
    return ingest_cancellation._runs(brain_id).find_one({"_id": root_id}) or run


def _finish_cached_ocr(cached, status, error, extra=None):
    cached.update(extra or {})
    cached["status"] = status
    cached["stage"] = status
    cached["error"] = error
    cached.pop("remote_ocr_deadline", None)
    return cached


def fail_expired_remote_ocr(brain_id, task_id, cached=None, *, rejected=False):
    cached = dict(cached or {})
    try:
        run = maybe_finish_remote_ocr(brain_id, task_id, rejected=rejected)
    except Exception:
        log.debug("Could not expire remote OCR run %s", task_id, exc_info=True)
        run = None
    status = cached.get("status")
    if status in TERMINAL_TASK_STATUSES:
        return cached
    from src.core.saving.unstaged_ocr import settle_expired

    settled = settle_expired(brain_id, task_id, cached)
    if settled is not None:
        return settled
    if _should_report_ocr_partial(run, cached):
        source = dict(run or cached)
        source["ocr_partial"] = True
        updated = _sync_ocr_task_status(brain_id, task_id, source)
        extra, accepted, failed = _ocr_status_extra(source)
        return updated or _finish_cached_ocr(
            cached,
            "partial_failed",
            _ocr_partial_error(accepted, failed, source.get("ocr_total_pages")),
            extra,
        )
    if (status and status != "queued") or has_accepted_ocr_pages(run, cached):
        return cached
    error = None
    if run and run.get("callback_deadline") and run.get("status") == "failed":
        error = run.get("error") or REMOTE_OCR_TIMEOUT_ERROR
    deadline = cached.get("remote_ocr_deadline")
    if error is None and deadline is not None and deadline <= time():
        error = REMOTE_OCR_TIMEOUT_ERROR
    if error is None and rejected:
        error = REMOTE_OCR_REJECTED_ERROR
    if error is None:
        return cached
    return _mark_remote_ocr_failed(brain_id, task_id, error) or _finish_cached_ocr(
        cached, "failed", error,
    )


def create_batch_run(brain_id, root_id, messages, *, text_batch=False, resolve_mode=None):
    """Persist all batch dispatch intents and seal the run in one write."""
    from src.core.saving.batch_resolve_lock import batch_extract_concurrency

    batch = resolve_mode == "batch"
    if batch and not text_batch:
        raise ValueError("Batch resolution currently accepts only text units")
    units = {}
    for index, message in enumerate(messages):
        unit_id = uuid5(NAMESPACE_URL, f"brainapi:ingest:{root_id}:batch:{index}").hex
        if text_batch and "error" in message:
            unit = {"state": "failed", "error": message["error"]}
        else:
            headers = message.get("headers", {})
            context = headers.get("pipeline_operation")
            if text_batch and context:
                message = {**message, "headers": {**headers, "pipeline_operation": {
                    **context, "task_id": unit_id, "section_id": unit_id,
                }}}
            if batch:
                message = {**message, "kind": "batch_extract_v1"}
            unit = {"state": "pending", "message": stamp_dispatch(message)}
        units[unit_id] = {"ordinal": index, **unit}
    ingest_cancellation._runs(brain_id).update_one(
        {"_id": root_id},
        {"$setOnInsert": {
            "status": "batch_staging" if batch else "staging",
            "staged": True,
            "revision": "",
            "units": units,
            "publication_cursor": 0,
            "sealed": True,
            **({"text_batch": True} if text_batch else {}),
            **({
                "resolve_mode": "batch",
                "resolve_state": "extracting",
                "extract_concurrency": batch_extract_concurrency(),
            } if batch else {}),
        }},
        upsert=True,
    )


def bind_resolved_batch(brain_id, root_id, original_refs, resolved_refs, ledger, usage=None):
    """Atomically switch every unit from an immutable extract to resolved output."""
    def transition(run):
        if (
            ingest_phase(run) != "publishing"
            or run.get("resolve_mode") != "batch"
            or run.get("resolve_state") == "resolved"
            or run.get("publication_cursor") != 0
        ):
            return None
        units = run["units"]
        if {
            uid: unit["output_ref"] for uid, unit in units.items()
            if unit.get("state") == "complete"
        } != original_refs or original_refs.keys() != resolved_refs.keys():
            return None
        return {
            "resolve_state": "resolved",
            "merge_ledger": ledger,
            "resolve_usage": usage or {},
            "units": {
                uid: {
                    **unit, "extract_output_ref": unit["output_ref"],
                    "output_ref": resolved_refs[uid],
                } if uid in resolved_refs else unit
                for uid, unit in units.items()
            },
        }

    return ingest_cancellation._change(brain_id, root_id, transition)
