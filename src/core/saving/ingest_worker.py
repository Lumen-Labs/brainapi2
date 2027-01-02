"""Execute one staged ingestion unit under a renewable claim."""

from threading import Event, Thread

from celery.exceptions import Ignore

from src.core.saving import ingest_staging
from src.core.saving.ingest_staged_output import commit_output
from src.core.saving.ingest_batch import ingest_phase
from src.core.saving.ingest_task_errors import (
    format_task_error,
    log_task_failure,
    record_task_failure,
)
from src.core.saving.ingest_write_buffer import capture_writes


def _record_unit_exception(brain_id, root_id, unit_id, attempt, exc, stage):
    error = format_task_error(exc)
    run = ingest_staging.record_unit_failure(
        brain_id, root_id, unit_id, attempt, error=error, stage=stage,
    )
    if run and ingest_phase(run) in {"failed", "discarding"}:
        record_task_failure(root_id, brain_id, exc, stage=stage)
    else:
        log_task_failure(root_id, stage, exc)


def execute_staged_unit(
    brain_id, root_id, unit_id, process, *, discovery=False, wait_for_sections=False,
):
    attempt = ingest_staging.claim_unit(brain_id, root_id, unit_id)
    if attempt is None:
        return False
    from src.core.saving.batch_resolve_lock import extract_checkpoint

    def valid_claim():
        extract_checkpoint()
        return ingest_staging.renew_claim(brain_id, root_id, unit_id, attempt)

    stop = Event()

    def renew():
        while not stop.wait(ingest_staging.CLAIM_SECONDS / 3):
            if not ingest_staging.renew_claim(brain_id, root_id, unit_id, attempt):
                return

    heartbeat = Thread(target=renew, daemon=True)
    heartbeat.start()
    try:
        try:
            with capture_writes(
                brain_id,
                valid_claim,
            ) as operations:
                result = process()
            if discovery and (operations or (not result and not wait_for_sections)):
                raise ValueError("Discovery must produce source units without staging mutations")
        except Ignore:
            return False
        except Exception as exc:
            _record_unit_exception(brain_id, root_id, unit_id, attempt, exc, "extract")
            raise
        if not valid_claim():
            return False
        if discovery:
            return ingest_staging.complete_discovery(
                brain_id, root_id, unit_id, attempt, result, wait_for_sections=wait_for_sections,
            )
        try:
            if isinstance(result, str) and result in {"skipped_stale", "skipped_ambiguous"}:
                return commit_output(
                    brain_id, root_id, unit_id, attempt, operations, revision_status=result,
                )
            return commit_output(brain_id, root_id, unit_id, attempt, operations)
        except Exception as exc:
            _record_unit_exception(brain_id, root_id, unit_id, attempt, exc, "save")
            raise
    finally:
        stop.set()
        heartbeat.join()


def dispatch_staged_source(brain_id, root_id, unit_id, _message=None):
    """Send a registered source unit. Recovery can repeat the same dispatch."""
    from src.workers.app import ingestion_app

    message = ingest_staging.reserve_dispatch(brain_id, root_id, unit_id)
    if message is None:
        return
    headers = {**message.get("headers", {}), "staged_ingestion_root": root_id}
    ingestion_app.send_task(
        "src.core.saving.ingest_worker.ingest_staged_reference",
        kwargs={
            "brain_id": brain_id,
            "root_id": root_id,
            "unit_id": unit_id,
        },
        task_id=unit_id,
        headers=headers,
    )


def _load_staged_message(brain_id, root_id, unit_id):
    from src.core.saving import ingest_cancellation

    run = ingest_cancellation._runs(brain_id).find_one({"_id": root_id})
    unit = ((run or {}).get("units") or {}).get(unit_id) or {}
    message = unit.get("message")
    if not message:
        raise LookupError("Staged ingestion payload reference was not found")
    return message


def _eager_result(eager):
    if eager.failed():
        result = eager.result
        if isinstance(result, BaseException):
            raise result
        raise RuntimeError(result)
    if eager.successful():
        return eager.result
    return None


def ingest_staged_reference(brain_id, root_id, unit_id):
    from src.workers.tasks.ingestion import (
        ingest_data,
        ingest_file,
        ingest_structured_data,
        ingest_url,
    )

    message = _load_staged_message(brain_id, root_id, unit_id)
    payload = {**message["payload"], "brain_id": brain_id}
    headers = {**message.get("headers", {}), "staged_ingestion_root": root_id}
    if message.get("kind") == "batch_extract_v1":
        from src.core.saving.batch_resolve_lock import BATCH_EXTRACT_QUEUE, batch_enabled
        from src.workers.tasks.ingestion import ingest_batch_extract

        if batch_enabled():
            ingest_batch_extract.apply_async(
                args=[payload], task_id=unit_id, headers=headers, queue=BATCH_EXTRACT_QUEUE,
            )
        return
    if message.get("kind") == "file_discovery":
        return _eager_result(
            ingest_file.apply(kwargs=payload, task_id=unit_id, headers=headers)
        )
    task = {
        "source": ingest_data,
        "structured": ingest_structured_data,
        "url_discovery": ingest_url,
    }[message.get("kind", "source")]
    return _eager_result(task.apply(args=[payload], task_id=unit_id, headers=headers))
