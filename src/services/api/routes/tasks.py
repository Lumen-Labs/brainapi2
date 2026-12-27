"""
File: /tasks.py
Created Date: Saturday December 13th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Saturday December 13th 2025
Modified By: the developer formerly known as Christian Nonis at <alch.infoemail@gmail.com>
-----
"""

import json
from typing import Literal

from pydantic import BaseModel
from redis.exceptions import RedisError
from src.core.saving import ingest_cancellation
from src.core.saving import ingest_staging
from src.core.saving import unstaged_ocr
from src.services.api.errors import cache_unavailable
from src.utils.logging import log
from fastapi import APIRouter, Depends, HTTPException, Request, Query
from starlette.concurrency import run_in_threadpool
from src.services.api.dependencies import get_brain_id
from src.services.kg_agent.main import cache_adapter
from src.services.api.constants.responses import (
    IngestionActivityResponse,
    PurgeIngestionResponse,
    TaskListResponse,
    TaskStateResponse,
)

tasks_router = APIRouter(prefix="/tasks", tags=["tasks"])


# Redis and the durable task store are synchronous. FastAPI dispatches
# regular functions to its worker pool, keeping the event loop available
# to serve retrievals and health checks while a large import is polled.
@tasks_router.get("/", response_model=TaskListResponse)
def get_tasks(brain_id: str = Depends(get_brain_id)):
    try:
        task_keys = cache_adapter.get_task_keys(brain_id)
        results = []
        for task_key in task_keys:
            task_id = task_key.split(":")[-1]
            str_result = cache_adapter.get_task(task_id, brain_id=brain_id)
            if str_result is None:
                continue
            result = _parse_task_cache(str_result)
            results.append(
                {
                    **_polled_task_state(brain_id, task_id, result),
                    "id": task_id,
                }
            )
        return {"tasks": results}
    except RedisError as e:
        log(f"Error in get_tasks: {type(e).__name__}: {str(e)}")
        raise cache_unavailable() from e
    except Exception as e:
        log(f"Error in get_tasks: {type(e).__name__}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve tasks",
        ) from e


@tasks_router.get("/{task_id}", response_model=TaskStateResponse)
def get_task(task_id: str, brain_id: str = Depends(get_brain_id)):
    """
    Get the result of a task by its ID.
    """
    try:
        str_result = cache_adapter.get_task(task_id, brain_id=brain_id)
        result = _parse_task_cache(str_result)
        if result is None:
            durable = _polled_task_state(brain_id, task_id, {})
            if not durable:
                raise HTTPException(status_code=404, detail="Task not found")
            return {**durable, "task_id": task_id}
        return {
            **_polled_task_state(brain_id, task_id, result),
            "task_id": task_id,
        }
    except HTTPException:
        raise
    except RedisError as e:
        log(f"Error in get_task: {type(e).__name__}: {str(e)}")
        raise cache_unavailable() from e
    except Exception as e:
        log(f"Error in get_task: {type(e).__name__}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve task",
        ) from e


class PurgeIngestionRequest(BaseModel):
    digest: str | None = None
    source_key: str | None = None


@tasks_router.post("/{task_id}/purge", response_model=PurgeIngestionResponse)
async def purge_ingestion(
    task_id: str,
    body: PurgeIngestionRequest,
    brain_id: str = Depends(get_brain_id),
):
    from src.core.saving.ingest_effects import (
        DigestMismatch,
        PurgeNotFound,
        PurgeUnsafe,
        purge_task,
    )

    try:
        return purge_task(
            brain_id,
            task_id,
            digest=body.digest,
            source_key=body.source_key,
        )
    except PurgeNotFound as exc:
        raise HTTPException(404, "This import has no recorded additions") from exc
    except PurgeUnsafe as exc:
        raise HTTPException(409, exc.preview or str(exc)) from exc
    except DigestMismatch as exc:
        raise HTTPException(409, "This import changed since it was previewed. Preview it again.") from exc


class CancelIngestionRequest(BaseModel):
    mode: Literal["keep_saved", "rollback"]


class CancelIngestionResponse(BaseModel):
    task_id: str
    mode: Literal["keep_saved", "rollback"]
    status: Literal["cancelling", "cancelled", "rollback_failed"]


@tasks_router.post("/{task_id}/cancel", status_code=202, response_model=CancelIngestionResponse)
async def cancel_ingestion(
    task_id: str,
    body: CancelIngestionRequest,
    brain_id: str = Depends(get_brain_id),
):
    if not ingest_cancellation.task_control_enabled():
        raise HTTPException(404, "Cancellable ingestion not found")
    try:
        run = ingest_cancellation.request_cancellation(brain_id, task_id, body.mode)
    except ingest_cancellation.CancellationConflict as exc:
        raise HTTPException(409, "Cancellation mode is unavailable for this ingestion") from exc
    if run is None:
        raise HTTPException(404, "Cancellable ingestion not found")
    return {"task_id": task_id, "mode": run["mode"], "status": ingest_cancellation.cancellation_status(run)}


@tasks_router.get("/{task_id}/activity", response_model=IngestionActivityResponse)
def get_activity(task_id: str, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100), brain_id: str = Depends(get_brain_id)):
    from src.core.saving.ingest_manifest import manifest_snapshot
    result = manifest_snapshot(brain_id, task_id, offset, limit)
    if result is None:
        raise HTTPException(404, "Activity is not ready")
    return result


@tasks_router.post("/{task_id}/control", include_in_schema=False)
async def control_import(task_id: str, request: Request, brain_id: str = Depends(get_brain_id)):
    return await run_in_threadpool(_control_import, brain_id, task_id, await request.json())


def _control_import(brain_id: str, task_id: str, body: dict):
    from src.core.saving.ingest_manifest import verify_control, manifest_snapshot, dispatch_sections, retry_sections

    action = body.get("action", "snapshot")
    if not verify_control(brain_id, task_id, action, body.get("token")):
        raise HTTPException(403, "Platform control required")
    ids = body.get("section_ids") or []
    if not isinstance(ids, list) or len(ids) > 100 or any(not isinstance(v, str) for v in ids):
        raise HTTPException(422, "Invalid section ids")
    if action == "dispatch":
        dispatch_sections(brain_id, task_id, ids, body.get("routing"))
    elif action == "retry":
        retry_sections(brain_id, task_id, ids)
    elif action == "undo":
        from src.core.saving.sync_undo import UndoUnavailable, request_undo

        try:
            request_undo(brain_id, task_id)
        except UndoUnavailable as exc:
            raise HTTPException(409, str(exc)) from exc
    elif action != "snapshot":
        raise HTTPException(422, "Unknown control action")
    result = manifest_snapshot(brain_id, task_id, max(0, int(body.get("offset", 0))), 100, internal=True)
    if result is None:
        raise HTTPException(404, "Activity is not ready")

    return result


def _parse_task_cache(str_result):
    if str_result is None:
        return None
    if isinstance(str_result, bytes):
        str_result = str_result.decode("utf-8")
    if isinstance(str_result, str):
        return json.loads(str_result)
    return dict(str_result)


def _polled_task_state(brain_id, task_id, result):
    refreshed = ingest_staging.fail_expired_remote_ocr(brain_id, task_id, result)
    payload = refreshed or result or {}
    if payload:
        payload = {
            **customer_task(payload, brain_id),
            "status": payload.get("status", "unknown"),
        }
    return ingest_cancellation.public_state(brain_id, task_id, payload)


def customer_task(result, brain_id=None):
    if brain_id and (result.get("counts") or {}).get("manifest_version"):
        from src.core.saving.ingest_manifest import manifest_snapshot
        snapshot = manifest_snapshot(brain_id,result.get("task_id"),limit=1)
        if snapshot:
            result = {**result,"status":snapshot["status"],"stage":snapshot["stage"],"progress":snapshot["progress"]}
    # Task responses are also accessible through normal BrainPATs.
    hidden = {"usage", "usage_events", "provider", "model", *unstaged_ocr.INTERNAL_TASK_KEYS}
    def scrub(value):
        if isinstance(value,dict):
            return {key:scrub(item) for key,item in value.items() if not any(term in key.lower() for term in ("token", "cost", "configuration", "routing")) and key not in hidden}
        if isinstance(value,list):
            return [scrub(item) for item in value]
        return value
    return scrub(result)


@tasks_router.post("/{task_id}/usage", include_in_schema=False)
async def task_usage(task_id: str, request: Request, brain_id: str = Depends(get_brain_id)):
    return await run_in_threadpool(_task_usage, brain_id, task_id, await request.json())


def _task_usage(brain_id: str, task_id: str, body: dict):
    from src.core.saving.ingest_manifest import verify_control
    from src.core.saving.pipeline_store import acknowledge_usage, collection

    if not verify_control(brain_id, task_id, "usage", body.get("token")):
        raise HTTPException(403, "Platform administration required")
    # Validate the legacy offset, but always read from the first unexported event.
    int(body.get("offset", 0))
    events = collection(brain_id, "pipeline_usage_events")
    ack_ids = body.get("ack_ids")
    if ack_ids is not None:
        if not isinstance(ack_ids, list) or len(ack_ids) > 100 or any(not isinstance(v, str) for v in ack_ids):
            raise HTTPException(422, "Invalid acknowledgement")
        acknowledge_usage(events, task_id, ack_ids)
    rows = list(events.find({"operation_id": task_id, "exported": {"$ne": True}}).sort("_id", 1).limit(100))
    return {
        "events": [{"id": str(row.pop("_id")), **row} for row in rows],
        "next_offset": 0 if len(rows) == 100 else None,
    }
