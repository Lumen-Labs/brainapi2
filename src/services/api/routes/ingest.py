"""
File: /ingest.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Wednesday March 4th 2026 9:35:41 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import asyncio
import inspect
import io
import logging
import os
from time import time
import base64
import json
from uuid import uuid4

import requests
from celery.exceptions import OperationalError
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from redis.exceptions import RedisError
from starlette.responses import JSONResponse
from typing_extensions import Annotated

from src.config import config
from src.services.api.concurrency import run_sync
from src.services.api.routes.ingest_batch import batch_router
from src.services.api.dependencies import get_brain_id
from src.services.api.constants.requests import (
    CrawlSpecRequestBody,
    IngestionRequestBody,
    IngestionStructuredRequestBody,
    IngestionUrlRequestBody,
)
from src.services.api.constants.responses import (
    CrawlSpecDeletedResponse,
    CrawlSpecResponse,
    IngestionAcceptedResponse,
)
from src.core.saving.ingest_groups import InvalidGroupTracking, normalize_group_tracking
from src.services.input.agents import cache_adapter
from src.core.saving.ingest_cancellation import register
from src.workers.tasks.ingestion import ingest_data as ingest_data_task
from src.workers.tasks.ingestion import ingest_file as ingest_file_task
from src.workers.tasks.ingestion import ingest_url as ingest_url_task
from src.workers.tasks.ingestion import (
    ingest_structured_data as ingest_structured_data_task,
)
from src.workers.tasks.ingestion import set_ingestion_task_status
from src.core.saving.ingest_plain_text import (
    decode_plain_text,
    filename_extension,
    is_blank_plain_text,
    uses_plain_text_ingest,
)
from src.core.saving.source_passages import assign_revision_source_key
from src.constants.tasks.ingestion import IngestionTaskArgs
from src.core.saving.ingest_staging import (
    REMOTE_OCR_EMPTY_ERROR,
    REMOTE_OCR_REJECTED_ERROR,
    REMOTE_OCR_SUBMIT_TIMEOUT_ERROR,
    TERMINAL_TASK_STATUSES,
    fail_expired_remote_ocr,
    is_small_remote_ocr,
    remote_ocr_callback_deadline,
)
from src.core.saving import unstaged_ocr
from src.services.api.errors import cache_unavailable

MAX_TASK_RETRIES = 3
RETRY_DELAY_BASE = 0.1
DEFAULT_STAGED_UPLOAD_MAX_BYTES = 12 * 1024 * 1024
DEFAULT_DOCPARSER_TIMEOUT_SECONDS = 20
logger = logging.getLogger(__name__)


def docparser_timeout_seconds():
    raw = os.getenv("DOCPARSER_TIMEOUT_SECONDS")
    if raw is None or not str(raw).strip():
        return DEFAULT_DOCPARSER_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_DOCPARSER_TIMEOUT_SECONDS
    if value <= 0:
        return DEFAULT_DOCPARSER_TIMEOUT_SECONDS
    return value


def staged_upload_max_bytes():
    raw = os.getenv("STAGED_UPLOAD_MAX_BYTES")
    if raw is None or not str(raw).strip():
        return DEFAULT_STAGED_UPLOAD_MAX_BYTES
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning(
            "Invalid STAGED_UPLOAD_MAX_BYTES %r; using %s",
            raw, DEFAULT_STAGED_UPLOAD_MAX_BYTES,
        )
        return DEFAULT_STAGED_UPLOAD_MAX_BYTES
    if value <= 0:
        logger.warning(
            "Non-positive STAGED_UPLOAD_MAX_BYTES %r; using %s",
            raw, DEFAULT_STAGED_UPLOAD_MAX_BYTES,
        )
        return DEFAULT_STAGED_UPLOAD_MAX_BYTES
    return value


async def _read_upload_capped(upload, limit):
    stream = getattr(upload, "file", None)
    if stream is not None:
        try:
            stream.seek(0)
        except Exception:
            pass
    chunks = []
    total = 0
    try:
        while True:
            chunk = await _read_upload_chunk(upload, 1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise HTTPException(413, "File upload is too large")
            chunks.append(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail="Could not finish reading the uploaded file",
        ) from exc
    return b"".join(chunks)


async def _read_upload_chunk(upload, size):
    read = getattr(upload, "read", None)
    if read is not None:
        chunk = read(size)
        if inspect.isawaitable(chunk):
            return await chunk
        return chunk or b""
    stream = getattr(upload, "file", None)
    if stream is None:
        return b""
    return stream.read(size) or b""


def _upload_size(upload, content):
    if content is not None:
        return len(content)
    size = getattr(upload, "size", None)
    if isinstance(size, int) and size >= 0:
        return size
    return None


def _plain_text_payload(brain_id, text, group_key, filename=None, source_id=None):
    meta_keys = {}
    if filename:
        meta_keys["filename"] = filename
    if source_id:
        meta_keys["source_id"] = source_id
    assign_revision_source_key(
        meta_keys,
        text,
        brain_id=brain_id,
        filename=filename,
        source_id=source_id,
    )
    payload = {
        "data": {"data_type": "text", "text_data": text},
        "brain_id": brain_id,
        "meta_keys": meta_keys,
    }
    if group_key:
        payload["group_tracking"] = group_key
    return payload


def _file_accepted(task_id):
    return JSONResponse(
        status_code=202,
        content={"message": "File ingestion accepted", "task_id": task_id},
    )


async def _queue_docling_file(
    brain_id, task, filename, content, context, group_key, source_id=None
):
    content_b64 = base64.b64encode(content).decode("ascii")
    await run_sync(
        lambda: set_ingestion_task_status(
            task, brain_id, "queued", stage="queued", group_tracking=group_key,
        )
    )
    discovery = {"filename": filename, "group_tracking": group_key}
    if source_id:
        discovery["source_id"] = source_id
    if (
        os.getenv("STAGED_INGESTION_ENABLED") == "1"
        and os.getenv("STAGED_ENRICHMENT_ENABLED") == "1"
    ):
        await run_sync(
            lambda: _submit_staged(
                brain_id, task,
                discovery,
                context, kind="file_discovery", discovery=True,
                file_content=content_b64,
            )
        )
        return
    for attempt in range(MAX_TASK_RETRIES):
        try:
            kwargs = {"headers": {"pipeline_operation": context}} if context else {}
            if source_id:
                kwargs["kwargs"] = {"source_id": source_id}
            await run_sync(
                lambda: ingest_file_task.apply_async(
                    args=[content_b64, filename, brain_id, group_key],
                    task_id=task,
                    **kwargs,
                )
            )
            return
        except OperationalError:
            if attempt == MAX_TASK_RETRIES - 1:
                raise HTTPException(status_code=503, detail="Task queue unavailable")
            await asyncio.sleep(RETRY_DELAY_BASE * (attempt + 1))


def _fail_remote_ocr_submit(brain_id, task, error):
    fail_expired_remote_ocr(brain_id, task, rejected=True)
    set_ingestion_task_status(
        task,
        brain_id,
        "failed",
        stage="ocr",
        error=error,
        extra={"remote_ocr_deadline": None},
    )


def _post_remote_ocr(url, files, data, headers, timeout):
    return requests.post(
        url, files=files, data=data, headers=headers, timeout=timeout,
    )


async def _forward_remote_ocr(
    request, brain_id, task, file, filename, content, group_key, source_id=None
):
    app_host = "{}://{}".format(
        request.headers.get("X-Forwarded-Proto") or request.url.scheme,
        request.headers.get("X-Forwarded-Host")
        or request.headers.get("Host")
        or request.base_url.netloc,
    ).rstrip("/")
    if content is None:
        content = file.file.read()
    small = is_small_remote_ocr(_upload_size(file, content))
    deadline = remote_ocr_callback_deadline()
    extra = {"remote_ocr_deadline": deadline}
    if small:
        extra["small_remote_ocr"] = True
    if source_id:
        extra["source_id"] = source_id
    if filename:
        extra["source_filename"] = filename
    await run_sync(
        lambda: set_ingestion_task_status(
            task,
            brain_id,
            "queued",
            stage="queued",
            group_tracking=group_key,
            extra=extra,
        )
    )
    if (
        os.getenv("STAGED_INGESTION_ENABLED") == "1"
        and os.getenv("STAGED_ENRICHMENT_ENABLED") == "1"
    ):
        from src.core.saving import ingest_staging

        await run_sync(
            lambda: ingest_staging.create_run(
                brain_id, task, callback_deadline=deadline, small_remote_ocr=small,
            )
        )
    parser_data = {
        "brain_id": brain_id,
        "webhook_callback": f"{app_host}/ingest/",
        "identifier": task,
    }
    if group_key:
        parser_data["group_tracking"] = group_key
    timeout = docparser_timeout_seconds()
    try:
        response = await asyncio.to_thread(
            _post_remote_ocr,
            f"{config.docparser_endpoint}/ingest",
            {"file": (filename, io.BytesIO(content), file.content_type)},
            parser_data,
            {"Authorization": f"Bearer {config.docparser_token}"},
            timeout,
        )
    except requests.Timeout as exc:
        await run_sync(
            _fail_remote_ocr_submit, brain_id, task, REMOTE_OCR_SUBMIT_TIMEOUT_ERROR
        )
        raise HTTPException(
            status_code=503, detail=REMOTE_OCR_SUBMIT_TIMEOUT_ERROR,
        ) from exc
    except requests.RequestException as exc:
        await run_sync(
            _fail_remote_ocr_submit, brain_id, task, REMOTE_OCR_REJECTED_ERROR
        )
        raise HTTPException(
            status_code=503, detail=REMOTE_OCR_REJECTED_ERROR,
        ) from exc
    if response.status_code != 200:
        await run_sync(
            _fail_remote_ocr_submit, brain_id, task, REMOTE_OCR_REJECTED_ERROR
        )
        raise HTTPException(status_code=503, detail=REMOTE_OCR_REJECTED_ERROR)


async def _queue_text_ingest(
    brain_id, task_id, payload, context, group_tracking=None, extra=None,
    status="queued", stage="queued",
):
    from src.core.saving.effective_dates import with_ingest_reference

    payload = with_ingest_reference(payload)
    await run_sync(
        lambda: set_ingestion_task_status(
            task_id,
            brain_id,
            status,
            stage=stage,
            group_tracking=group_tracking,
            extra=extra,
        )
    )
    if os.getenv("STAGED_INGESTION_ENABLED") == "1" and (
        payload.get("skip_enrichment") or os.getenv("STAGED_ENRICHMENT_ENABLED") == "1"
    ):
        await run_sync(lambda: _submit_staged(brain_id, task_id, payload, context))
        return
    headers = await run_sync(register, brain_id, task_id)
    if context:
        headers["pipeline_operation"] = context
    for attempt in range(MAX_TASK_RETRIES):
        try:
            await run_sync(
                lambda: ingest_data_task.apply_async(
                    args=[payload],
                    task_id=task_id,
                    **({"headers": headers} if headers else {}),
                )
            )
            return
        except OperationalError:
            if attempt == MAX_TASK_RETRIES - 1:
                await run_sync(
                    lambda: set_ingestion_task_status(
                        task_id,
                        brain_id,
                        "failed",
                        stage="queue",
                        error="Task queue unavailable",
                    )
                )
                raise HTTPException(status_code=503, detail="Task queue unavailable")
            await asyncio.sleep(RETRY_DELAY_BASE * (attempt + 1))


def _ocr_callback_text(data):
    payload = getattr(data, "data", None)
    text = getattr(payload, "text_data", None) if payload is not None else None
    if isinstance(text, str):
        return text.strip()
    return ""


def _ocr_callback_failed(data):
    if str(getattr(data, "status", "") or "").lower() == "failed":
        return True
    return not _ocr_callback_text(data)


def _ocr_page_meta(data):
    return getattr(data, "page_index", None), getattr(data, "total_pages", None)


def _read_task_cache(brain_id, task_id):
    raw = cache_adapter.get(f"task:{task_id}", brain_id=brain_id)
    if not raw:
        getter = getattr(cache_adapter, "get_task", None)
        if callable(getter):
            raw = getter(task_id, brain_id=brain_id)
    if not raw:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return None
    return dict(raw)


def _cached_source_fields(brain_id, task_id):
    try:
        return _read_task_cache(brain_id, task_id) or {}
    except RedisError:
        return {}


_OCR_CALLBACK_FIELDS = {"status", "error", "page_index", "total_pages"}


def _ocr_callback_accepted(task_id):
    return JSONResponse(
        status_code=202,
        content={"message": "Ingestion accepted", "task_id": task_id},
    )


def _ingest_task_payload(data):
    return IngestionTaskArgs.model_validate(
        data.model_dump(exclude=_OCR_CALLBACK_FIELDS)
    ).model_dump(mode="json")


def _attach_cached_source_id(payload, cached):
    source_id = str((cached or {}).get("source_id") or "").strip() or None
    filename = str((cached or {}).get("source_filename") or "").strip() or None
    if not source_id:
        return payload
    from src.core.saving.source_passages import assign_revision_source_key

    meta = dict(payload.get("meta_keys") or {})
    meta["source_id"] = source_id
    if filename:
        meta["filename"] = filename
    text = ""
    data = payload.get("data") or {}
    if isinstance(data, dict):
        text = str(data.get("text_data") or "")
    assign_revision_source_key(
        meta,
        text,
        brain_id=payload.get("brain_id"),
        filename=filename,
        source_id=source_id,
    )
    attached = dict(payload)
    attached["meta_keys"] = meta
    return attached


def _accept_remote_ocr_callback(brain_id, task_id, data, context):
    from src.core.saving import ingest_staging

    fail_expired_remote_ocr(brain_id, task_id)
    page_index, total_pages = _ocr_page_meta(data)
    if _ocr_callback_failed(data):
        error = (getattr(data, "error", None) or "").strip() or REMOTE_OCR_EMPTY_ERROR
        ingest_staging.record_ocr_page_failure(
            brain_id, task_id, error, page_index=page_index, total_pages=total_pages,
        )
        return _ocr_callback_accepted(task_id)
    cached = _cached_source_fields(brain_id, task_id)
    _submit_staged(
        brain_id,
        task_id,
        _attach_cached_source_id(_ingest_task_payload(data), cached),
        context,
        existing_ocr=True,
        page_index=page_index,
        total_pages=total_pages,
    )
    return _ocr_callback_accepted(task_id)


def _ocr_callback_error(data):
    return (getattr(data, "error", None) or "").strip() or REMOTE_OCR_EMPTY_ERROR


def _fail_known_task(brain_id, task_id, error, extra=None):
    set_ingestion_task_status(
        task_id,
        brain_id,
        "failed",
        stage="failed",
        error=str(error)[:2000],
        extra=extra,
    )
    return _ocr_callback_accepted(task_id)


async def _dispatch_grouped_ocr(brain_id, task_id, cached, snapshot, extra, context):
    try:
        await run_sync(
            unstaged_ocr.dispatch_snapshot,
            brain_id, task_id, cached, snapshot, context, extra,
        )
    except OperationalError:
        raise HTTPException(status_code=503, detail="Task queue unavailable")
    return _ocr_callback_accepted(task_id)


def _unstaged_ocr_finished(brain_id, task_id, cached):
    return cached.get("status") in TERMINAL_TASK_STATUSES or unstaged_ocr.already_dispatched(
        brain_id, task_id, cached,
    )


async def _accept_unstaged_ocr_callback(brain_id, task_id, data, context):
    try:
        return await _run_unstaged_ocr_callback(brain_id, task_id, data, context)
    except unstaged_ocr.SnapshotUnavailable as exc:
        raise cache_unavailable() from exc


async def _run_unstaged_ocr_callback(brain_id, task_id, data, context):
    cached = await run_sync(_read_task_cache, brain_id, task_id)
    if not cached:
        raise HTTPException(status_code=422, detail="data is required")
    if await run_sync(_unstaged_ocr_finished, brain_id, task_id, cached):
        return _ocr_callback_accepted(task_id)
    page_index, total_pages = _ocr_page_meta(data)
    failed = _ocr_callback_failed(data)
    snapshot, first, _key = await run_sync(
        lambda: unstaged_ocr.record_callback(
            brain_id, task_id, cached,
            page_index=page_index, total_pages=total_pages,
            text=_ocr_callback_text(data), failed=failed,
        )
    )
    extra = unstaged_ocr.task_extra(cached, snapshot, first=first)
    if extra.get("remote_ocr_deadline"):
        cached = {**cached, "remote_ocr_deadline": extra["remote_ocr_deadline"]}
    await run_sync(fail_expired_remote_ocr, brain_id, task_id, cached)
    cached = await run_sync(_read_task_cache, brain_id, task_id) or cached
    snapshot = await run_sync(unstaged_ocr.load_pages, brain_id, task_id, cached)
    if await run_sync(_unstaged_ocr_finished, brain_id, task_id, cached):
        return _ocr_callback_accepted(task_id)
    if snapshot.complete and snapshot.pages:
        return await _dispatch_grouped_ocr(brain_id, task_id, cached, snapshot, extra, context)
    if failed and not snapshot.pages and (page_index is None or snapshot.complete):
        return await run_sync(
            lambda: _fail_known_task(
                brain_id, task_id, _ocr_callback_error(data), extra
            )
        )
    await run_sync(
        lambda: set_ingestion_task_status(
            task_id, brain_id, "started", stage="processing", extra=extra,
        )
    )
    return _ocr_callback_accepted(task_id)


def _accept_known_failed_callback(brain_id, task_id, data=None):
    cached = _read_task_cache(brain_id, task_id)
    if not cached:
        raise HTTPException(status_code=422, detail="data is required")
    if cached.get("status") in TERMINAL_TASK_STATUSES:
        return _ocr_callback_accepted(task_id)
    if cached.get("ocr_pages_accepted") or cached.get("ocr_page_texts"):
        return _ocr_callback_accepted(task_id)
    return _fail_known_task(brain_id, task_id, _ocr_callback_error(data) if data else "Ingestion failed")


async def _maybe_parser_callback(data, brain_id, task_id, context, flow_task_identifier):
    if not flow_task_identifier:
        return None
    if os.getenv("STAGED_INGESTION_ENABLED") == "1":
        from src.core.saving import ingest_staging

        if ingest_staging.is_remote_ocr_run(brain_id, task_id):
            return await run_sync(
                _accept_remote_ocr_callback, brain_id, task_id, data, context
            )
    failed = str(getattr(data, "status", "") or "").lower() == "failed" or data.data is None
    page_index, total_pages = _ocr_page_meta(data)
    grouped = page_index is not None or total_pages is not None
    if failed and not grouped:
        return await run_sync(_accept_known_failed_callback, brain_id, task_id, data)
    if grouped:
        return await _accept_unstaged_ocr_callback(brain_id, task_id, data, context)
    return None


async def _try_spreadsheet_import(file, brain_id, task, group_key):
    try:
        from src.services.api.routes.spreadsheets import try_import_file
    except ImportError:
        return None
    workbook = await try_import_file(file, brain_id, workbook_id=task)
    if workbook is None:
        return None
    try:
        counts = {
            "sheets": len(workbook.get("sheets") or ()),
            "cells": workbook.get("cells"),
            "workbook": workbook.get("id"),
        }
        if workbook.get("deduplicated"):
            counts["deduplicated"] = True
        await run_sync(
            lambda: set_ingestion_task_status(
                task, brain_id, "completed", stage="completed",
                counts=counts, group_tracking=group_key, cost=workbook.get("cost"),
            )
        )
    except Exception:
        logger.exception("Workbook import status write failed for task %s", task)
    return JSONResponse(
        status_code=202,
        content={"message": "Workbook imported", "task_id": task},
    )


ingest_router = APIRouter(prefix="/ingest", tags=["ingest"])
ingest_router.include_router(batch_router)


def _staged_ocr_unit(staging, brain_id, task_id, message, page_index, total_pages):
    registered = staging.register_ocr_callback(
        brain_id, task_id, message,
        page_index=page_index, total_pages=total_pages,
    )
    if registered is None:
        raise HTTPException(409, "This OCR import no longer accepts data")
    unit_id, created = registered
    return unit_id if created else None


def _staged_file_unit(staging, brain_id, task_id, message, payload, file_content):
    from src.core.saving.ingest_staged_input import save_file

    staging.create_run(brain_id, task_id, upload_deadline=time() + 3600)
    parts = save_file(brain_id, task_id, file_content)
    message["payload"] = {**payload, "content_b64": "", "content_parts": parts}
    unit_id = staging.register_unit(brain_id, task_id, "discovery", message)
    if unit_id is None:
        raise HTTPException(503, "Staged file input could not be accepted")
    return unit_id


def _submit_staged(
    brain_id, task_id, payload, context, *, kind="source", discovery=False,
    file_content=None, existing_ocr=False, page_index=None, total_pages=None,
):
    from src.core.saving import ingest_staging
    from src.core.saving.ingest_worker import dispatch_staged_source

    message = {"kind": kind, "payload": payload}
    if context:
        message["headers"] = {"pipeline_operation": context}
    if existing_ocr:
        unit_id = _staged_ocr_unit(
            ingest_staging, brain_id, task_id, message, page_index, total_pages,
        )
        if unit_id is None:
            return
    elif file_content is None:
        unit_id = ingest_staging.create_run(
            brain_id, task_id, message=message, discovery=discovery,
        )
    else:
        unit_id = _staged_file_unit(
            ingest_staging, brain_id, task_id, message, payload, file_content,
        )
    try:
        dispatch_staged_source(brain_id, task_id, unit_id)
    except OperationalError:
        logger.warning("Staged ingestion %s will be dispatched by reconciliation", task_id)


@ingest_router.post(
    path="/", status_code=202, response_model=IngestionAcceptedResponse
)
async def ingest_data(
    data: IngestionRequestBody,
    request: Request,
    brain_id: str = Depends(get_brain_id),
):
    """
    Accept data for asynchronous ingestion.
    """
    data.brain_id = brain_id
    print("[Ingest] received task for brain: ", brain_id)

    flow_task_identifier = request.headers.get("Task-Identifier")
    task_id = flow_task_identifier or str(uuid4())
    from src.core.saving.ingest_manifest import pipeline_context
    context = pipeline_context(request, brain_id, task_id)

    try:
        if data.revision_override:
            from src.core.saving.effective_dates import enabled

            if not enabled():
                raise HTTPException(409, "Effective-date revisions are not enabled")
            meta = {key.lower(): value for key, value in (data.meta_keys or {}).items()}
            source_id = meta.get("source_id")
            if not isinstance(source_id, str) or not source_id.strip():
                raise HTTPException(422, "revision_override requires meta_keys.source_id")
        handled = await _maybe_parser_callback(
            data, brain_id, task_id, context, flow_task_identifier,
        )
        if handled is not None:
            return handled
        if str(getattr(data, "status", "") or "").lower() == "failed" or data.data is None:
            raise HTTPException(status_code=422, detail="data is required")
        return await _queue_ingest_payload(data, brain_id, task_id, context, flow_task_identifier)
    except RedisError as exc:
        raise cache_unavailable() from exc


async def _queue_ingest_payload(data, brain_id, task_id, context, flow_task_identifier):
    extra = {"ocr_pages_accepted": True} if flow_task_identifier else None
    await run_sync(
        lambda: set_ingestion_task_status(
            task_id,
            data.brain_id,
            "queued",
            stage="queued",
            group_tracking=data.group_tracking,
            extra=extra,
        )
    )
    from src.core.saving.effective_dates import with_ingest_reference

    payload = with_ingest_reference(_ingest_task_payload(data))
    if flow_task_identifier:
        payload = _attach_cached_source_id(
            payload, _cached_source_fields(brain_id, task_id)
        )

    if os.getenv("STAGED_INGESTION_ENABLED") == "1" and (
        data.skip_enrichment or os.getenv("STAGED_ENRICHMENT_ENABLED") == "1"
    ):
        await run_sync(lambda: _submit_staged(brain_id, task_id, payload, context))
        return JSONResponse(
            status_code=202,
            content={"message": "Ingestion accepted", "task_id": task_id},
        )

    headers = await run_sync(register, brain_id, task_id)
    if context:
        headers["pipeline_operation"] = context

    for attempt in range(MAX_TASK_RETRIES):
        try:
            await run_sync(
                lambda: ingest_data_task.apply_async(
                    args=[payload],
                    task_id=task_id,
                    **({"headers": headers} if headers else {}),
                )
            )
            break
        except OperationalError:
            if attempt == MAX_TASK_RETRIES - 1:
                await run_sync(
                    lambda: set_ingestion_task_status(
                        task_id,
                        data.brain_id,
                        "failed",
                        stage="queue",
                        error="Task queue unavailable",
                    )
                )
                raise HTTPException(status_code=503, detail="Task queue unavailable")
            await asyncio.sleep(RETRY_DELAY_BASE * (attempt + 1))

    return JSONResponse(
        status_code=202,
        content={"message": "Ingestion accepted", "task_id": task_id},
    )


@ingest_router.post(
    path="/structured", status_code=202, response_model=IngestionAcceptedResponse
)
async def ingest_structured_data(
    data: IngestionStructuredRequestBody,
    request: Request,
    brain_id: str = Depends(get_brain_id),
):
    """
    Accept structured data for asynchronous ingestion.
    """
    data.brain_id = brain_id
    print("[IngestStructured] received task for brain: ", brain_id)
    task_id = str(uuid4())
    from src.core.saving.ingest_manifest import pipeline_context
    context = pipeline_context(request, brain_id, task_id)
    await run_sync(
        lambda: set_ingestion_task_status(
            task_id,
            data.brain_id,
            "queued",
            stage="queued",
            group_tracking=data.group_tracking,
        )
    )

    if os.getenv("STAGED_INGESTION_ENABLED") == "1" and os.getenv("STAGED_ENRICHMENT_ENABLED") == "1":
        await run_sync(
            lambda: _submit_staged(
                brain_id, task_id, data.model_dump(mode="json"), context, kind="structured"
            )
        )
        return JSONResponse(
            status_code=202,
            content={"message": "Structured ingestion accepted", "task_id": task_id},
        )

    headers = await run_sync(register, brain_id, task_id)
    if context:
        headers["pipeline_operation"] = context

    from src.core.saving.effective_dates import with_ingest_reference

    payload = with_ingest_reference(data.model_dump())
    for attempt in range(MAX_TASK_RETRIES):
        try:
            await run_sync(
                lambda: ingest_structured_data_task.apply_async(
                    args=[payload],
                    task_id=task_id,
                    **({"headers": headers} if headers else {}),
                )
            )
            break
        except OperationalError:
            if attempt == MAX_TASK_RETRIES - 1:
                await run_sync(
                    lambda: set_ingestion_task_status(
                        task_id,
                        data.brain_id,
                        "failed",
                        stage="queue",
                        error="Task queue unavailable",
                    )
                )
                raise HTTPException(status_code=503, detail="Task queue unavailable")
            await asyncio.sleep(RETRY_DELAY_BASE * (attempt + 1))

    return JSONResponse(
        status_code=202,
        content={"message": "Structured ingestion accepted", "task_id": task_id},
    )


@ingest_router.post("/structured/batch", status_code=202, response_model=IngestionAcceptedResponse)
async def ingest_structured_batch(
    batches: list[IngestionStructuredRequestBody],
    request: Request,
    brain_id: str = Depends(get_brain_id),
):
    if os.getenv("STAGED_INGESTION_ENABLED") != "1" or os.getenv("STAGED_ENRICHMENT_ENABLED") != "1":
        raise HTTPException(404, "Staged structured batches are unavailable")
    if not batches or len(batches) > 100:
        raise HTTPException(422, "Provide between 1 and 100 structured batches")
    if len(await request.body()) > staged_upload_max_bytes():
        raise HTTPException(413, "Staged structured batch is too large")
    from src.core.saving.ingest_staging import create_batch_run
    from src.core.saving.ingest_manifest import pipeline_context

    task_id = str(uuid4())
    context = pipeline_context(request, brain_id, task_id)
    messages = []
    for batch in batches:
        batch.brain_id = brain_id
        message = {"kind": "structured", "payload": batch.model_dump(mode="json")}
        if context:
            message["headers"] = {"pipeline_operation": context}
        messages.append(message)
    await run_sync(
        lambda: set_ingestion_task_status(task_id, brain_id, "queued", stage="queued")
    )
    await run_sync(create_batch_run, brain_id, task_id, messages)
    return {"message": "Structured ingestion accepted", "task_id": task_id}


@ingest_router.post(
    path="/url", status_code=202, response_model=IngestionAcceptedResponse
)
async def ingest_url(
    data: IngestionUrlRequestBody,
    request: Request,
    brain_id: str = Depends(get_brain_id),
):
    """
    Accept a public https URL for asynchronous crawl-and-ingest.
    """
    if not config.crawler_is_configured:
        raise HTTPException(status_code=503, detail="URL crawler is not configured")

    if data.progressive:
        from src.core.saving.ingest_manifest import pipeline_context
        if not pipeline_context(request, brain_id, "accept") :
            raise HTTPException(403, "Platform settlement required")
        if os.getenv("PROGRESSIVE_INGESTION_ENABLED") != "1":
            raise HTTPException(409, "Progressive ingestion is not enabled")
    payload = data.model_dump()
    payload["brain_id"] = brain_id
    task_id = str(uuid4())
    from src.core.saving.ingest_manifest import pipeline_context
    context = pipeline_context(request, brain_id, task_id)
    if context:
        payload["pipeline_configuration"] = context["configuration"]
    await run_sync(
        lambda: set_ingestion_task_status(
            task_id,
            brain_id,
            "queued",
            stage="queued",
            group_tracking=data.group_tracking,
        )
    )

    if os.getenv("STAGED_INGESTION_ENABLED") == "1" and (
        payload.get("skip_enrichment") or os.getenv("STAGED_ENRICHMENT_ENABLED") == "1"
    ):
        await run_sync(
            lambda: _submit_staged(
                brain_id, task_id, payload, context, kind="url_discovery", discovery=True
            )
        )
        return JSONResponse(
            status_code=202,
            content={"message": "URL ingestion accepted", "task_id": task_id},
        )

    for attempt in range(MAX_TASK_RETRIES):
        try:
            await run_sync(
                lambda: ingest_url_task.apply_async(
                    args=[payload],
                    task_id=task_id,
                    **({"headers":{"pipeline_operation":context}} if context else {}),
                )
            )
            break
        except OperationalError:
            if attempt == MAX_TASK_RETRIES - 1:
                await run_sync(
                    lambda: set_ingestion_task_status(
                        task_id,
                        brain_id,
                        "failed",
                        stage="queue",
                        error="Task queue unavailable",
                    )
                )
                raise HTTPException(status_code=503, detail="Task queue unavailable")
            await asyncio.sleep(RETRY_DELAY_BASE * (attempt + 1))

    return JSONResponse(
        status_code=202,
        content={"message": "URL ingestion accepted", "task_id": task_id},
    )


@ingest_router.put(path="/crawl-spec", response_model=CrawlSpecResponse)
async def put_crawl_spec(
    data: CrawlSpecRequestBody,
    brain_id: str = Depends(get_brain_id),
):
    """Store the agreed help-center re-crawl spec for this brain."""
    from src.services.api.controllers.crawl_spec import put_crawl_spec as put_controller

    return await put_controller(brain_id, data)


@ingest_router.get(path="/crawl-spec", response_model=CrawlSpecResponse)
async def get_crawl_spec(brain_id: str = Depends(get_brain_id)):
    """Return the stored help-center re-crawl spec for this brain."""
    from src.services.api.controllers.crawl_spec import get_crawl_spec as get_controller

    return await get_controller(brain_id)


@ingest_router.delete(path="/crawl-spec", response_model=CrawlSpecDeletedResponse)
async def delete_crawl_spec(brain_id: str = Depends(get_brain_id)):
    """Remove the stored help-center re-crawl spec for this brain."""
    from src.services.api.controllers.crawl_spec import (
        delete_crawl_spec as delete_controller,
    )

    return await delete_controller(brain_id)


@ingest_router.post(
    path="/crawl-spec/run",
    status_code=202,
    response_model=IngestionAcceptedResponse,
)
async def run_crawl_spec(brain_id: str = Depends(get_brain_id)):
    """Queue one scheduled help-center re-crawl for this brain now."""
    from src.services.api.controllers.crawl_spec import run_crawl_spec as run_controller

    return await run_controller(brain_id)


@ingest_router.post(
    path="/file", status_code=202, response_model=IngestionAcceptedResponse
)
async def ingest_file(
    request: Request,
    file: Annotated[UploadFile, File()],
    brain_id: str = Depends(get_brain_id),
    group_tracking: Annotated[str | None, Form()] = None,
    source_id: Annotated[str | None, Form()] = None,
):
    """
    Ingest a file into the processing pipeline and save to the memory.
    """
    print("[IngestFile] received task for brain: ", brain_id)

    task = str(uuid4())
    from src.core.saving.ingest_manifest import pipeline_context
    context = pipeline_context(request, brain_id, task)
    raw_group = group_tracking or request.query_params.get("group_tracking")
    try:
        group_key = normalize_group_tracking(raw_group, strict=True)
    except InvalidGroupTracking as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    raw_source = source_id or request.query_params.get("source_id")
    source_key_id = str(raw_source).strip() if raw_source else None

    imported = await _try_spreadsheet_import(file, brain_id, task, group_key)
    if imported is not None:
        return imported
    try:
        await _dispatch_file_ingest(
            request, file, brain_id, task, context, group_key, source_key_id
        )
    except RedisError as exc:
        raise cache_unavailable() from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail="File ingestion failed") from exc
    return _file_accepted(task)


async def _dispatch_file_ingest(
    request, file, brain_id, task, context, group_key, source_id=None
):
    filename = file.filename or "file"
    staged_file = (
        os.getenv("STAGED_INGESTION_ENABLED") == "1"
        and os.getenv("STAGED_ENRICHMENT_ENABLED") == "1"
    )
    plain_text = uses_plain_text_ingest(brain_id, filename, file.content_type)
    content = None
    if staged_file or plain_text or not filename_extension(filename):
        content = await _read_upload_capped(file, staged_upload_max_bytes())
    if content is not None:
        plain_text = uses_plain_text_ingest(
            brain_id, filename, file.content_type, content,
        )
    if plain_text:
        text = decode_plain_text(content or b"")
        if is_blank_plain_text(filename, text):
            raise HTTPException(status_code=422, detail="Text file is empty")
        await _queue_text_ingest(
            brain_id,
            task,
            _plain_text_payload(
                brain_id, text, group_key, filename=filename, source_id=source_id
            ),
            context,
            group_key,
        )
        return
    if config.ocr_mode == "docling":
        payload = file.file.read() if content is None else content
        await _queue_docling_file(
            brain_id, task, filename, payload, context, group_key, source_id,
        )
        return
    await _forward_remote_ocr(
        request, brain_id, task, file, filename, content, group_key, source_id,
    )
