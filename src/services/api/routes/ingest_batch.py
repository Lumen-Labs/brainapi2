"""Bounded text imports: one durable staged run per accepted batch."""

import json
import os
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from src.core.saving.batch_resolve_lock import (
    BATCH_RESOLVE_MAX_CHARS,
    BATCH_RESOLVE_MAX_UNITS,
    batch_enabled,
)
from src.core.saving.ingest_manifest import pipeline_context
from src.core.saving.ingest_staging import create_batch_run
from src.services.api.constants.responses import IngestionAcceptedResponse
from src.services.api.dependencies import get_brain_id

batch_router = APIRouter()
MAX_DOCUMENTS = 64
MAX_BODY_BYTES = 1024 * 1024
MAX_TEXT_BYTES = 256 * 1024


class TextDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1)
    source_timestamp: str | None = Field(default=None, max_length=64)


class BatchEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    documents: list[object] = Field(min_length=1, max_length=MAX_DOCUMENTS)
    skip_enrichment: bool = False
    resolve_mode: Literal["batch", "legacy"] | None = None


def _request_schema():
    schema = BatchEnvelope.model_json_schema()
    schema["properties"]["documents"]["items"] = TextDocument.model_json_schema()
    return {
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": schema}},
        }
    }


async def _read_envelope(request, limit):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, f"Batch exceeds {limit} request bytes")
        body.extend(chunk)
    try:
        return BatchEnvelope.model_validate(json.loads(body))
    except (ValueError, RecursionError):
        raise HTTPException(
            422, f"Provide 1 to {MAX_DOCUMENTS} documents in a JSON batch"
        ) from None


def _messages(envelope, context, brain_id):
    from src.core.saving.validity import parse_instant

    seen = set()
    for raw in envelope.documents:
        try:
            doc = TextDocument.model_validate(raw)
            source_id = doc.source_id.strip()
            if (
                not source_id
                or not doc.text.strip()
                or "\x00" in source_id
                or "\x00" in doc.text
            ):
                raise ValueError()
            # Reject non-UTF-8 data (including unpaired surrogates in escaped JSON).
            source_id.encode("utf-8")
            size = len(doc.text.encode("utf-8"))
            if (
                doc.source_timestamp is not None
                and parse_instant(doc.source_timestamp) is None
            ):
                raise ValueError()
        except ValueError:
            yield {"error": "invalid_document"}
            continue
        if size > MAX_TEXT_BYTES:
            yield {"error": "document_too_large"}
            continue
        if source_id in seen:
            yield {"error": "duplicate_source_id"}
            continue
        seen.add(source_id)
        payload = {
            "data": {"data_type": "text", "text_data": doc.text},
            "meta_keys": {"source_id": source_id},
            "brain_id": brain_id,
            "skip_enrichment": envelope.skip_enrichment,
            "source_timestamp": doc.source_timestamp,
        }
        message = {"kind": "source", "payload": payload}
        if context:
            message["headers"] = {"pipeline_operation": context}
        yield message


@batch_router.post(
    "/batch",
    status_code=202,
    response_model=IngestionAcceptedResponse,
    openapi_extra=_request_schema(),
)
async def ingest_text_batch(request: Request, brain_id: str = Depends(get_brain_id)):
    """Stage 1–64 text documents and publish successful documents together.

    Up to 1 MiB per JSON request (or the lower configured staged upload limit),
    256 KiB UTF-8 per text. Poll GET /tasks/{task_id} for zero-based item indexes.
    With batch resolution enabled, `resolve_mode="batch"` (the installation's
    default) accepts 1–32 documents and 256 Ki characters in total. Pass
    `resolve_mode="legacy"` for independent staged units. Only retry failed
    items after the batch settles; never resubmit a pending batch.
    """
    from src.services.api.routes.ingest import staged_upload_max_bytes

    if os.getenv("STAGED_INGESTION_ENABLED") != "1":
        raise HTTPException(404, "Staged text batches are unavailable")
    envelope = await _read_envelope(
        request, min(MAX_BODY_BYTES, staged_upload_max_bytes())
    )
    if not envelope.skip_enrichment and os.getenv("STAGED_ENRICHMENT_ENABLED") != "1":
        raise HTTPException(
            409,
            "Enriched batches require staged enrichment; or set skip_enrichment=true",
        )
    mode = envelope.resolve_mode or ("batch" if batch_enabled() else "legacy")
    if mode == "batch":
        if not batch_enabled():
            raise HTTPException(409, "Batch resolution is disabled on this installation")
        if (
            len(envelope.documents) > BATCH_RESOLVE_MAX_UNITS
            or sum(
                len(doc["text"]) for doc in envelope.documents
                if isinstance(doc, dict) and isinstance(doc.get("text"), str)
            ) > BATCH_RESOLVE_MAX_CHARS
        ):
            raise HTTPException(
                413, f"Resolved batches accept at most {BATCH_RESOLVE_MAX_UNITS} documents "
                f"and {BATCH_RESOLVE_MAX_CHARS} total text characters",
            )
    task_id = str(uuid4())
    messages = list(
        _messages(envelope, pipeline_context(request, brain_id, task_id), brain_id)
    )
    # No broker calls before persistence: normal reconciliation dispatches these durable intents.
    await run_in_threadpool(
        create_batch_run, brain_id, task_id, messages, text_batch=True,
        **({"resolve_mode": "batch"} if mode == "batch" else {}),
    )
    return {"message": "Text batch accepted", "task_id": task_id}
