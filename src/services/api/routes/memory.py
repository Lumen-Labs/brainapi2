from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from src.core.intent.index import default_index
from src.core.intent.lock import WriteLockBusy, brain_save_lock
from src.core.intent.models import CorrectResult, FactInput, RecallResult, SaveResult
from src.core.intent.reconcile import save_facts
from src.core.intent.replay import RequestIdReused, RequestInProgress, run_once
from src.core.intent.service import CorrectRefused, correct_fact, recall_facts
from src.core.intent.status import intent_fact_from_row
from src.core.read_replica.revision import bump_published_revision
from src.core.verification.service import FactNotFound
from src.services.api.dependencies import get_brain_id
from src.services.api.errors import CodedHTTPException

MEMORY_VERSION = "memory-v1"
_REQUEST_ID = r"^[A-Za-z0-9._:-]{8,128}$"
_WRITER = r"^[A-Za-z0-9._:-]{1,120}$"

memory_router = APIRouter(prefix="/memory", tags=["memory"])


class FindMemoryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    as_of: str | None = Field(None, max_length=64)
    limit: int = Field(8, ge=1, le=20)
    brain_id: str | None = None


class SaveMemoryRequest(BaseModel):
    facts: list[FactInput] = Field(min_length=1, max_length=20)
    request_id: str = Field(pattern=_REQUEST_ID)
    writer: str | None = Field(None, pattern=_WRITER)
    brain_id: str | None = None


class CorrectMemoryRequest(BaseModel):
    fact_id: str = Field(min_length=1, max_length=200)
    reason: str = Field(min_length=1, max_length=1000)
    correction: str | None = Field(None, max_length=2000)
    request_id: str = Field(pattern=_REQUEST_ID)
    writer: str | None = Field(None, pattern=_WRITER)
    brain_id: str | None = None


class CorrectMemoryResponse(CorrectResult):
    stored_chars: int = 0
    replayed: bool = False


def _busy(message: str) -> CodedHTTPException:
    return CodedHTTPException(
        status_code=409,
        detail=message,
        code="request_in_progress",
        message=message,
        resolution="Wait a few seconds, then send the same request again.",
        headers={"Retry-After": "3"},
    )


def _invalid(message: str) -> CodedHTTPException:
    return CodedHTTPException(
        status_code=422,
        detail=message,
        code="invalid_argument",
        message=message,
        resolution="Correct the request and send it again.",
    )


def _once(operation: str, brain_id: str, body: BaseModel, run, keep=None) -> dict[str, Any]:
    from src.core.instances import cache_adapter

    try:
        return run_once(
            cache_adapter,
            brain_id=brain_id,
            operation=operation,
            request_id=body.request_id,
            body=body.model_dump(mode="json", exclude={"request_id", "brain_id"}),
            run=run,
            **({"keep": keep} if keep else {}),
        )
    except RequestInProgress as exc:
        raise _busy("This request is still running.") from exc
    except WriteLockBusy as exc:
        raise _busy("Another save is still running for this brain.") from exc
    except RequestIdReused as exc:
        raise CodedHTTPException(
            status_code=409,
            detail=str(exc),
            code="request_id_reused",
            message=str(exc),
            resolution="Use a new request_id for different content.",
        ) from exc
    except ValueError as exc:
        raise _invalid(str(exc)) from exc


def _token(request: Request) -> str | None:
    header = request.headers.get("BrainPAT") or request.headers.get("Authorization") or ""
    return header.removeprefix("Bearer ").strip() or None


@memory_router.post("/find", response_model=RecallResult)
def find_memory(body: FindMemoryRequest, brain_id: str = Depends(get_brain_id)):
    """Return current facts, with the IDs that /memory/correct accepts."""
    from src.core.instances import data_adapter, graph_adapter

    try:
        return recall_facts(
            question=body.question,
            brain_id=brain_id,
            as_of=body.as_of or None,
            limit=body.limit,
            graph=graph_adapter,
            data=data_adapter,
        )
    except ValueError as exc:
        raise _invalid(str(exc)) from exc


@memory_router.post("/save", response_model=SaveResult)
def save_memory(
    body: SaveMemoryRequest, request: Request, brain_id: str = Depends(get_brain_id)
):
    """Compare facts with current memory, then save only what is new or changed."""
    from src.core.instances import data_adapter, graph_adapter

    def run() -> dict[str, Any]:
        return save_facts(
            body.facts,
            brain_id=brain_id,
            token=_token(request),
            writer=body.writer,
            graph=graph_adapter,
            data=data_adapter,
            index=default_index(),
        ).model_dump(mode="json")

    result = _once(
        "save",
        brain_id,
        body,
        run,
        keep=lambda result: all(item["outcome"] != "failed" for item in result["results"]),
    )
    bump_published_revision(brain_id)
    return result


@memory_router.post("/correct", response_model=CorrectMemoryResponse)
def correct_memory(
    body: CorrectMemoryRequest, request: Request, brain_id: str = Depends(get_brain_id)
):
    """Replace a current unverified fact, or reject it when no correction is given."""
    from src.core.instances import data_adapter, graph_adapter

    correction = (body.correction or "").strip()

    def run() -> dict[str, Any]:
        with brain_save_lock(brain_id):
            row = graph_adapter.get_fact_record(body.fact_id, brain_id)
            if row is None:
                raise FactNotFound(body.fact_id)
            current = intent_fact_from_row(row)
            if current.status == "verified":
                raise CodedHTTPException(
                    status_code=409,
                    detail="verified facts can only be changed by a person",
                    code="verified_fact",
                    message="This fact is verified, so an agent cannot change it.",
                    resolution="Ask a person to review it in the dashboard.",
                )
            if current.status != "unverified":
                raise CodedHTTPException(
                    status_code=409,
                    detail=f"fact is {current.status}",
                    code="fact_not_current",
                    message="This fact has already changed.",
                    resolution="Look up the current fact and use its fact_id.",
                )
            result = correct_fact(
                reason=body.reason,
                brain_id=brain_id,
                token=_token(request),
                fact_id=body.fact_id,
                correction=correction or None,
                graph=graph_adapter,
                data=data_adapter,
                index=default_index(),
                writer=body.writer,
                only_target=True,
            )
        return {
            **result.model_dump(mode="json"),
            "stored_chars": len(correction) if result.created else 0,
        }

    try:
        result = _once("correct", brain_id, body, run)
        bump_published_revision(brain_id)
        return result
    except FactNotFound as exc:
        raise CodedHTTPException(
            status_code=404,
            detail="fact not found",
            code="fact_not_found",
            message="No fact with that fact_id exists in this brain.",
            resolution="Look up the current fact and use its fact_id.",
        ) from exc
    except CorrectRefused as exc:
        raise CodedHTTPException(
            status_code=409,
            detail=str(exc),
            code=exc.code,
            message=str(exc),
            resolution=exc.hint or "Look up the current fact and use its fact_id.",
        ) from exc
