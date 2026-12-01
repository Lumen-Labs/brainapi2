"""REST handlers for per-brain settings."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import HTTPException
from starlette.responses import JSONResponse

from src.constants.conflicts import (
    normalize_conflict_detect_mode,
    normalize_conflict_keys_backfill,
)
from src.core.saving.conflict_key_backfill import (
    backfill_status_for,
    maybe_enqueue_on_conflict_detect_enable,
)
from src.core.saving.conflicts import (
    ingest_conflict_detect_warning,
    invalidate_brain_conflict_detect_cache,
)
from src.services.api.dependencies import require_scan_llm_permission
from src.services.data.main import data_adapter


def _payload(
    brain_id: str,
    conflict_detect: str,
    message: str,
    *,
    warning: str | None = None,
    backfill_status: str = "pending",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "message": message,
        "brain_id": brain_id,
        "conflict_detect": normalize_conflict_detect_mode(conflict_detect),
        "backfill_status": normalize_conflict_keys_backfill(backfill_status),
    }
    if warning:
        payload["warning"] = warning
    return payload


async def get_brain_settings(brain_id: str):
    def _load():
        brain = data_adapter.get_brain(brain_id)
        if brain is None:
            raise HTTPException(status_code=404, detail="Brain not found")
        return brain

    brain = await asyncio.to_thread(_load)
    return JSONResponse(
        content=_payload(
            brain_id,
            getattr(brain, "conflict_detect", "off"),
            "Brain settings retrieved successfully",
            backfill_status=backfill_status_for(brain),
        )
    )


async def update_brain_settings(
    brain_id: str,
    conflict_detect: str,
    *,
    principal: str | None = None,
    scopes: list[str] | None = None,
):
    mode = normalize_conflict_detect_mode(conflict_detect)
    if mode == "scan_llm":
        require_scan_llm_permission(principal, scopes or [])

    def _save():
        previous = data_adapter.get_brain(brain_id)
        previous_mode = normalize_conflict_detect_mode(
            getattr(previous, "conflict_detect", "off") if previous else "off"
        )
        brain = data_adapter.update_brain_settings(
            brain_id, conflict_detect=conflict_detect
        )
        mode = normalize_conflict_detect_mode(
            getattr(brain, "conflict_detect", conflict_detect)
        )
        maybe_enqueue_on_conflict_detect_enable(brain, previous_mode, mode)
        return brain

    try:
        brain = await asyncio.to_thread(_save)
    except KeyError:
        raise HTTPException(status_code=404, detail="Brain not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    mode = normalize_conflict_detect_mode(
        getattr(brain, "conflict_detect", conflict_detect)
    )
    invalidate_brain_conflict_detect_cache(brain_id)

    def _warn():
        return ingest_conflict_detect_warning(brain_id, mode)

    warning = await asyncio.to_thread(_warn)
    return JSONResponse(
        content=_payload(
            brain_id,
            mode,
            "Brain settings updated successfully",
            warning=warning,
            backfill_status=backfill_status_for(brain),
        )
    )
