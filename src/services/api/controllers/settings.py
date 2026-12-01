"""REST handlers for per-brain settings."""

from __future__ import annotations

import asyncio

from fastapi import HTTPException
from starlette.responses import JSONResponse

from src.constants.conflicts import normalize_conflict_detect_mode
from src.services.data.main import data_adapter


def _payload(brain_id: str, conflict_detect: str, message: str) -> dict[str, str]:
    return {
        "message": message,
        "brain_id": brain_id,
        "conflict_detect": normalize_conflict_detect_mode(conflict_detect),
    }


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
        )
    )


async def update_brain_settings(brain_id: str, conflict_detect: str):
    def _save():
        return data_adapter.update_brain_settings(
            brain_id, conflict_detect=conflict_detect
        )

    try:
        brain = await asyncio.to_thread(_save)
    except KeyError:
        raise HTTPException(status_code=404, detail="Brain not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(
        content=_payload(
            brain_id,
            getattr(brain, "conflict_detect", conflict_detect),
            "Brain settings updated successfully",
        )
    )
