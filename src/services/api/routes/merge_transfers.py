"""Internal, system-PAT-only endpoints for temporary merge transfers."""

from __future__ import annotations

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Path, Query, Request

from src.core.backups.errors import BackupError
from src.services.api.routes.backups import ArchiveUpload, BackupTask, backup_error
from src.services.brain_merge import transfers

merge_transfers_router = APIRouter(
    prefix="/brains/merge/transfers/{transfer_id}", include_in_schema=False
)
TransferId = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$")]


@merge_transfers_router.post("/export", response_model=BackupTask)
async def export_source(transfer_id: TransferId, brain_id: str, request: Request):
    try:
        return await asyncio.to_thread(transfers.export_source, transfer_id, brain_id)
    except BackupError as error:
        return backup_error(request, error)


@merge_transfers_router.post("/upload", response_model=ArchiveUpload)
async def open_upload(transfer_id: TransferId, request: Request, size: int = Query(gt=0)):
    try:
        return await asyncio.to_thread(transfers.open_upload, transfer_id, size)
    except BackupError as error:
        return backup_error(request, error)


@merge_transfers_router.post("/import", response_model=BackupTask)
async def import_copy(
    transfer_id: TransferId,
    request: Request,
    sha256: str = Query(pattern=r"^[a-f0-9]{64}$"),
):
    try:
        return await asyncio.to_thread(transfers.import_copy, transfer_id, sha256)
    except BackupError as error:
        return backup_error(request, error)


@merge_transfers_router.delete("/{kind}")
async def release_copy(
    transfer_id: TransferId,
    kind: Literal["import", "export"],
    request: Request,
):
    try:
        await asyncio.to_thread(transfers.release, transfer_id, kind)
        return {"released": True}
    except BackupError as error:
        return backup_error(request, error)
