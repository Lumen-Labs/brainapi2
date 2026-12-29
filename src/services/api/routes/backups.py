from __future__ import annotations

import asyncio
from typing import Any, Literal, Optional

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.core.backups.errors import BackupError
from src.services.api.controllers import backups as controller
from src.services.api.errors import error_response

backups_router = APIRouter()


class BackupFailure(BaseModel):
    code: str
    message: str
    resolution: str
    details: Optional[dict[str, Any]] = None


class ArchiveUpload(BaseModel):
    id: str = Field(description="Upload ID. Pass it to POST /system/imports as upload_id.")
    received: int = Field(description="Bytes stored so far. The next part starts here.")


class BackupTask(BaseModel):
    id: str = Field(description="Task ID. Use it to follow the task.")
    kind: Literal["export", "import", "backup", "restore"]
    brain_id: Optional[str] = None
    status: Literal["queued", "running", "completed", "failed", "interrupted"]
    stage: str
    progress: dict[str, int] = Field(description="Records handled so far, by stream.")
    created_at: str
    updated_at: str
    error: Optional[BackupFailure] = None
    result: Optional[dict[str, Any]] = None
    download_path: Optional[str] = None


def backup_error(request: Request, error: BackupError):
    return error_response(
        request,
        status_code=error.status_code,
        detail=error.message,
        code=error.code,
        message=error.message,
        resolution=error.resolution,
        extra=error.details or None,
    )


@backups_router.post("/brains/{brain_id}/exports", response_model=BackupTask, status_code=202)
async def create_export(brain_id: str, request: Request):
    """Export one brain to a portable archive. Returns a task to follow."""
    try:
        return await asyncio.to_thread(controller.start_export, brain_id)
    except BackupError as error:
        return backup_error(request, error)


@backups_router.post(
    "/brains/{brain_id}/create-backup",
    response_model=BackupTask,
    status_code=202,
    include_in_schema=False,
)
async def create_backup(brain_id: str, request: Request):
    return await create_export(brain_id, request)


@backups_router.get("/exports/{export_id}", response_model=BackupTask)
async def get_export(export_id: str, request: Request):
    """Follow an export. When it completes, download_path points to the file."""
    try:
        return await asyncio.to_thread(controller.get_job, export_id, "export")
    except BackupError as error:
        return backup_error(request, error)


@backups_router.get(
    "/exports/{export_id}/download",
    response_class=FileResponse,
    responses={
        200: {
            "description": "The .brain archive.",
            "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def download_export(export_id: str, request: Request):
    """Download the archive. It contains the whole brain in readable form."""
    try:
        path, name = await asyncio.to_thread(controller.export_file, export_id)
    except BackupError as error:
        return backup_error(request, error)
    return FileResponse(
        path,
        filename=name,
        media_type="application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


@backups_router.post("/imports/uploads", response_model=ArchiveUpload, status_code=201)
async def create_upload(
    request: Request,
    size: int = Query(gt=0, description="Size of the whole archive in bytes."),
):
    """Start sending an archive in parts. An upload is deleted an hour after its last part."""
    try:
        return await asyncio.to_thread(controller.begin_upload, size)
    except BackupError as error:
        return backup_error(request, error)


@backups_router.put(
    "/imports/uploads/{upload_id}",
    response_model=ArchiveUpload,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def add_upload_part(
    upload_id: str,
    request: Request,
    offset: int = Query(ge=0, description="Where this part starts in the archive, in bytes."),
):
    """Add the next part as the raw request body. After a failure, continue from received."""
    try:
        return await controller.append_upload(upload_id, offset, request.stream())
    except BackupError as error:
        return backup_error(request, error)


@backups_router.post(
    "/imports",
    response_model=BackupTask,
    status_code=202,
    openapi_extra={
        "requestBody": {
            "required": False,
            "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def create_import(
    request: Request,
    brain_id: str = Query(description="Name of the new brain. It must not exist yet."),
    reembed: bool = Query(
        default=False,
        description="Allow embedding every text again when the archive uses another embedding model. "
        "Your embedding provider charges for this.",
    ),
    skip_spreadsheets: bool = Query(
        default=False,
        description="Import without the archive's spreadsheets when this server cannot store them.",
    ),
    upload_id: Optional[str] = Query(
        default=None, description="Use an archive that was sent in parts instead of the body."
    ),
):
    """Create a brain from an archive. Send the .brain file as the raw request body, or
    send it in parts first and pass upload_id."""
    declared = request.headers.get("content-length", "")
    size = int(declared) if declared.isdecimal() else None
    try:
        brain_id = await asyncio.to_thread(controller.prepare_import, brain_id, size)
        if upload_id:
            upload = controller.upload_path(upload_id)
        else:
            upload = await controller.receive_upload(request.stream())
        return await asyncio.to_thread(
            controller.start_import,
            brain_id,
            upload,
            reembed=reembed,
            skip_spreadsheets=skip_spreadsheets,
        )
    except BackupError as error:
        return backup_error(request, error)


@backups_router.get("/imports/{import_id}", response_model=BackupTask)
async def get_import(import_id: str, request: Request):
    """Follow an import. The brain appears once the task completes."""
    try:
        return await asyncio.to_thread(controller.get_job, import_id, "import")
    except BackupError as error:
        return backup_error(request, error)


class RestoreRequest(BaseModel):
    links_url: str = Field(max_length=2048)
    token: str = Field(min_length=16, max_length=512)
    snapshot: str = Field(min_length=64, max_length=64)
    brain_id: str
    brain_key: str


@backups_router.post("/backups/restore", response_model=BackupTask, status_code=202)
async def create_offsite_restore(body: RestoreRequest, request: Request):
    """Restore one brain from an off-site backup. Returns a task to follow."""
    try:
        return await asyncio.to_thread(
            controller.start_restore,
            body.links_url,
            body.token,
            body.snapshot,
            body.brain_id,
            body.brain_key,
        )
    except BackupError as error:
        return backup_error(request, error)


@backups_router.get("/backups/restore/{restore_id}", response_model=BackupTask)
async def get_offsite_restore(restore_id: str, request: Request):
    """Follow an off-site restore. The brain appears once the task completes."""
    try:
        return await asyncio.to_thread(controller.get_job, restore_id, "restore")
    except BackupError as error:
        return backup_error(request, error)


class BackupRequest(BaseModel):
    links_url: str = Field(
        max_length=2048,
        description="https address that answers with upload links for the objects it doesn't have yet.",
    )
    token: str = Field(
        min_length=16, max_length=512, description="Sent to links_url as a bearer token."
    )
    brains: Optional[list[str]] = Field(
        default=None,
        min_length=1,
        max_length=10000,
        description="Brains to back up. Leave out to back up all of them.",
    )


@backups_router.post("/backups", response_model=BackupTask, status_code=202)
async def create_offsite_backup(body: BackupRequest, request: Request):
    """Copy brains to storage outside this server. Only data that changed is sent."""
    try:
        return await asyncio.to_thread(
            controller.start_backup, body.links_url, body.token, body.brains
        )
    except BackupError as error:
        return backup_error(request, error)


@backups_router.get("/backups/{backup_id}", response_model=BackupTask)
async def get_offsite_backup(backup_id: str, request: Request):
    """Follow a backup. When it completes, result.snapshot identifies it."""
    try:
        return await asyncio.to_thread(controller.get_job, backup_id, "backup")
    except BackupError as error:
        return backup_error(request, error)
