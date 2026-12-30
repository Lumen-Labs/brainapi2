"""
File: /system.py
Created Date: Monday December 1st 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Monday December 1st 2025 10:12:48 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import asyncio

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse

from src.constants.data import Brain
from src.services.api.constants.requests import (
    CreateBrainRequest,
    MergeBrainsRequest,
    MergeExecuteRequest,
    MergeOperationId,
    MergePreviewRequest,
    MergeReviewRequest,
    MergeSourceRequest,
)
from src.services.api.constants.responses import (
    BrainLifecycleResponse,
    ConflictKeyBackfillAcceptedResponse,
    MergeBrainsResponse,
    MergeExecuteResponse,
    MergePreviewResponse,
    MergeReviewResponse,
    MergeSourceResponse,
    MergeStatusResponse,
    RotateBrainPatResponse,
)
from src.services.api.controllers.system import clear_brain as clear_brain_controller
from src.services.api.controllers.system import (
    create_new_brain as create_new_brain_controller,
)
from src.services.api.controllers.system import delete_brain as delete_brain_controller
from src.services.api.controllers.system import (
    get_brain_lifecycle_service,
    get_brain_merge_service,
)
from src.services.api.controllers.system import (
    get_brains_list as get_brains_list_controller,
)
from src.services.api.controllers.system import merge_brains as merge_brains_controller
from src.services.api.controllers.system import (
    rotate_brain_pat as rotate_brain_pat_controller,
)
from src.services.api.controllers.system import (
    start_conflict_key_backfill as start_conflict_key_backfill_controller,
)
from src.services.api.errors import error_response
from src.services.api.routes.backups import backups_router
from src.services.api.routes.merge_transfers import merge_transfers_router
from src.services.brain_lifecycle import (
    BrainCleanupError,
    BrainLifecycleBusyError,
    BrainNotFoundError,
    InvalidBrainIdError,
)
from src.services.brain_merge.errors import BrainMergeError

system_router = APIRouter(prefix="/system", tags=["system"])


@system_router.get(path="/brains-list", response_model=list[Brain])
async def get_brains_list(
    response: Response,
    include_pats: bool = Query(
        False,
        description=(
            "When true, include plaintext brain PATs. Requires the system token. "
            "Default omits keys so listing brains does not leak credentials."
        ),
    ),
):
    """List registered brains. Restricted to the system PAT.

    Brain keys are omitted unless `include_pats=true`. Create-brain still
    returns the new PAT once. Self-host consoles and MaaS adapters that need
    keys must send the system token and this query flag.
    """
    response.headers["Cache-Control"] = "no-store"
    return await get_brains_list_controller(include_pats=include_pats)


@system_router.post(path="/brains", response_model=Brain)
async def create_brain(request: CreateBrainRequest, response: Response):
    """
    Create a new brain
    """
    response.headers["Cache-Control"] = "no-store"
    return await create_new_brain_controller(request)


@system_router.post(
    path="/brains/{brain_id}/clear",
    response_model=BrainLifecycleResponse,
)
async def clear_brain(brain_id: str, request: Request):
    """Clear all data for a brain while preserving its identity and PAT."""
    try:
        return await clear_brain_controller(
            brain_id,
            get_brain_lifecycle_service(),
        )
    except InvalidBrainIdError as error:
        return error_response(
            request,
            status_code=400,
            detail=str(error),
            code="BRAIN_ID_INVALID",
            message="The brain identifier is invalid.",
            resolution="Use an alphanumeric brain ID that starts with a letter.",
        )
    except BrainNotFoundError as error:
        return error_response(
            request,
            status_code=404,
            detail=str(error),
            code="BRAIN_NOT_FOUND",
            message="The brain was not found.",
            resolution="List brains and retry with an existing brain ID.",
        )
    except BrainLifecycleBusyError as error:
        return error_response(
            request,
            status_code=409,
            detail=str(error),
            code="BRAIN_LIFECYCLE_BUSY",
            message="Another lifecycle operation is already running.",
            resolution="Wait for the current operation to finish, then retry.",
        )
    except BrainCleanupError as error:
        return error_response(
            request,
            status_code=503,
            detail="Brain cleanup failed.",
            code="BRAIN_CLEANUP_FAILED",
            message="The brain could not be cleared from every storage backend.",
            resolution="Retry the idempotent operation after checking backend health.",
            extra={"failed_backends": error.failed_backends},
        )


@system_router.delete(
    path="/brains/{brain_id}",
    response_model=BrainLifecycleResponse,
)
async def delete_brain(brain_id: str, request: Request):
    """Delete a brain's data, registry identity, PAT, and cached credentials."""
    try:
        return await delete_brain_controller(
            brain_id,
            get_brain_lifecycle_service(),
        )
    except InvalidBrainIdError as error:
        return error_response(
            request,
            status_code=400,
            detail=str(error),
            code="BRAIN_ID_INVALID",
            message="The brain identifier is invalid.",
            resolution="Use an alphanumeric brain ID that starts with a letter.",
        )
    except BrainLifecycleBusyError as error:
        return error_response(
            request,
            status_code=409,
            detail=str(error),
            code="BRAIN_LIFECYCLE_BUSY",
            message="Another lifecycle operation is already running.",
            resolution="Wait for the current operation to finish, then retry.",
        )
    except BrainCleanupError as error:
        return error_response(
            request,
            status_code=503,
            detail="Brain cleanup failed.",
            code="BRAIN_CLEANUP_FAILED",
            message="The brain could not be deleted from every storage backend.",
            resolution="Retry the idempotent operation after checking backend health.",
            extra={"failed_backends": error.failed_backends},
        )


@system_router.post(
    path="/brains/{brain_id}/backfill-conflict-keys",
    response_model=ConflictKeyBackfillAcceptedResponse,
    status_code=202,
)
async def backfill_conflict_keys(brain_id: str):
    """Fill missing name_key/pred_key values. System PAT only."""
    return await start_conflict_key_backfill_controller(brain_id)


@system_router.post(
    path="/brains/{brain_id}/rotate-pat",
    response_model=RotateBrainPatResponse,
)
async def rotate_brain_pat(brain_id: str, request: Request):
    """Replace a brain's PAT, revoke the old one immediately, and return the new PAT once."""
    try:
        payload = await rotate_brain_pat_controller(
            brain_id,
            get_brain_lifecycle_service(),
        )
    except InvalidBrainIdError as error:
        return error_response(
            request,
            status_code=400,
            detail=str(error),
            code="BRAIN_ID_INVALID",
            message="The brain identifier is invalid.",
            resolution="Use an alphanumeric brain ID that starts with a letter.",
        )
    except BrainNotFoundError as error:
        return error_response(
            request,
            status_code=404,
            detail=str(error),
            code="BRAIN_NOT_FOUND",
            message="The brain was not found.",
            resolution="List brains and retry with an existing brain ID.",
        )
    except BrainLifecycleBusyError as error:
        return error_response(
            request,
            status_code=409,
            detail=str(error),
            code="BRAIN_LIFECYCLE_BUSY",
            message="Another lifecycle operation is already running.",
            resolution="Wait for the current operation to finish, then retry.",
        )
    except BrainCleanupError as error:
        return error_response(
            request,
            status_code=503,
            detail="Credential cache invalidation failed.",
            code="BRAIN_PAT_CACHE_INVALIDATION_FAILED",
            message="The PAT was replaced but cached credentials could not be cleared.",
            resolution="Read the new PAT from /system/brains-list?include_pats=true and retry rotation after checking cache health.",
            extra={"failed_backends": error.failed_backends},
        )
    return JSONResponse(
        content=payload,
        headers={"Cache-Control": "no-store"},
    )


@system_router.post(
    path="/brains/merge",
    response_model=MergeBrainsResponse,
)
async def merge_brains(body: MergeBrainsRequest, request: Request):
    return await _merge_response(request, merge_brains_controller(body, get_brain_merge_service()))


@system_router.post("/brains/merge/source", response_model=MergeSourceResponse)
async def merge_source(body: MergeSourceRequest, request: Request):
    return await _merge_response(request, asyncio.to_thread(get_brain_merge_service().source, **body.model_dump()))


@system_router.post("/brains/merge/preview", response_model=MergePreviewResponse)
async def preview_merge(body: MergePreviewRequest, request: Request):
    return await _merge_response(request, asyncio.to_thread(get_brain_merge_service().preview, **body.model_dump()))


@system_router.post("/brains/merge/execute", response_model=MergeExecuteResponse)
async def execute_merge(body: MergeExecuteRequest, request: Request):
    return await _merge_response(request, asyncio.to_thread(get_brain_merge_service().execute, **body.model_dump()))


@system_router.get("/brains/merge/status/{operation_id}", response_model=MergeStatusResponse)
async def merge_status(operation_id: MergeOperationId, request: Request):
    return await _merge_response(request, asyncio.to_thread(get_brain_merge_service().status, operation_id))


@system_router.post("/brains/merge/review", response_model=MergeReviewResponse)
async def review_merge(body: MergeReviewRequest, request: Request):
    return await _merge_response(request, asyncio.to_thread(get_brain_merge_service().review, **body.model_dump()))


async def _merge_response(request: Request, operation):
    try:
        payload = await operation
    except InvalidBrainIdError as error:
        return error_response(
            request,
            status_code=400,
            detail=str(error),
            code="BRAIN_ID_INVALID",
            message="The brain identifier is invalid.",
            resolution="Use an alphanumeric brain ID that starts with a letter.",
        )
    except BrainNotFoundError as error:
        return error_response(
            request,
            status_code=404,
            detail=str(error),
            code="BRAIN_NOT_FOUND",
            message="The brain was not found.",
            resolution="List brains and retry with an existing brain ID.",
        )
    except BrainLifecycleBusyError as error:
        return error_response(
            request,
            status_code=409,
            detail=str(error),
            code="BRAIN_LIFECYCLE_BUSY",
            message="Another lifecycle operation is already running.",
            resolution="Wait for the current operation to finish, then retry.",
        )
    except BrainMergeError as error:
        return error_response(
            request,
            status_code=error.status_code,
            detail=str(error),
            code=error.code,
            message=str(error),
            resolution="Choose compatible source brains and an unused output brain ID.",
        )
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


system_router.include_router(backups_router)
system_router.include_router(merge_transfers_router)
