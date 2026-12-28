"""
File: /system.py
Created Date: Monday December 1st 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Monday December 1st 2025 10:12:48 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

from typing import Literal

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from src.services.api.constants.requests import CreateBrainRequest, MergeBrainsRequest
from src.services.api.controllers.system import (
    clear_brain as clear_brain_controller,
    create_new_brain as create_new_brain_controller,
    delete_brain as delete_brain_controller,
    get_brain_lifecycle_service,
    get_brain_merge_service,
    get_brains_list as get_brains_list_controller,
    merge_brains as merge_brains_controller,
    rotate_brain_pat as rotate_brain_pat_controller,
)
from src.constants.data import Brain
from src.services.api.constants.responses import (
    BrainLifecycleResponse,
    BrainListItem,
    MergeBrainsResponse,
    RotateBrainPatResponse,
)
from src.services.api.errors import error_response
from src.services.api.routes.backups import backups_router
from src.services.brain_lifecycle import (
    BrainCleanupError,
    BrainLifecycleBusyError,
    BrainNotFoundError,
    InvalidBrainIdError,
)
from src.services.brain_merge.errors import BrainMergeError

system_router = APIRouter(prefix="/system", tags=["system"])


@system_router.get(
    path="/brains-list",
    response_model=list[BrainListItem],
    response_model_exclude_unset=True,
)
async def get_brains_list(
    response: Response, include_pats: Literal["true", "false"] = "false"
):
    """List brain metadata. Only request include_pats=true for credential recovery."""
    response.headers["Cache-Control"] = "no-store"
    brains = await get_brains_list_controller()
    exclude = None if include_pats == "true" else {"pat"}
    return [brain.model_dump(exclude=exclude) for brain in brains]


@system_router.post(path="/brains", response_model=Brain)
async def create_brain(request: CreateBrainRequest, response: Response):
    """Create a new brain."""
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
    """Merge two brains into a new brain and leave both sources unchanged."""
    try:
        payload = await merge_brains_controller(body, get_brain_merge_service())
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
