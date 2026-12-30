"""
File: /system.py
Created Date: Monday December 1st 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Monday December 1st 2025 10:13:27 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import asyncio

from src.constants.data import Brain
from src.services.api.constants.requests import CreateBrainRequest
from src.services.brain_lifecycle import BrainLifecycleService
from src.services.data.main import data_adapter


def _redact_brain_pat(brain: Brain, include_pats: bool) -> Brain:
    if include_pats:
        return brain
    return brain.model_copy(update={"pat": ""})


async def get_brains_list(include_pats: bool = False):
    """
    Get the list of brains.
    """
    result = await asyncio.to_thread(data_adapter.get_brains_list)
    return [_redact_brain_pat(brain, include_pats) for brain in result]


async def create_new_brain(request: CreateBrainRequest):
    """
    Create a new brain
    """
    if not (request.brain_id.isalnum() and request.brain_id[0].isalpha()):
        raise ValueError("brain_id must be alphanumeric and start with a letter")
    result = await asyncio.to_thread(
        data_adapter.create_brain,
        request.brain_id,
        request.pat_scopes,
    )
    return result


def get_brain_lifecycle_service() -> BrainLifecycleService:
    # Import lazily so lightweight system-route tests do not initialize every
    # configured storage client before a lifecycle operation is requested.
    from src.core.instances import (
        cache_adapter,
        graph_adapter,
        vector_store_adapter,
    )

    return BrainLifecycleService(
        data_client=data_adapter.data,
        graph_client=graph_adapter.graph,
        vector_client=vector_store_adapter.vector_store,
        cache_client=cache_adapter.cache,
    )


async def clear_brain(brain_id: str, service: BrainLifecycleService):
    result = await asyncio.to_thread(service.clear, brain_id)
    return result.as_dict()


async def delete_brain(brain_id: str, service: BrainLifecycleService):
    result = await asyncio.to_thread(service.delete, brain_id)
    return result.as_dict()


async def rotate_brain_pat(brain_id: str, service: BrainLifecycleService):
    result = await asyncio.to_thread(service.rotate_pat, brain_id)
    return result.as_dict()


def get_brain_merge_service():
    from src.core.instances import (
        cache_adapter,
        embeddings_adapter,
        graph_adapter,
        vector_store_adapter,
    )
    from src.core.read_replica.revision import bump_published_revision
    from src.services.brain_merge.service import BrainMergeService

    return BrainMergeService(
        data=data_adapter,
        graph=graph_adapter,
        vectors=vector_store_adapter,
        cache=cache_adapter,
        lifecycle=get_brain_lifecycle_service(),
        embed_texts=embeddings_adapter.embed_texts,
        publish_revision=bump_published_revision,
    )


async def merge_brains(body, service):
    return await asyncio.to_thread(
        service.merge,
        body.brain_a,
        body.brain_b,
        body.output_brain_id,
    )


async def start_conflict_key_backfill(brain_id: str):
    from celery.exceptions import OperationalError
    from fastapi import HTTPException
    from starlette.responses import JSONResponse

    from src.core.saving.conflict_key_backfill import (
        backfill_status_for,
        enqueue_conflict_key_backfill,
    )

    def _enqueue():
        brain = data_adapter.get_brain(brain_id)
        if brain is None:
            raise KeyError(brain_id)
        task_id = enqueue_conflict_key_backfill(brain_id)
        return brain, task_id

    try:
        brain, task_id = await asyncio.to_thread(_enqueue)
    except KeyError:
        raise HTTPException(status_code=404, detail="Brain not found") from None
    except OperationalError as exc:
        raise HTTPException(
            status_code=503, detail="Task queue unavailable"
        ) from exc
    return JSONResponse(
        status_code=202,
        content={
            "message": "Conflict-key backfill accepted",
            "brain_id": brain_id,
            "task_id": task_id,
            "backfill_status": backfill_status_for(brain),
        },
    )
