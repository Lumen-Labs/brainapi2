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

from src.services.api.constants.requests import CreateBrainRequest
from src.services.brain_lifecycle import BrainLifecycleService
from src.services.data.main import data_adapter


async def get_brains_list():
    """
    Get the list of brains.
    """
    result = await asyncio.to_thread(data_adapter.get_brains_list)
    return result


async def create_new_brain(request: CreateBrainRequest):
    """
    Create a new brain
    """
    if not (request.brain_id.isalnum() and request.brain_id[0].isalpha()):
        raise ValueError("brain_id must be alphanumeric and start with a letter")
    from src.config import config
    from src.core.saving.node_policy import (
        validate_node_policy,
        validate_optional_pipeline_mode,
    )

    node_policy = validate_node_policy(
        request.ingest_node_policy or config.ingest_node_policy
    )
    pipeline_mode = validate_optional_pipeline_mode(request.ingest_pipeline_mode)
    result = await asyncio.to_thread(
        data_adapter.create_brain,
        request.brain_id,
        node_policy,
        pipeline_mode,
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
    from src.services.brain_merge.service import BrainMergeService

    return BrainMergeService(
        data=data_adapter,
        graph=graph_adapter,
        vectors=vector_store_adapter,
        cache=cache_adapter,
        lifecycle=get_brain_lifecycle_service(),
        embed_texts=embeddings_adapter.embed_texts,
    )


async def merge_brains(body, service):
    return await asyncio.to_thread(
        service.merge,
        body.brain_a,
        body.brain_b,
        body.output_brain_id,
    )
