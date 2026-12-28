"""
File: /meta.py
Created Date: Friday November 7th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Saturday December 27th 2025
Modified By: the developer formerly known as Christian Nonis at <alch.infoemail@gmail.com>
-----
"""

import asyncio
import os

from fastapi import HTTPException, Request

from src.core.saving.ingest_groups import InvalidGroupTracking, get_ingest_group
from src.services.api.constants.responses import (
    GraphSummaryResponse,
    IngestGroupMeterResponse,
)
from src.services.data.main import data_adapter
from src.services.kg_agent.main import graph_adapter
from src.utils.tokens import pat_matches


async def get_login_info(request: Request):
    brainpat = request.headers.get("BrainPAT")
    if not brainpat:
        auth = request.headers.get("Authorization")
        if auth:
            brainpat = auth.split(" ")[-1].rstrip()
    if not brainpat:
        raise HTTPException(status_code=401, detail="Invalid or missing BrainPAT header")

    system_pat = os.getenv("BRAINPAT_TOKEN")
    if pat_matches(brainpat, system_pat):
        return {"is_system_pat": True, "brain_id": "default"}

    brain = await asyncio.to_thread(data_adapter.get_brain_by_pat, brainpat)
    if not brain:
        raise HTTPException(status_code=401, detail="Invalid or missing BrainPAT header")

    return {"is_system_pat": False, "brain_id": brain.name_key}


async def get_entities_labels(brain_id: str):
    """
    Retrieve node labels (types) for the graph identified by `brain_id`.
    
    Parameters:
        brain_id (str): Identifier of the brain/graph to query.
    
    Returns:
        list[str]: Node label/type names present in the graph.
    """
    result = await asyncio.to_thread(graph_adapter.get_graph_node_types, brain_id)
    return result

async def get_relationships_properties(brain_id: str):
    """
    Retrieve relationship types for the graph associated with the given brain.
    
    Parameters:
        brain_id (str): Identifier of the brain whose graph to query.
    
    Returns:
        list[str]: Relationship type names present in the graph.
    """
    result = await asyncio.to_thread(graph_adapter.get_graph_relationship_types, brain_id)
    return result

async def get_entity_properties(brain_id: str):
    """
    Retrieve all unique property keys for node entities in the specified graph.
    
    Parameters:
        brain_id (str): Identifier of the brain/graph to query.
    
    Returns:
        list[str]: Unique property key names present on nodes in the graph.
    """
    result = await asyncio.to_thread(graph_adapter.get_graph_node_properties, brain_id)
    return result

async def get_graph_summary(brain_id: str) -> GraphSummaryResponse:
    """
    Count nodes, relationships, nodes per label and relationships per type in the specified brain.

    Parameters:
        brain_id (str): Identifier of the brain/graph to query.

    Returns:
        GraphSummaryResponse: Totals plus per-label and per-type counts, sorted by count descending.
    """
    summary = await asyncio.to_thread(graph_adapter.get_graph_summary, brain_id)
    return GraphSummaryResponse(brain_id=brain_id, **summary.model_dump())


async def get_ingest_group_meter(
    brain_id: str, group_tracking: str
) -> IngestGroupMeterResponse:
    try:
        meter = await asyncio.to_thread(get_ingest_group, brain_id, group_tracking)
    except InvalidGroupTracking as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not meter:
        raise HTTPException(status_code=404, detail="Ingest group not found")
    return IngestGroupMeterResponse.model_validate(meter)
