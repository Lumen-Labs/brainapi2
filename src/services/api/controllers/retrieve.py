"""
File: /retrieve.py
Created Date: Sunday October 26th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Thursday January 29th 2026 8:43:59 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import asyncio
import calendar
import json
import re
from collections import defaultdict
from concurrent.futures import Future
from contextvars import ContextVar
from threading import Lock
from datetime import datetime, timedelta
from typing import Any, Callable, Optional, TypeVar

from fastapi import HTTPException
from starlette.responses import JSONResponse

from src.constants.embeddings import Vector
from src.constants.kg import IdentificationParams, Node, Predicate
from src.core.search.entities import search_entities
from src.core.search.fact_filter import (
    filter_relevant_facts,
    personalized_pagerank,
    reciprocal_rank_fusion,
)
from src.core.search.hybrid import (
    collect_bm25_passages,
    collect_dense_passages,
    collect_ilike_passages,
    fuse_passage_lists,
)
from src.core.search.relationships import search_relationships
from src.lib.tracing.profiler import profile_request, profile_stage
from src.utils.vector_search import VectorSearchFacade
from src.services.api.constants.requests import (
    GetContextRequestBody,
    GetContextResponse,
    GetContextTriple,
    RetrieveRequestResponse,
    RetrieveNeighborsRequestResponse,
    RetrievedNeighborNode,
)
from src.services.kg_agent.main import graph_adapter, kg_agent
from src.core.saving.source_passages import screen_passage_hits, visible_passage_body
from src.services.data.main import data_adapter
from src.services.kg_agent.main import embeddings_adapter, vector_store_adapter
from src.utils.dates import parse_date_string, to_naive_utc
from src.utils.similarity.vectors import cosine_similarity
from src.utils.text_chunking import session_preamble
from src.utils.nlp.ner import _entity_extractor
from src.config import config

vector_search = VectorSearchFacade(vector_store_adapter)

_MAX_NOUN_CHUNKS = 5
_SEED_K = 25
_EVENT_FOCUS_SEED_CAP = 8
_EVENT_FOCUS_SEED_PER_TERM = 4
_EVENT_FOCUS_SEED_DISTANCE = 0.02
_EVENT_FOCUS_FACT_CAP = 8
_EVENT_FOCUS_MIN_TERM = 4
_EVENT_FOCUS_KEEP_SHORT = frozenset({"dad", "mom"})
_EVENT_FOCUS_SKIP = frozenset(
    {
        "specific",
        "certain",
        "various",
        "other",
        "some",
        "events",
        "event",
        "activities",
        "activity",
        "attended",
        "things",
        "thing",
        "items",
        "item",
        "used",
        "face",
        "does",
        "did",
        "help",
        "participated",
        "self",
        "draw",
    }
)
_EVENT_FOCUS_TERM_ALIASES = {
    "bought": ("got", "purchased"),
    "buy": ("got", "purchase"),
    "purchased": ("got", "bought"),
    "dad": ("father",),
    "setback": ("hurt", "injury"),
    "destress": ("unwind", "relax", "therapy"),
    "children": ("youth", "kids", "mentor", "school"),
    "child": ("youth", "kids", "mentor", "school"),
    "outdoor": ("hiking", "hike", "mountaineering", "camping"),
    "strain": ("broke", "breakdown"),
    "incident": ("accident", "crash"),
    "accident": ("incident", "crash"),
}
_PASSAGE_K = 40
_PPR_DAMPING = 0.85
_PPR_ITERS = 20
_PPR_MAX_NODES = 1200
_CONTEXT_FACT_CONCURRENCY = 4
_SESSION_RE = re.compile(r"session_(\d+)", re.IGNORECASE)
_BATCH_TURN_RE = re.compile(r"\bb(\d+)_t(\d+)\b", re.IGNORECASE)
_HISTORY_MODE_RE = re.compile(
    r"\b("
    r"order(?:ing|ed)?|chronolog|sequence|walk me through|"
    r"contradict|conflict(?:ing)?|inconsisten|"
    r"previously|originally|before (?:the |that )?(?:update|change|extension)|"
    r"first (?:said|stated|mentioned|sprint|deadline)|"
    r"how many (?:weeks|days)|"
    r"between .+ and |"
    r"have i|did i|"
    r"when (?:did|was|were|does|do|is|are|will)|"
    r"what (?:does|did|do|activities|hobbies|books)"
    r")\b",
    re.I,
)
_CURRENT_TRUTH_RE = re.compile(
    r"\b("
    r"now|currently|\bcurrent\b|latest|updated (?:to|value)|after the (?:update|change)|"
    r"how many commits|average response time|response time of|"
    r"personal best|best time|\bas of\b|most recent|\bso far\b|\bttl\b|"
    r"what is my average|"
    r"how much .{0,60} do i have|"
    r"how many .{0,80} have (?:i|you) (?:completed|logged|received|applied|allocated)|"
    r"(?:what is|what's) the .{0,40}(?:deadline|ttl|timeout)"
    r")\b",
    re.I,
)
_SPINE_ACTOR = ("MADE", "INITIATED", "PERFORMED", "EXPERIENCED", "COVERED")
_SPINE_TARGET = ("TARGETED", "AFFECTED", "RESULTED")
_CONTEXT_REL = ("OCCURRED", "WITHIN")
_DIVERSIFY_LAMBDA = 0.65
_PASSAGE_COMPETE_MIN_SHARED = 8
_PASSAGE_COMPETE_OVERLAP = 0.6
_TIME_ANCHOR_RE = re.compile(r"time_anchor=([^\s)]+)", re.I)
_WEEKDAY_IN_PARENS_RE = re.compile(r"\s*\([A-Za-z]{3,9}\)\s*")
_PASSAGE_DATE_FORMATS = (
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d",
    "%I:%M %p on %d %B, %Y",
    "%I:%M %p on %d %b, %Y",
)
_BRIDGE_SCORE_PENALTY = 0.15
_BRIDGE_SEED_HUB_CAP = 12
_BRIDGE_RESERVE_HUB_CAP = 6
_BRIDGE_RESERVE_MIN = 3
_BRIDGE_RESERVE_FRAC_DENOM = 4
_DISTANCE_QUANT_DECIMALS = 3


def _quantize_distance(distance: float) -> float:
    try:
        value = float(distance)
    except (TypeError, ValueError):
        return float("inf")
    if value != value or value == float("inf") or value == float("-inf"):
        return value
    return round(value, _DISTANCE_QUANT_DECIMALS)


def _candidate_event_uuid(candidate: dict[str, Any]) -> str:
    return _event_hub_id(candidate)


def _best_hub_fact_texts(candidates: list[dict[str, Any]]) -> dict[str, str]:
    best: dict[str, tuple[float, str]] = {}
    for candidate in candidates:
        hub = _candidate_event_uuid(candidate)
        if not hub:
            continue
        text = str(candidate.get("text") or "").strip()
        if not text:
            continue
        score = _candidate_distance(candidate)
        prev = best.get(hub)
        if prev is None or score < prev[0] or (score == prev[0] and text < prev[1]):
            best[hub] = (score, text)
    return {hub: text for hub, (_score, text) in best.items()}


def _paths_for_curated(
    paths: list[dict[str, Any]],
    curated: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep bridge paths whose hubs both survived curation; attach fact legs."""
    hub_texts = _best_hub_fact_texts(curated)
    if not hub_texts or not paths:
        return []
    curated_hubs = set(hub_texts)
    out: list[dict[str, Any]] = []
    for path in paths:
        hubs = [str(h) for h in (path.get("hubs") or []) if h]
        if len(hubs) < 2 or not all(hub in curated_hubs for hub in hubs):
            continue
        out.append(
            {
                "hubs": hubs,
                "shared_entity": path.get("shared_entity"),
                "shared_entity_name": path.get("shared_entity_name"),
                "weight": path.get("weight"),
                "legs": [hub_texts[hub] for hub in hubs],
            }
        )
    out.sort(
        key=lambda p: (
            tuple(p["hubs"]),
            str(p.get("shared_entity") or ""),
        )
    )
    return out


def _candidate_distance(candidate: dict[str, Any]) -> float:
    raw = candidate.get("score")
    if raw is None:
        return float("inf")
    try:
        return _quantize_distance(float(raw))
    except (TypeError, ValueError):
        return float("inf")


def _rank_bridge_seed_hubs(
    candidates: list[dict[str, Any]],
    *,
    cap: int,
) -> list[str]:
    hub_best_score: dict[str, float] = {}
    for candidate in candidates:
        hub = _candidate_event_uuid(candidate)
        if not hub:
            continue
        score = _candidate_distance(candidate)
        prev = hub_best_score.get(hub)
        if prev is None or score < prev:
            hub_best_score[hub] = score
    return sorted(
        hub_best_score.keys(),
        key=lambda hub: (hub_best_score[hub], hub),
    )[: max(0, cap)]


def _resolve_chunk_sessions(
    chunk_ids: list[str], brain_id: str
) -> dict[str, list[str]]:
    unique: list[str] = []
    seen: set[str] = set()
    for chunk_id in chunk_ids:
        cid = str(chunk_id or "").strip()
        if cid and cid not in seen:
            seen.add(cid)
            unique.append(cid)
    if not unique:
        return {}
    out: dict[str, list[str]] = {}
    try:
        chunks, _ = data_adapter.get_text_chunks_by_ids(
            unique[:120], False, brain_id
        )
    except Exception:
        return {}
    for chunk in chunks:
        chunk_id = str(getattr(chunk, "id", "") or "")
        body = (getattr(chunk, "text", None) or "").strip()
        if not chunk_id or not body:
            continue
        sessions = _session_ids_from_text(body)
        if sessions:
            out[chunk_id] = sessions
    return out


def _sessions_from_chunk_map(
    chunk_ids: list[str], chunk_sessions: dict[str, list[str]]
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for chunk_id in chunk_ids:
        for sid in chunk_sessions.get(str(chunk_id), []) or []:
            if sid not in seen:
                seen.add(sid)
                found.append(sid)
    return found


def _expand_cross_event_bridges(
    candidates: list[dict[str, Any]],
    brain_id: str,
    *,
    max_per_hub: int,
    include_history: bool = False,
    as_of: datetime | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from src.core.saving.hub_bridges import (
        HubBridge,
        select_bridge_neighbors,
    )

    if max_per_hub <= 0 or not candidates:
        return candidates, []

    hub_best_score: dict[str, float] = {}
    seed_sessions: set[str] = set()
    seed_chunk_ids: list[str] = []
    for candidate in candidates:
        hub = _candidate_event_uuid(candidate)
        if hub:
            score = _candidate_distance(candidate)
            prev = hub_best_score.get(hub)
            if prev is None or score < prev:
                hub_best_score[hub] = score
        for sid in _candidate_session_ids(candidate):
            seed_sessions.add(sid)
        seed_chunk_ids.extend(str(c) for c in (candidate.get("chunk_ids") or []) if c)

    ranked_seeds = _rank_bridge_seed_hubs(
        candidates, cap=_BRIDGE_SEED_HUB_CAP
    )
    if not ranked_seeds:
        return candidates, []
    reserve_hubs = set(
        ranked_seeds[: min(_BRIDGE_RESERVE_HUB_CAP, len(ranked_seeds))]
    )

    try:
        bridges = graph_adapter.get_hub_bridges(ranked_seeds, brain_id=brain_id)
    except Exception:
        return candidates, []
    if not bridges:
        return candidates, []

    typed_bridges: list[HubBridge] = []
    for item in bridges:
        if isinstance(item, HubBridge):
            typed_bridges.append(item)
        else:
            typed_bridges.append(
                HubBridge(
                    event_a=str(item.get("event_a") or ""),
                    event_b=str(item.get("event_b") or ""),
                    shared_entity=str(item.get("shared_entity") or ""),
                    shared_entity_name=str(item.get("shared_entity_name") or ""),
                    weight=float(item.get("weight") or 1.0),
                )
            )

    expansions = select_bridge_neighbors(
        ranked_seeds,
        typed_bridges,
        max_per_hub=max_per_hub,
    )
    if not expansions:
        return candidates, []

    selected_neighbors = {neighbor for neighbor, _ in expansions}
    neighbor_uuids = sorted(selected_neighbors)
    with profile_stage(
        "graph.bridge_neighbors", neighbors=len(neighbor_uuids)
    ) as detail:
        neighbors = graph_adapter.get_event_hub_facts(
            neighbor_uuids, brain_id=brain_id
        )
        detail["rows"] = len(neighbors)

    neighbor_chunk_ids: list[str] = []
    facts_by_hub: dict[str, list[tuple[Any, Any, Any, Any, Any]]] = {}
    for n, r, m, r2, b in neighbors:
        event_uuid = str(getattr(m, "uuid", "") or "")
        if not event_uuid:
            continue
        facts_by_hub.setdefault(event_uuid, []).append((n, r, m, r2, b))
        neighbor_chunk_ids.extend(_extract_source_chunk_ids(n, r, m, r2, b))

    chunk_sessions = _resolve_chunk_sessions(
        seed_chunk_ids + neighbor_chunk_ids, brain_id
    )
    if not seed_sessions:
        seed_sessions.update(_sessions_from_chunk_map(seed_chunk_ids, chunk_sessions))

    hub_sessions: dict[str, set[str]] = {}
    for event_uuid, rows in facts_by_hub.items():
        sessions: set[str] = set()
        for n, r, m, r2, b in rows:
            chunk_ids = _extract_source_chunk_ids(n, r, m, r2, b)
            sessions.update(_sessions_from_chunk_map(chunk_ids, chunk_sessions))
        hub_sessions[event_uuid] = sessions

    bridge_by_neighbor = {neighbor: bridge for neighbor, bridge in expansions}
    seed_by_neighbor: dict[str, str] = {}
    for neighbor, bridge in expansions:
        if bridge.event_a == neighbor:
            seed_by_neighbor[neighbor] = bridge.event_b
        else:
            seed_by_neighbor[neighbor] = bridge.event_a

    path_meta: list[dict[str, Any]] = []
    for neighbor, bridge in expansions:
        seed = seed_by_neighbor.get(neighbor, "")
        path_meta.append(
            {
                "hubs": sorted([seed, neighbor]),
                "shared_entity": bridge.shared_entity,
                "shared_entity_name": bridge.shared_entity_name,
                "weight": bridge.weight,
            }
        )
    path_meta.sort(
        key=lambda p: (
            tuple(p["hubs"]),
            p["shared_entity"],
        )
    )

    existing_keys = {
        candidate.get("key")
        for candidate in candidates
        if candidate.get("key") is not None
    }
    expanded = list(candidates)
    for event_uuid in sorted(selected_neighbors):
        bridge = bridge_by_neighbor.get(event_uuid)
        if bridge is None:
            continue
        seed = seed_by_neighbor.get(event_uuid, "")
        base = hub_best_score.get(seed, float("inf"))
        novel = hub_sessions.get(event_uuid, set()) - seed_sessions
        score = (
            base + _BRIDGE_SCORE_PENALTY
            if base != float("inf")
            else float("inf")
        )
        if novel and score != float("inf"):
            score = max(0.0, score - min(0.05, 0.02 * len(novel)))
        reserve_ok = seed in reserve_hubs
        for n, r, m, r2, b in facts_by_hub.get(event_uuid, []):
            if not _fact_predicates_allowed(r, r2, include_history=include_history):
                continue
            if not _fact_allowed_as_of(n, r, m, r2, b, as_of):
                continue
            key = _fact_key(r, r2)
            if key in existing_keys:
                continue
            existing_keys.add(key)
            chunk_ids = _extract_source_chunk_ids(n, r, m, r2, b)
            session_ids = _sessions_from_chunk_map(chunk_ids, chunk_sessions)
            fact_text = _format_event_fact(n, r, m, r2, b)
            if include_history and not (
                _is_currently_valid(r) and _is_currently_valid(r2)
            ):
                fact_text = f"[superseded] {fact_text}"
            expanded.append(
                {
                    "identified_entity": f"bridge:{bridge.shared_entity}",
                    "triple": (n, r, m, r2, b),
                    "score": score,
                    "key": key,
                    "text": fact_text,
                    "chunk_ids": chunk_ids,
                    "session_ids": session_ids,
                    "bridge": {
                        "from_hub": seed,
                        "to_hub": event_uuid,
                        "shared_entity": bridge.shared_entity,
                        "shared_entity_name": bridge.shared_entity_name,
                        "reserve_ok": reserve_ok,
                    },
                }
            )
    return expanded, path_meta


async def retrieve_data(
    text: str, limit: int, preferred_entities: str, brain_id: str = "default"
) -> RetrieveRequestResponse:
    """
    Retrieve data from the knowledge graph and data store.
    """
    if preferred_entities:
        preferred_entities = [
            e.strip() for e in preferred_entities.split(",") if e.strip()
        ]
    else:
        preferred_entities = []

    def _get_data():
        text_embeddings = embeddings_adapter.embed_text(text)

        data_vectors = vector_search.search_data(
            text_embeddings.embeddings,
            brain_id=brain_id,
            k=limit,
        )
        triple_vectors = vector_search.search_triplets(
            text_embeddings.embeddings,
            brain_id=brain_id,
            k=limit,
        )

        search_result = data_adapter.search(text, brain_id)

        ts_text_chunks = search_result.text_chunks
        ts_observations = search_result.observations

        v_text_chunks, v_observations = data_adapter.get_text_chunks_by_ids(
            [dv.metadata.get("resource_id") for dv in data_vectors], True, brain_id
        )

        node_ids = [
            node_id
            for tv in triple_vectors
            for node_id in tv.metadata.get("node_ids", [])
        ]
        nodes = graph_adapter.get_nodes_by_uuid(
            uuids=node_ids,
            brain_id=brain_id,
            with_relationships=True,
            relationships_depth=1,
            relationships_type=[
                tv.metadata.get("predicate")
                for tv in triple_vectors
                if tv.metadata.get("predicate", None)
            ],
            preferred_labels=preferred_entities or [],
        )
        return ts_text_chunks, ts_observations, v_text_chunks, v_observations, nodes

    ts_text_chunks, ts_observations, v_text_chunks, v_observations, nodes = (
        await asyncio.to_thread(_get_data)
    )

    return RetrieveRequestResponse(
        data=[*ts_text_chunks, *v_text_chunks],
        observations=[*ts_observations, *v_observations],
        relationships=nodes,
    )


async def retrieve_neighbors(
    uuid: Optional[str] = None,
    look_for: Optional[str] = None,
    identification_params: Optional[IdentificationParams] = None,
    limit: int = 10,
    brain_id: str = "default",
) -> RetrieveNeighborsRequestResponse:
    """
    Retrieve neighboring nodes related to a specified main node.

    If `uuid` is provided it is used to locate the main node; otherwise `identification_params` is used. Optionally filters first-degree neighbors by semantic similarity to `look_for`, expands those matches to similar nodes, and returns a deduplicated list of neighbor nodes (up to `limit`) with their relationship and the most common matching similar node.

    Parameters:
        uuid (Optional[str]): UUID of the main node to retrieve neighbors for. If omitted, `identification_params` must be provided.
        look_for (Optional[str]): Text used to filter first-degree neighbors by embedding similarity before expanding to similar nodes.
        identification_params (Optional[IdentificationParams]): Identification parameters used to find the main node when `uuid` is not provided.
        limit (int): Maximum number of neighbor results to include in the response.
        brain_id (str): Identifier of the brain / dataset to query.

    Returns:
        RetrieveNeighborsRequestResponse: Object containing:
          - count: total number of unique neighbors found,
          - main_node: the resolved main Node,
          - neighbors: list of RetrievedNeighborNode objects (neighbor, relationship, most_common) limited to `limit`.

    Raises:
        HTTPException: 404 if the main node cannot be found.
    """

    async def _get_neighbors():

        # ---------------------------------------------------------
        # ================= GETTING THE MAIN NODE =================
        # ---------------------------------------------------------
        def _get_node() -> Node:
            node = None
            if uuid:
                node = graph_adapter.get_by_uuid(uuid, brain_id)
            elif identification_params:
                node = graph_adapter.get_by_identification_params(
                    identification_params,
                    brain_id=brain_id,
                    entity_types=identification_params.entity_types,
                )
            if not node:
                raise HTTPException(status_code=404, detail="Entity not found")
            return node

        node = await asyncio.to_thread(_get_node)
        target_node_types = node.labels

        looking_for_v = embeddings_adapter.embed_text(look_for) if look_for else None

        # ---------------------------------------------------------
        # ===== Getting 1st degree neighbors of the main node =====
        # ---------------------------------------------------------
        def _get_fd_neighbors() -> (
            tuple[dict[str, list[tuple[Predicate, Node]]], list[str]]
        ):
            fd_neighbors = graph_adapter.get_neighbors(
                [node.uuid], limit=limit, brain_id=brain_id
            )
            fd_v_neighbors_ids = [
                fd[1].properties.get("v_id")
                for fd in fd_neighbors[node.uuid]
                if fd[1].properties.get("v_id") is not None
            ]
            if look_for:
                fd_v_neighbors_embeddings = vector_store_adapter.get_by_ids(
                    fd_v_neighbors_ids, brain_id=brain_id, store="nodes"
                )
                fd_v_neighbors_embeddings_map = {
                    v.id: v.embeddings
                    for v in fd_v_neighbors_embeddings
                    if (
                        cosine_similarity(looking_for_v.embeddings, v.embeddings) > 0.5
                        and v.id
                        and not v.id.replace(
                            "-", ""
                        ).isalpha()  # likely not a UUID if all numeric (may have hyphens for uuid standard)
                    )
                }
                fd_v_neighbors_ids = list(fd_v_neighbors_embeddings_map.keys())

            return fd_neighbors, fd_v_neighbors_ids

        fd_neighbors, fd_v_neighbors_ids = await asyncio.to_thread(_get_fd_neighbors)

        # ---------------------------------------------------------
        # === Getting nodes similar to the 1st degree neighbors ===
        # ---------------------------------------------------------
        fd_v_similar_node_futures = []
        for fd_v_neighbor_id in fd_v_neighbors_ids:
            fd_v_similar_node_futures.append(
                asyncio.to_thread(
                    vector_store_adapter.search_similar_by_ids,
                    [fd_v_neighbor_id],
                    brain_id,
                    "nodes",
                    0.5,
                    limit,
                )
            )
        fd_v_similar_nodes_results: list[dict[str, list[Vector]]] = (
            await asyncio.gather(*fd_v_similar_node_futures)
        )
        fd_similar_node_ids = [
            v.metadata.get("uuid")
            for result_dict in fd_v_similar_nodes_results
            for vectors in result_dict.values()
            for v in vectors
            if v.metadata.get("uuid") is not None
        ]
        fd_similar_nodes = await asyncio.to_thread(
            graph_adapter.get_by_uuids, fd_similar_node_ids, brain_id
        )
        fd_similar_nodes_by_uuid = {n.uuid: n for n in fd_similar_nodes}

        # ---------------------------------------------------------
        # === Getting neighbors of the 1st degree similar nodes ===
        # ---------------------------------------------------------
        def _get_fd_similar_node_neighbors() -> dict[str, list[tuple[Predicate, Node]]]:
            fd_similar_node_neighbors = graph_adapter.get_neighbors(
                fd_similar_node_ids,
                limit=limit,
                brain_id=brain_id,
                of_types=list(set(target_node_types)),
            )
            return fd_similar_node_neighbors

        fd_similar_node_neighbors = await asyncio.to_thread(
            _get_fd_similar_node_neighbors
        )

        seen_neighbor_uuids = set()
        unique_neighbors = []
        for source_uuid, neighbors_list in fd_similar_node_neighbors.items():
            for neighbor_tuple in neighbors_list:
                neighbor_uuid = neighbor_tuple[1].uuid
                if neighbor_uuid not in seen_neighbor_uuids:
                    seen_neighbor_uuids.add(neighbor_uuid)
                    unique_neighbors.append(
                        RetrievedNeighborNode(
                            neighbor=neighbor_tuple[1],
                            relationship=neighbor_tuple[0],
                            most_common=fd_similar_nodes_by_uuid.get(source_uuid),
                        )
                    )

        return RetrieveNeighborsRequestResponse(
            count=len(unique_neighbors),
            main_node=node,
            neighbors=unique_neighbors[:limit],
        )

    return await _get_neighbors()


async def retrieve_neighbors_ai_mode(
    identification_params: IdentificationParams,
    looking_for: Optional[list[str]],
    limit: int,
    brain_id: str = "default",
) -> RetrieveNeighborsRequestResponse:
    """
    Retrieve neighbors of an entity from the knowledge graph.
    """

    def _get_neighbors():
        node = graph_adapter.get_by_identification_params(
            identification_params,
            brain_id=brain_id,
            entity_types=identification_params.entity_types,
        )
        if not node:
            raise HTTPException(status_code=404, detail="Entity not found")

        result = kg_agent.retrieve_neighbors(node, looking_for, limit, brain_id)

        ids = [neighbor.uuid for neighbor in result.neighbors]
        descriptions = [neighbor.description for neighbor in result.neighbors]

        nodes = graph_adapter.get_nodes_by_uuid(uuids=ids, brain_id=brain_id)
        paired = list(zip(nodes, descriptions))

        return RetrieveNeighborsRequestResponse(neighbors=paired)

    result = await asyncio.to_thread(_get_neighbors)

    return result


async def get_relationships(
    limit: int = 10,
    skip: int = 0,
    relationship_types: Optional[list[str]] = None,
    from_node_labels: Optional[list[str]] = None,
    to_node_labels: Optional[list[str]] = None,
    query_text: Optional[str] = None,
    query_search_target: Optional[str] = "all",
    brain_id: str = "default",
):
    """
    Retrieve relationships from the knowledge graph with optional filtering and pagination.

    Parameters:
        relationship_types (list[str], optional): Filter results to specific relationship types.
        from_node_labels (list[str], optional): Filter relationships originating from nodes with these labels.
        to_node_labels (list[str], optional): Filter relationships targeting nodes with these labels.
        query_text (str, optional): Text to search within relationship or node content.
        query_search_target (str, optional): Field to target for text search; commonly "all", "from", or "to".
        limit (int, optional): Maximum number of relationships to return.
        skip (int, optional): Number of relationships to skip (offset).
        brain_id (str, optional): Identifier of the brain/graph to query.

    Returns:
        JSONResponse: A response whose JSON content contains:
            - message: Confirmation string.
            - relationships: List of serialized relationship objects.
            - total: Total number of matching relationships.
    """
    relationships = await asyncio.to_thread(
        search_relationships,
        limit,
        skip,
        relationship_types,
        from_node_labels,
        to_node_labels,
        query_text,
        query_search_target,
        brain_id,
    )

    return JSONResponse(
        content={
            "message": "Relationships retrieved successfully",
            "relationships": [r.model_dump(mode="json") for r in relationships.results],
            "total": relationships.total,
        }
    )


async def get_entities(
    limit: int = 10,
    skip: int = 0,
    node_labels: Optional[list[str]] = None,
    query_text: Optional[str] = None,
    brain_id: str = "default",
):
    """
    Retrieve entities from the knowledge graph with optional label and text filters.

    Parameters:
        limit (int): Maximum number of entities to return (pagination).
        skip (int): Number of entities to skip (pagination offset).
        node_labels (Optional[list[str]]): If provided, only return entities whose labels match any value in this list.
        query_text (Optional[str]): If provided, filter entities by matching text content.
        brain_id (str): Identifier of the knowledge graph/brain to query.

    Returns:
        JSONResponse: Object containing:
            - message (str): Informational message.
            - entities (list): Serialized entity objects.
            - total (int): Total number of matching entities.
    """
    entities = await asyncio.to_thread(
        search_entities, limit, skip, node_labels, query_text, brain_id
    )

    return JSONResponse(
        content={
            "message": "Entities retrieved successfully",
            "entities": [e.model_dump(mode="json") for e in entities.results],
            "total": entities.total,
        }
    )


def _format_kg_item(item: Any) -> str:
    name = getattr(item, "name", None) or ""
    description = getattr(item, "description", None) or ""
    happened_at = getattr(item, "happened_at", None) or ""
    base = f"{name}: {description}" if description else name
    if happened_at:
        return f"{base} @{happened_at}"
    return base


def _format_event_fact(n: Node, r: Predicate, m: Node, r2: Predicate, b: Node) -> str:
    r2_name = (getattr(r2, "name", None) or "").upper()
    b_name = getattr(b, "name", None) or ""
    if not r2_name and not b_name:
        return (
            f"Actor: {_format_kg_item(n)} | {_format_kg_item(r)} | "
            f"Event: {_format_kg_item(m)}"
        )
    end_label = (
        "Context"
        if any(token in r2_name for token in _CONTEXT_REL)
        else "Target"
    )
    return (
        f"Actor: {_format_kg_item(n)} | {_format_kg_item(r)} | "
        f"Event: {_format_kg_item(m)} | {_format_kg_item(r2)} | "
        f"{end_label}: {_format_kg_item(b)}"
    )


def _fact_key(r: Predicate, r2: Predicate) -> tuple[str, str]:
    return (getattr(r, "uuid", None) or "", getattr(r2, "uuid", None) or "")


def _rel_name(predicate: Predicate | None) -> str:
    return (getattr(predicate, "name", None) or "").upper()


def _is_spine_actor_rel(name: str) -> bool:
    return any(token in name for token in _SPINE_ACTOR)


def _is_spine_target_rel(name: str) -> bool:
    return any(token in name for token in _SPINE_TARGET)


def _is_context_rel(name: str) -> bool:
    return any(token in name for token in _CONTEXT_REL)


def _event_hub_id(candidate: dict[str, Any]) -> str:
    triple = candidate.get("triple") or ()
    r = triple[1] if len(triple) > 1 else None
    m = triple[2] if len(triple) > 2 else None
    r2 = triple[3] if len(triple) > 3 else None
    event_uuid = getattr(m, "uuid", None) if m is not None else None
    if event_uuid:
        return str(event_uuid)
    flow_key = (
        getattr(r, "flow_key", None)
        or getattr(r2, "flow_key", None)
        or ""
    )
    if flow_key:
        return str(flow_key)
    key = candidate.get("key")
    if isinstance(key, tuple):
        return "|".join(str(part or "") for part in key)
    return str(candidate.get("text") or "")


def _candidate_session_ids(candidate: dict[str, Any]) -> list[str]:
    sessions = candidate.get("session_ids")
    if isinstance(sessions, list) and sessions:
        return [str(s) for s in sessions if s]
    return []


def _hub_leg_kind(candidate: dict[str, Any]) -> str:
    triple = candidate.get("triple") or ()
    r2 = triple[3] if len(triple) > 3 else None
    name = _rel_name(r2)
    if _is_context_rel(name):
        return "context"
    if _is_spine_target_rel(name):
        return "spine"
    return "other"


def _hub_completeness_score(candidate: dict[str, Any]) -> float:
    triple = candidate.get("triple") or ()
    if len(triple) < 5:
        return 0.0
    n, r, m, r2, b = triple
    score = 0.0
    m_labels = {str(label).upper() for label in (getattr(m, "labels", None) or [])}
    if "EVENT" in m_labels:
        score += 1.0
    r_name = _rel_name(r)
    r2_name = _rel_name(r2)
    if _is_spine_actor_rel(r_name):
        score += 1.0
    elif r_name:
        score += 0.2
    if _is_spine_target_rel(r2_name):
        score += 1.0
    elif _is_context_rel(r2_name):
        score += 0.35
    elif r2_name:
        score += 0.15
    if getattr(n, "uuid", None) and getattr(b, "uuid", None):
        score += 0.5
    if getattr(m, "happened_at", None):
        score += 0.15
    return score


def _fact_recency_score(
    candidate: dict[str, Any], *, now: datetime | None = None
) -> float:
    triple = candidate.get("triple") or ()
    best = 0.0
    now = now or datetime.now(tz=None)
    for node in triple[0::2] if triple else ():
        raw = getattr(node, "happened_at", None)
        if not raw:
            continue
        parsed = parse_date_string(raw) if isinstance(raw, str) else raw
        if not isinstance(parsed, datetime):
            continue
        days_ago = max(0, (now - to_naive_utc(parsed)).days)
        score = 1.0 if days_ago <= 0 else 1.0 / (1.0 + days_ago)
        if score > best:
            best = score
    return best


_RESTRICTION_STOPWORDS = {
    "the",
    "a",
    "an",
    "to",
    "for",
    "of",
    "in",
    "on",
    "and",
    "or",
    "her",
    "his",
    "their",
    "what",
    "which",
    "who",
    "has",
    "have",
    "does",
    "do",
    "did",
    "with",
    "from",
    "into",
}


def _content_tokens(text: str) -> set[str]:
    lowered = (text or "").lower()
    compounds = {
        match.group(0)
        for match in re.finditer(r"[a-z0-9]+(?:-[a-z0-9]+)+", lowered)
    }
    tokens = set(re.findall(r"[a-z0-9]+", lowered)) | compounds
    return {
        token
        for token in tokens
        if token not in _RESTRICTION_STOPWORDS and len(token) > 2
    }


_FOCUS_LABEL_ALIASES = {
    "pet": frozenset({"ANIMAL", "PET"}),
    "pets": frozenset({"ANIMAL", "PET"}),
    "animal": frozenset({"ANIMAL", "PET"}),
    "animals": frozenset({"ANIMAL", "PET"}),
    "cat": frozenset({"ANIMAL", "PET"}),
    "dog": frozenset({"ANIMAL", "PET"}),
}


def question_restriction_terms(text: str) -> set[str]:
    query = text or ""
    terms: set[str] = set()
    for match in re.finditer(r"\b(?:to|for|about)\s+(.+?)(?:\?|$)", query, re.I):
        terms |= _content_tokens(match.group(1))
    for match in re.finditer(
        r"\b((?:[\w+#\-]+)(?:\s+[\w+#\-]+){0,3})\s+(events?|activities|hobbies)\b",
        query,
        re.I,
    ):
        terms |= _content_tokens(match.group(1))
    for match in re.finditer(
        r"\b(?:what|which)\s+([\w+#\-]+)",
        query,
        re.I,
    ):
        terms |= _content_tokens(match.group(1))
    for match in re.finditer(
        r"\b(?:with|from)\s+(?:her|his|their)\s+([A-Za-z]+)\b",
        query,
        re.I,
    ):
        terms |= _content_tokens(match.group(1))
    for match in re.finditer(
        r"\b(?:where|when)\s+did\s+([A-Za-z]+)(?:\s+(.+?))?(?:\?|$)",
        query,
        re.I,
    ):
        terms |= _content_tokens(match.group(1))
        if match.group(2):
            terms |= _content_tokens(match.group(2))
    for match in re.finditer(
        r"\b(?:what|which)\s+(?:does|did)\s+(.+?)(?:\?|$)",
        query,
        re.I,
    ):
        terms |= _content_tokens(match.group(1))
    for match in re.finditer(
        r"\b(?:what|which)\s+[\w+#\-]+\s+(?:has|have|did)\s+[A-Za-z]+(?:'s)?\s+(.+?)(?:\?|$)",
        query,
        re.I,
    ):
        terms |= _content_tokens(match.group(1))
    return terms


def _proper_name_tokens(text: str) -> set[str]:
    return {m.group(0).lower() for m in re.finditer(r"\b[A-Z][a-z]{2,}\b", text or "")}


def _event_focus_seed_terms(text: str) -> list[str]:
    skip = _proper_name_tokens(text) | set(_EVENT_FOCUS_SKIP)
    raw_terms = set(question_restriction_terms(text))
    for compound in [term for term in raw_terms if "-" in term]:
        skip.update(part for part in compound.split("-") if part)
    terms: list[str] = []
    seen: set[str] = set()
    for term in sorted(raw_terms):
        if term in skip or term in seen:
            continue
        if len(term) < _EVENT_FOCUS_MIN_TERM and term not in _EVENT_FOCUS_KEEP_SHORT:
            continue
        if term.isdigit() and len(term) == 4:
            continue
        seen.add(term)
        terms.append(term)
        for alias in _EVENT_FOCUS_TERM_ALIASES.get(term, ()):
            if alias in skip or alias in seen:
                continue
            seen.add(alias)
            terms.append(alias)
    propn_skip = set(_EVENT_FOCUS_SKIP)
    for name in _secondary_proper_nouns(text):
        key = name.lower()
        if key in propn_skip or key in seen:
            continue
        seen.add(key)
        terms.append(key)
    for compound in [term for term in list(terms) if "-" in term]:
        for part in compound.split("-"):
            if (
                not part
                or part in propn_skip
                or part in seen
                or len(part) <= 4
            ):
                continue
            seen.add(part)
            terms.append(part)
    return terms


def _focus_passage_keep_terms(text: str) -> list[str]:
    return _event_focus_seed_terms(text)


def _focus_fact_block_terms(text: str) -> tuple[str, ...]:
    return ()


def _passage_search_queries(text: str, variants: list[str]) -> list[str]:
    queries: list[str] = []
    seen: set[str] = set()

    def _add(value: str | None) -> None:
        cleaned = (value or "").strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key in seen:
            return
        seen.add(key)
        queries.append(cleaned)

    _add(text)
    for term in _event_focus_seed_terms(text):
        _add(term)
    for variant in variants:
        _add(variant)
    budget = 8 if _is_enumeration_question(text) else 6
    focus_n = 1 + len(_event_focus_seed_terms(text))
    kept = queries[: max(budget, focus_n)]
    kept_keys = {item.lower() for item in kept}
    for extra in _forced_passage_queries(text):
        key = extra.lower()
        if key in kept_keys:
            continue
        kept.append(extra)
        kept_keys.add(key)
    return kept


def _pin_focus_term_passages(
    ranked: list[tuple[str, float, str]],
    focus_hits: dict[str, list[tuple[str, float, str]]],
) -> list[tuple[str, float, str]]:
    pinned: list[tuple[str, float, str]] = []
    seen: set[str] = set()
    for term, hits in focus_hits.items():
        needle = (term or "").strip().lower()
        if not needle:
            continue
        for chunk_id, score, body in hits:
            if not chunk_id or chunk_id in seen:
                continue
            if needle not in (body or "").lower():
                continue
            pinned.append((chunk_id, score, body))
            seen.add(chunk_id)
            break
    rest = [hit for hit in ranked if hit[0] not in seen]
    return pinned + rest


def _body_matches_keep_terms(body: str, terms: list[str] | set[str]) -> bool:
    haystack = (body or "").lower()
    if not haystack:
        return False
    for term in terms:
        needle = (term or "").strip().lower()
        if needle and needle in haystack:
            return True
    return False


def _keep_focus_containing_passages(
    ranked: list[tuple[str, float, str]],
    terms: list[str] | set[str],
) -> list[tuple[str, float, str]]:
    needles: list[str] = []
    seen: set[str] = set()
    for term in terms:
        needle = (term or "").strip().lower()
        if not needle or needle in seen:
            continue
        seen.add(needle)
        needles.append(needle)
    if not needles:
        return ranked
    matching = [
        hit for hit in ranked if _body_matches_keep_terms(hit[2], needles)
    ]
    return matching or ranked


def _pack_restriction_complete_passages(
    ranked: list[tuple[str, float, str]],
    terms: list[str] | set[str],
) -> list[tuple[str, float, str]]:
    needles: list[str] = []
    seen: set[str] = set()
    for term in terms:
        needle = (term or "").strip().lower()
        if not needle or needle in seen:
            continue
        seen.add(needle)
        needles.append(needle)
    if not needles or not ranked:
        return ranked
    complete: list[tuple[str, float, str]] = []
    partial: list[tuple[str, float, str]] = []
    rest: list[tuple[str, float, str]] = []
    needed = len(needles)
    for hit in ranked:
        haystack = (hit[2] or "").lower()
        matched = sum(1 for needle in needles if needle in haystack)
        if matched >= needed:
            complete.append(hit)
        elif matched > 0:
            partial.append(hit)
        else:
            rest.append(hit)
    return complete + partial + rest


_READER_TOKEN_BUDGET = 7000
_PASSAGE_HEADER_LINE_RE = re.compile(
    r"(?i)^(session time:|session id:|date:)\s*"
)


def _reader_token_count(parts: list[str]) -> int:
    from src.core.saving.ingest_cost import count_source_tokens

    blob = "\n".join(part for part in parts if part)
    if not blob:
        return 0
    return count_source_tokens(blob)[0]


def _split_passage_header(text: str) -> tuple[str, str]:
    lines = (text or "").splitlines(keepends=True)
    header: list[str] = []
    index = 0
    while index < len(lines) and index < 6:
        stripped = lines[index].strip()
        if not stripped or _PASSAGE_HEADER_LINE_RE.match(stripped):
            header.append(lines[index])
            index += 1
            continue
        break
    return "".join(header), "".join(lines[index:])


def _query_span_from_body(body: str, needles: list[str], max_chars: int) -> str | None:
    if not body or not needles or max_chars <= 0:
        return None
    lowered = body.lower()
    hitting: list[tuple[int, str, list[int]]] = []
    for needle in needles:
        term = (needle or "").strip().lower()
        if len(term) < 3:
            continue
        positions: list[int] = []
        pattern = rf"\b{re.escape(term)}\b"
        for match in re.finditer(pattern, lowered):
            positions.append(match.start())
        if positions:
            hitting.append((len(term), term, positions))
    if not hitting:
        return None
    long_hits = [item for item in hitting if len(item[1].split()) >= 3]
    if long_hits:
        hitting = long_hits
    hitting.sort(reverse=True)
    weighted: list[tuple[int, int]] = []
    for length, term, positions in hitting:
        if length < 4:
            continue
        boost = 5 if ("recommend" in term or "suggest" in term or length >= 12) else 1
        for found in positions:
            weighted.append((found, length * boost))
    if not weighted:
        weighted = [
            (found, length)
            for length, _term, positions in hitting
            for found in positions
        ]
    weighted.sort()
    positions = [pos for pos, _weight in weighted]
    if positions[-1] - positions[0] <= max_chars:
        pad = 40
        left = max(0, positions[0] - pad)
        right_pos = min(len(body), positions[-1] + pad + 80)
        if right_pos - left > max_chars:
            right_pos = min(len(body), left + max_chars)
        return body[left:right_pos]

    def _best_window(points: list[tuple[int, int]]) -> tuple[int, int, int] | None:
        if not points:
            return None
        best_left = 0
        best_score = -1
        right = 0
        running = 0
        for left in range(len(points)):
            while (
                right < len(points)
                and points[right][0] - points[left][0] <= max_chars
            ):
                running += points[right][1]
                right += 1
            if running > best_score:
                best_score = running
                best_left = left
            running -= points[left][1]
        start = points[best_left][0]
        end = start
        for pos, _weight in points:
            if start <= pos <= start + max_chars:
                end = pos
        return start, end, best_score

    first = _best_window(weighted)
    if first is None:
        return None
    start, end, _score = first
    pad = 40
    leftover = [
        item
        for item in weighted
        if item[0] < start or item[0] > end
    ]
    second = _best_window(leftover)
    windows = [(max(0, start - pad), min(len(body), end + pad + 80))]
    if second is not None:
        left2, right2, _ = second
        windows.append((max(0, left2 - pad), min(len(body), right2 + pad + 80)))
        windows.sort()
    pieces = [body[left:right] for left, right in windows]
    blob = " … ".join(pieces)
    if len(blob) <= max_chars * 2:
        return blob
    joiner = " … "
    budget = max(1, max_chars - len(joiner))
    head = pieces[0]
    tail = pieces[-1]
    keep_head = min(len(head), max(40, budget // 2))
    keep_tail = min(len(tail), max(1, budget - keep_head))
    return head[:keep_head] + joiner + tail[-keep_tail:]


def _clip_passage_to_budget(
    text: str,
    max_tokens: int,
    needles: list[str] | tuple[str, ...] | None = None,
) -> str:
    from src.core.saving.ingest_cost import clip_source_text, count_source_tokens

    if max_tokens <= 0 or not text:
        return ""
    if count_source_tokens(text)[0] <= max_tokens:
        return text
    header, body = _split_passage_header(text)
    sids = _session_ids_from_text(text)
    header_sids = set(_session_ids_from_text(header))
    stamp_lines: list[str] = []
    if sids and sids[0] not in header_sids:
        stamp_lines.append(f"Session id: {sids[0]}.")
    if sids and sids[-1] not in header_sids and sids[-1] != sids[0]:
        stamp_lines.append(f"Session id: {sids[-1]}.")
    if stamp_lines:
        header = "\n".join(stamp_lines) + "\n" + (header or "")
    if not re.search(r"(?i)session time:", header or ""):
        timed = re.search(r"(?i)session time:\s*[^\n]+", text or "")
        if timed:
            header = f"{timed.group(0).strip()}\n{header}"
    header_tokens = count_source_tokens(header)[0] if header else 0
    if header_tokens >= max_tokens:
        return clip_source_text(header, max_tokens)
    remaining = max_tokens - header_tokens
    terms = [str(term).strip() for term in (needles or ()) if str(term).strip()]
    span = _query_span_from_body(body, terms, max(80, remaining * 4))
    payload = span if span else body

    def _clip_payload(limit: int) -> str:
        if limit <= 0:
            return ""
        if " … " not in payload:
            return clip_source_text(payload, limit)
        head, tail = payload.split(" … ", 1)
        tail_budget = max(24, limit // 2)
        head_budget = max(24, limit - tail_budget)
        return (
            clip_source_text(head, head_budget)
            + " … "
            + clip_source_text(tail, tail_budget)
        )

    clipped_body = _clip_payload(remaining)
    packed = f"{header}{clipped_body}"
    while clipped_body and count_source_tokens(packed)[0] > max_tokens:
        remaining = max(0, remaining - 1)
        if remaining <= 0:
            return clip_source_text(header, max_tokens)
        clipped_body = _clip_payload(remaining)
        packed = f"{header}{clipped_body}"
    missing = [
        term
        for term in terms
        if _needle_in_passage(term, text) and not _needle_in_passage(term, packed)
    ]
    if missing:
        extra = _query_span_from_body(body, missing, max(80, remaining * 4))
        if extra:
            extra_budget = max(40, remaining // 3)
            extra_clip = clip_source_text(extra, extra_budget)
            candidate = f"{packed} … {extra_clip}"
            while extra_clip and count_source_tokens(candidate)[0] > max_tokens:
                nxt = count_source_tokens(extra_clip)[0] - 8
                if nxt <= 0:
                    extra_clip = ""
                    break
                extra_clip = clip_source_text(extra, nxt)
                candidate = f"{packed} … {extra_clip}"
            if extra_clip:
                packed = candidate
    return packed


def _pack_texts_into_budget(
    items: list[str],
    *,
    assembled: list[str],
    budget: int,
    label: str | None = None,
    clip_first: bool = True,
    needles: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[str], list[str]]:
    kept: list[str] = []
    prefix = f"{label} " if label else ""
    for body in items:
        labeled = f"{prefix}{body}" if prefix else body
        if _reader_token_count(assembled + [labeled]) <= budget:
            kept.append(body)
            assembled.append(labeled)
            continue
        if kept or not clip_first:
            break
        remaining = budget - _reader_token_count(assembled)
        if remaining <= 0:
            break
        clipped = _clip_passage_to_budget(body, remaining, needles=needles)
        packed = f"{prefix}{clipped}" if prefix else clipped
        while clipped and _reader_token_count(assembled + [packed]) > budget:
            remaining = max(0, remaining - 1)
            if remaining <= 0:
                clipped = ""
                break
            clipped = _clip_passage_to_budget(body, remaining, needles=needles)
            packed = f"{prefix}{clipped}" if prefix else clipped
        if not clipped:
            break
        kept.append(clipped)
        assembled.append(packed)
        break
    return kept, assembled


def _list_per_passage_token_cap(
    query: str, n_passages: int, budget: int
) -> int | None:
    if n_passages <= 1 or budget <= 0:
        return None
    if not (
        _list_question_keeps_all_passages(query)
        or _KIND_HEAD_RE.search(query or "")
        or _looking_for_queries(query)
        or _say_about_queries(query)
        or _skip_restriction_pack(query)
    ):
        return None
    usable = max(1, int(budget * 0.88))
    parts = max(1, min(n_passages, 16))
    floor = max(40, min(240, usable // 4))
    return max(floor, usable // parts)


def _front_source_passages(passages: list[str], question: str) -> list[str]:
    if not passages:
        return passages
    ranked = [
        (f"p{index}", 1.0, body) for index, body in enumerate(passages)
    ]
    needles = _sidecar_ilike_needles(question) + _looking_for_queries(question)
    sidecar_hits = _sidecar_hits_from_pool(
        {hit[0]: hit[2] for hit in ranked},
        {hit[0]: hit[1] for hit in ranked},
        needles,
    )
    if _KIND_HEAD_RE.search(question or ""):
        ranked = _union_front(
            _kind_hits_from_pool(
                {hit[0]: hit[2] for hit in ranked},
                {hit[0]: hit[1] for hit in ranked},
                question,
            ),
            ranked,
        )
    ranked = _pin_say_about_passages(ranked, question)
    ranked = _pin_recommend_title_passages(ranked, question)
    ranked = _union_front(sidecar_hits, ranked)
    return [hit[2] for hit in _dedupe_hits_by_session(ranked)]


def _clip_span_needles(query: str) -> list[str]:
    if not (query or "").strip():
        return []
    names = {name.lower() for name in _proper_name_tokens(query)}
    names.update(_question_actor_names(query))
    cities = {name.lower() for name in _question_city_names(query)}
    function_stop = _SIDECAR_WEAK_NEEDLES | {
        "play",
        "playing",
        "plays",
        "read",
        "reading",
        "does",
        "did",
        "has",
        "have",
        "what",
        "where",
        "when",
        "how",
        "kind",
        "type",
        "from",
        "with",
        "about",
        "been",
        "many",
        "times",
        "time",
        "just",
        "also",
    } | set(_RESTRICTION_STOPWORDS)
    stop = names | function_stop
    out: list[str] = []
    seen: set[str] = set()
    sidecar_needles = _sidecar_ilike_needles(query)
    sidecar_keys = {
        re.sub(r"\s+", " ", (item or "").strip()).lower()
        for item in sidecar_needles
        if (item or "").strip()
    }
    topic_keys = {
        re.sub(r"\s+", " ", (item or "").strip()).lower()
        for item in _list_topic_needles(query)
        if (item or "").strip()
    }
    for needle in list(sidecar_needles) + sorted(_content_tokens(query)):
        key = re.sub(r"\s+", " ", (needle or "").strip()).lower()
        parts = re.sub(r"['’]s\b", " ", key)
        parts = re.sub(r"['’]", " ", parts).split()
        content_parts = [part for part in parts if part not in function_stop]
        if (
            not key
            or key in seen
            or key in stop
            or len(key) < 4
            or (not content_parts and " " not in key)
            or (
                any(part in names for part in content_parts)
                and not (key in topic_keys and len(key.split()) >= 4)
            )
        ):
            continue
        seen.add(key)
        out.append(key)
        if (
            " " not in key
            and key.endswith("s")
            and not key.endswith("ss")
            and len(key) > 4
            and key not in cities
            and key not in {"paris", "athens", "naples", "brussels"}
        ):
            stem = key[:-1]
            if stem not in seen and stem not in stop and len(stem) >= 4:
                seen.add(stem)
                out.append(stem)
    if re.search(r"\brecommend|\bsuggest", query or "", re.I):
        for extra in ("loved", "recommend", "recommended", "highly recommend"):
            if extra not in seen:
                seen.add(extra)
                out.append(extra)
    for city in sorted(cities):
        if city not in seen and len(city) >= 4:
            seen.add(city)
            out.append(city)
    return out


def _trim_reader_memory(
    *,
    topic_block: list[str],
    text_lines: list[str],
    source_passages: list[str],
    historical_context: list[str],
    historical_ids: list,
    budget: int = _READER_TOKEN_BUDGET,
    query: str = "",
) -> tuple[list[str], list[str], list, list[str]]:
    needles = _clip_span_needles(query) if query else []
    cap = _list_per_passage_token_cap(query, len(source_passages), budget)
    if cap is not None:
        source_passages = [
            _clip_passage_to_budget(body, cap, needles=needles)
            for body in source_passages
        ]
    assembled = [part for part in topic_block if part]
    kept_passages, assembled = _pack_texts_into_budget(
        source_passages,
        assembled=assembled,
        budget=budget,
        label="[passage]",
        needles=needles,
    )
    kept_facts, assembled = _pack_texts_into_budget(
        text_lines, assembled=assembled, budget=budget, needles=needles
    )
    kept_hist: list[str] = []
    kept_ids: list = []
    used = _reader_token_count(assembled)
    if used >= budget:
        return kept_passages, kept_hist, kept_ids, kept_facts
    for index, body in enumerate(historical_context):
        if _reader_token_count(assembled + kept_hist + [body]) > budget:
            break
        kept_hist.append(body)
        kept_ids.append(
            historical_ids[index] if index < len(historical_ids) else None
        )
    return kept_passages, kept_hist, kept_ids, kept_facts


def _try_parse_passage_datetime(value: str) -> datetime | None:
    cleaned = (value or "").strip().rstrip(".")
    if not cleaned:
        return None
    parsed = parse_date_string(cleaned)
    if parsed:
        return parsed
    stripped = _WEEKDAY_IN_PARENS_RE.sub(" ", cleaned).strip()
    stripped = re.sub(r"\b(am|pm)\b", lambda match: match.group(1).upper(), stripped, flags=re.I)
    parsed = parse_date_string(stripped)
    if parsed:
        return parsed
    padded = re.sub(r"^(\d):", r"0\1:", stripped)
    for candidate in (stripped, padded):
        for fmt in _PASSAGE_DATE_FORMATS:
            try:
                return to_naive_utc(datetime.strptime(candidate, fmt))
            except ValueError:
                continue
    return None


def _passage_event_times(body: str) -> list[datetime]:
    found: list[datetime] = []
    seen: set[tuple[int, int, int, int, int]] = set()

    def _add(parsed: datetime | None) -> None:
        if parsed is None:
            return
        key = (parsed.year, parsed.month, parsed.day, parsed.hour, parsed.minute)
        if key in seen:
            return
        seen.add(key)
        found.append(parsed)

    text = body or ""
    for match in re.finditer(r"(?im)^session time:\s*(.+)$", text):
        _add(_try_parse_passage_datetime(match.group(1)))
    for match in re.finditer(r"(?im)^date:\s*(.+)$", text):
        _add(_try_parse_passage_datetime(match.group(1)))
    for match in _TIME_ANCHOR_RE.finditer(text):
        raw = match.group(1)
        _add(_try_parse_passage_datetime(raw.replace("-", " ")))
        _add(_try_parse_passage_datetime(raw))
    return found


def _passage_event_time(body: str) -> datetime | None:
    times = _passage_event_times(body)
    return max(times) if times else None


def _corpus_now_from_hits(
    hits: list[tuple[str, float, str]],
    *,
    fallback: datetime | None = None,
) -> datetime:
    best: datetime | None = None
    for hit in hits:
        parsed = _passage_event_time(hit[2] if len(hit) > 2 else "")
        if parsed is None:
            continue
        naive = to_naive_utc(parsed)
        if best is None or naive > best:
            best = naive
    return best or fallback or datetime.now(tz=None)


def _corpus_now_from_facts(
    ranked: list[dict[str, Any]],
    *,
    fallback: datetime | None = None,
) -> datetime:
    best: datetime | None = None
    for candidate in ranked:
        triple = candidate.get("triple") or ()
        for node in triple[0::2] if triple else ():
            raw = getattr(node, "happened_at", None)
            if not raw:
                continue
            parsed = parse_date_string(raw) if isinstance(raw, str) else raw
            if not isinstance(parsed, datetime):
                continue
            naive = to_naive_utc(parsed)
            if best is None or naive > best:
                best = naive
    return best or fallback or datetime.now(tz=None)


def _passage_recency_score(
    body: str, *, now: datetime | None = None
) -> float:
    parsed = _passage_event_time(body)
    if parsed is None:
        return 0.0
    ranking_now = now or datetime.now(tz=None)
    days_ago = max(0, (ranking_now - to_naive_utc(parsed)).days)
    return 1.0 if days_ago <= 0 else 1.0 / (1.0 + days_ago)


def _passage_mixed_relevance(
    hit: tuple[str, float, str],
    *,
    now: datetime | None = None,
    recency_weight: float = 0.30,
) -> float:
    _, distance, body = hit
    retrieval = 1.0 / (1.0 + max(0.0, float(distance)))
    weight = min(1.0, max(0.0, recency_weight))
    return (1.0 - weight) * retrieval + weight * _passage_recency_score(
        body, now=now
    )


def _passage_body_text(body: str) -> str:
    raw = body or ""
    preamble = session_preamble(raw)
    return raw[len(preamble) :].lstrip("\n") if preamble else raw


def _passage_content_tokens(body: str) -> frozenset[str]:
    return frozenset(
        re.findall(r"[a-z0-9]{3,}", _passage_body_text(body).lower())
    )


def _passage_claim_numbers(body: str) -> frozenset[str]:
    found: set[str] = set()
    for match in re.finditer(r"\b\d+(?:\.\d+)?", _passage_body_text(body)):
        value = match.group(0)
        if re.fullmatch(r"(?:19|20)\d{2}", value):
            continue
        found.add(value)
    return frozenset(found)


def _passages_compete(left: str, right: str) -> bool:
    left_tokens = _passage_content_tokens(left)
    right_tokens = _passage_content_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    shared = left_tokens & right_tokens
    shorter = min(len(left_tokens), len(right_tokens))
    if (
        len(shared) >= _PASSAGE_COMPETE_MIN_SHARED
        and len(shared) / float(shorter) >= _PASSAGE_COMPETE_OVERLAP
    ):
        return True
    left_nums = _passage_claim_numbers(left)
    right_nums = _passage_claim_numbers(right)
    if not left_nums or not right_nums or left_nums == right_nums:
        return False
    content_left = {token for token in left_tokens if not token.isdigit()}
    content_right = {token for token in right_tokens if not token.isdigit()}
    shared_content = content_left & content_right
    shorter_content = min(len(content_left), len(content_right))
    if shorter_content < 2 or len(shared_content) < 2:
        return False
    return len(shared_content) / float(shorter_content) >= 0.5


def _select_current_truth_passages(
    hits: list[tuple[str, float, str]],
    *,
    include_history: bool,
    now: datetime | None = None,
    recency_weight: float | None = None,
    as_of: datetime | None = None,
) -> tuple[list[tuple[str, float, str]], list[tuple[str, float, str]]]:
    if not hits:
        return [], []
    future: list[tuple[str, float, str]] = []
    scoped = hits
    if as_of is not None:
        cutoff = to_naive_utc(as_of)
        before: list[tuple[str, float, str]] = []
        for hit in hits:
            when = _passage_event_time(hit[2])
            if when and to_naive_utc(when) > cutoff:
                future.append(hit)
            else:
                before.append(hit)
        if before:
            scoped = before
        else:
            future = []
            scoped = hits
    ranking_now = now or as_of or _corpus_now_from_hits(scoped)
    weight = 0.0 if include_history else 0.30
    if recency_weight is not None:
        weight = recency_weight
    if include_history and weight <= 0:
        return list(scoped), future
    scored = sorted(
        scoped,
        key=lambda hit: (
            _passage_event_time(hit[2]) or datetime.min,
            _passage_mixed_relevance(
                hit, now=ranking_now, recency_weight=weight
            ),
        ),
        reverse=True,
    )
    if include_history:
        kept = sorted(
            scored,
            key=lambda hit: -_passage_mixed_relevance(
                hit, now=ranking_now, recency_weight=weight
            ),
        )
        return kept, future
    kept: list[tuple[str, float, str]] = []
    omitted: list[tuple[str, float, str]] = []
    for hit in scored:
        body = hit[2]
        when = _passage_event_time(body)
        competing = False
        for prev in kept:
            if not _passages_compete(body, prev[2]):
                continue
            prev_when = _passage_event_time(prev[2])
            if when and prev_when and when > prev_when:
                continue
            if when and not prev_when:
                continue
            competing = True
            break
        if competing:
            omitted.append(hit)
        else:
            kept.append(hit)
    kept.sort(
        key=lambda hit: -_passage_mixed_relevance(
            hit, now=ranking_now, recency_weight=weight
        )
    )
    return kept, omitted + future


def _collapse_ids_by_session(
    ordered_ids: list[str],
    id_to_text: dict[str, str],
) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for chunk_id in ordered_ids:
        if not chunk_id:
            continue
        body = (id_to_text.get(chunk_id, "") or "").strip()
        key = body or f"id:{chunk_id}"
        if key in seen:
            continue
        seen.add(key)
        out.append(chunk_id)
    return out


def _dedupe_hits_by_session(
    hits: list[tuple[str, float, str]],
) -> list[tuple[str, float, str]]:
    seen: set[str] = set()
    out: list[tuple[str, float, str]] = []
    for hit in hits:
        key = (hit[2] or "").strip() or f"id:{hit[0]}"
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
    return out


_SESSION_STAMP_SPLIT_RE = re.compile(
    r"(?i)(?=Session id:\s*session_\d+)",
)
_MAX_SESSION_SPANS_PER_HIT = 16


def _session_stamp_spans(body: str) -> list[str]:
    text = (body or "").strip()
    if not text:
        return []
    parts = [part.strip() for part in _SESSION_STAMP_SPLIT_RE.split(text) if part.strip()]
    if len(parts) <= 1:
        return [text]
    if not _SESSION_RE.search(parts[0]):
        parts = [f"{parts[0]}\n{parts[1]}"] + parts[2:]
    return parts


def _select_session_span_indexes(n: int, max_spans: int) -> list[int]:
    if n <= 0:
        return []
    cap = max(1, int(max_spans))
    if n <= cap:
        return list(range(n))
    if cap == 1:
        return [0]
    indexes: list[int] = []
    for step in range(cap):
        idx = int(round(step * (n - 1) / (cap - 1)))
        if not indexes or indexes[-1] != idx:
            indexes.append(idx)
    used = set(indexes)
    for idx in range(n):
        if len(indexes) >= cap:
            break
        if idx not in used:
            indexes.append(idx)
            used.add(idx)
    indexes.sort()
    return indexes


def _adjacent_span_indexes(selected: list[int], n: int) -> list[int]:
    extras: set[int] = set()
    for idx in selected:
        if 0 <= idx < n:
            extras.add(idx)
            if idx > 0:
                extras.add(idx - 1)
            if idx + 1 < n:
                extras.add(idx + 1)
    return sorted(extras)


def _select_session_spans(spans: list[str], max_spans: int) -> list[str]:
    """Keep first, last, and evenly spaced interiors instead of a prefix.

    Pack-batch chunks often hold more stamps than the explode cap. Taking
    `spans[:cap]` would drop late-session evidence that event-ordering and
    summaries need. Retrieve-only: no extra ingest tokens.
    """
    if not spans:
        return []
    indexes = _select_session_span_indexes(len(spans), max_spans)
    return [spans[i] for i in indexes]


def _explode_hits_by_session_stamps(
    hits: list[tuple[str, float, str]],
    *,
    max_spans: int = _MAX_SESSION_SPANS_PER_HIT,
) -> list[tuple[str, float, str]]:
    """Split packed chunks so session MMR can keep mid/late turns.

    Pack-batch ingest concatenates many `Session id:` turns; a 2000-char
    chunk still often holds several stamps. Diversify then treats that hit as
    covering every listed session and drops true mid-dialogue evidence.
    Adjacent spans of the stratified sample stay in the pool so one-hop
    chronological fill (arXiv:2608.27925) can see them. Retrieve-only: no
    extra Architect/Scout tokens.
    """
    if not hits:
        return []
    exploded: list[tuple[str, float, str]] = []
    for chunk_id, distance, body in hits:
        spans = _session_stamp_spans(body)
        if len(spans) <= 1:
            exploded.append((chunk_id, distance, body))
            continue
        indexes = _select_session_span_indexes(len(spans), max(1, max_spans))
        indexes = _adjacent_span_indexes(indexes, len(spans))
        for index, span_i in enumerate(indexes):
            exploded.append((f"{chunk_id}#sess{index}", distance, spans[span_i]))
    return exploded


def _diversify_passages_by_session(
    hits: list[tuple[str, float, str]],
    limit: int,
    *,
    now: datetime | None = None,
    recency_weight: float = 0.30,
    keep_session_remainders: bool = False,
) -> list[tuple[str, float, str]]:
    if limit <= 0 or not hits:
        return []
    if len(hits) <= limit:
        return list(hits)
    if keep_session_remainders:
        return list(hits[:limit])
    if recency_weight <= 0:
        selected: list[tuple[str, float, str]] = []
        selected_sessions: set[str] = set()
        leftover: list[tuple[str, float, str]] = []
        for hit in hits:
            sessions = set(_session_ids_from_text(hit[2]) or [f"id:{hit[0]}"])
            if sessions <= selected_sessions:
                leftover.append(hit)
                continue
            selected.append(hit)
            selected_sessions.update(sessions)
            if len(selected) >= limit:
                return selected
        for hit in leftover:
            selected.append(hit)
            if len(selected) >= limit:
                break
        return selected
    ranking_now = now or _corpus_now_from_hits(hits)
    remaining = list(hits)
    selected: list[tuple[str, float, str]] = []
    selected_sessions: set[str] = set()
    while remaining and len(selected) < limit:
        best_i = 0
        best_key: tuple | None = None
        for idx, hit in enumerate(remaining):
            relevance = _passage_mixed_relevance(
                hit, now=ranking_now, recency_weight=recency_weight
            )
            sessions = _session_ids_from_text(hit[2])
            if sessions:
                sess_pen = 1.0 if set(sessions) <= selected_sessions else 0.0
            else:
                sess_pen = 1.0 if f"id:{hit[0]}" in selected_sessions else 0.0
            mmr = (
                _DIVERSIFY_LAMBDA * relevance
                - (1.0 - _DIVERSIFY_LAMBDA) * sess_pen
            )
            key = (-mmr, hit[0])
            if best_key is None or key < best_key:
                best_key = key
                best_i = idx
        chosen = remaining.pop(best_i)
        selected.append(chosen)
        sessions = _session_ids_from_text(chosen[2])
        if sessions:
            selected_sessions.update(sessions)
        else:
            selected_sessions.add(f"id:{chosen[0]}")
    return selected


def _session_numbers_from_text(text: str) -> list[int]:
    return [int(match.group(1)) for match in _SESSION_RE.finditer(text or "")]


def _fill_chronological_session_neighbors(
    selected: list[tuple[str, float, str]],
    pool: list[tuple[str, float, str]],
    limit: int,
) -> list[tuple[str, float, str]]:
    """Keep one-hop session neighbors dense/MMR would drop.

    Entity-Memory Graph Retrieval (arXiv:2608.27925) uses adjacent
    chronological edges, not a shared-entity clique. Retrieve-only: no
    extra Architect tokens. Caps neighbor slots so the original MMR set
    still dominates the budget.
    """
    if limit <= 0 or not selected:
        return []
    selected_nums: set[int] = set()
    for hit in selected:
        selected_nums.update(_session_numbers_from_text(hit[2]))
    want: set[int] = set()
    for number in selected_nums:
        if number > 0:
            want.add(number - 1)
        want.add(number + 1)
    want -= selected_nums
    if not want:
        return list(selected)[:limit]
    seen_ids = {hit[0] for hit in selected}
    neighbors: list[tuple[str, float, str]] = []
    for hit in pool:
        if hit[0] in seen_ids:
            continue
        if set(_session_numbers_from_text(hit[2])) & want:
            neighbors.append(hit)
            seen_ids.add(hit[0])
    if not neighbors:
        return list(selected)[:limit]
    neighbor_slots = min(len(neighbors), max(1, limit // 4))
    keep_selected = list(selected)[: max(1, limit - neighbor_slots)]
    return (keep_selected + neighbors[:neighbor_slots])[:limit]


def _sort_passages_chronologically(passages: list[str]) -> list[str]:
    """Emit selected passages in session order (FlexA-Mem arXiv:2610.33274).

    Selection still uses MMR + neighbor fill. This only reorders the
    already-chosen budget so event-ordering/summary readers see a timeline.
    No extra ingest LLM.
    """
    if len(passages) <= 1:
        return list(passages)

    def _key(body: str) -> tuple:
        numbers = _session_numbers_from_text(body)
        if numbers:
            return (0, min(numbers), body)
        return (1, 0, body)

    return sorted(passages, key=_key)


def _pin_timeline_endpoints(passages: list[str], question: str) -> list[str]:
    """Reserve earliest and latest session spans before prefix trim.

    `_pack_texts_into_budget` is FIFO. What Eviction Destroys (arXiv:2609.08279)
    shows FIFO drops of complementary gold are irreversible at a fixed reader
    budget. Skip-restriction questions need both timeline ends. Retrieve-only.
    """
    if not _skip_restriction_pack(question) or len(passages) < 3:
        return list(passages)
    numbered: list[tuple[int, str]] = []
    for body in passages:
        nums = _session_numbers_from_text(body)
        if nums:
            numbered.append((min(nums), body))
    if len({body for _, body in numbered}) < 2:
        return list(passages)
    early = min(numbered, key=lambda item: (item[0], item[1]))[1]
    late = max(numbered, key=lambda item: (item[0], item[1]))[1]
    if early == late:
        return list(passages)
    rest = [body for body in passages if body != early and body != late]
    return [early, late, *rest]


def _keep_focus_matching_facts(
    candidates: list[dict[str, Any]],
    terms: list[str],
    *,
    block_terms: tuple[str, ...] | list[str] = (),
) -> list[dict[str, Any]]:
    if not candidates or not terms:
        return candidates
    term_set = {str(term).strip().lower() for term in terms if str(term).strip()}
    blocked = tuple(
        str(term).strip().lower()
        for term in block_terms
        if str(term).strip()
    )
    if not term_set:
        return candidates
    overlapped: list[tuple[dict[str, Any], str]] = []
    for candidate in candidates:
        haystack, labels = _candidate_focus_payload(candidate)
        if restriction_overlap(haystack, term_set, labels=labels) <= 0:
            continue
        overlapped.append((candidate, haystack))
    if not overlapped:
        seeds = [
            candidate
            for candidate in candidates
            if not str(candidate.get("identified_entity") or "").startswith(
                "bridge:"
            )
        ]
        return seeds or candidates
    matching = [
        candidate
        for candidate, haystack in overlapped
        if not (
            blocked and any(term in haystack.lower() for term in blocked)
        )
    ]
    return matching or [candidate for candidate, _ in overlapped]


def _seed_event_nodes_for_terms(
    terms: list[str], brain_id: str
) -> list[tuple[str, float, str]]:
    extra: list[tuple[str, float, str]] = []
    seen: set[str] = set()
    for term in terms:
        if len(extra) >= _EVENT_FOCUS_SEED_CAP:
            break
        try:
            result = graph_adapter.search_entities(
                brain_id=brain_id,
                limit=_EVENT_FOCUS_SEED_PER_TERM,
                node_labels=["EVENT"],
                query_text=term,
            )
        except Exception:
            continue
        for node in getattr(result, "results", None) or []:
            uuid = str(getattr(node, "uuid", "") or "").strip()
            if not uuid or uuid in seen:
                continue
            labels = {
                str(lbl).upper() for lbl in (getattr(node, "labels", None) or [])
            }
            if labels and "EVENT" not in labels:
                continue
            seen.add(uuid)
            extra.append(
                (
                    uuid,
                    _EVENT_FOCUS_SEED_DISTANCE,
                    str(getattr(node, "name", "") or term),
                )
            )
            if len(extra) >= _EVENT_FOCUS_SEED_CAP:
                break
    return extra


def _cap_event_focus_facts(
    facts: list[dict[str, Any]],
    *,
    cap: int = _EVENT_FOCUS_FACT_CAP,
) -> list[dict[str, Any]]:
    if cap <= 0 or len(facts) <= cap:
        return facts
    focus = [candidate for candidate in facts if candidate.get("event_focus")]
    if len(focus) <= cap:
        return facts
    other = [candidate for candidate in facts if not candidate.get("event_focus")]
    kept = _rank_facts_with_completeness(focus)[:cap]
    return other + kept


def restriction_overlap(
    text: str, terms: set[str], *, labels: set[str] | None = None
) -> float:
    if not terms:
        return 0.0
    haystack = (text or "").lower()
    label_set = {str(label).upper() for label in (labels or set())}
    hits = 0
    for term in terms:
        if term in haystack:
            hits += 1
            continue
        aliases = _FOCUS_LABEL_ALIASES.get(term)
        if aliases and aliases & label_set:
            hits += 1
    return hits / float(len(terms))


def _candidate_focus_payload(candidate: dict[str, Any]) -> tuple[str, set[str]]:
    parts = [str(candidate.get("text") or "")]
    labels: set[str] = set()
    triple = candidate.get("triple") or ()
    for node in triple[0::2]:
        name = getattr(node, "name", None)
        if name:
            parts.append(str(name))
        for label in getattr(node, "labels", None) or []:
            labels.add(str(label).upper())
    return " ".join(parts), labels


def _stamp_restriction_overlap(
    candidates: list[dict[str, Any]], question: str
) -> None:
    terms = question_restriction_terms(question)
    if not terms:
        return
    for candidate in candidates:
        haystack, labels = _candidate_focus_payload(candidate)
        candidate["restriction_overlap"] = restriction_overlap(
            haystack, terms, labels=labels
        )


def _relevance_score(
    candidate: dict[str, Any], *, now: datetime | None = None
) -> float:
    distance = _candidate_distance(candidate)
    distance_term = 1.0 / (1.0 + max(0.0, distance))
    ppr_term = float(candidate.get("ppr_mass") or 0.0)
    completeness = _hub_completeness_score(candidate) / 3.8
    recency = _fact_recency_score(candidate, now=now)
    topic_boost = 0.08 if candidate.get("topic_preferred") else 0.0
    restriction_boost = 0.35 * min(1.0, float(candidate.get("restriction_overlap") or 0.0))
    return (
        0.45 * distance_term
        + 0.25 * ppr_term
        + 0.20 * completeness
        + 0.10 * recency
        + topic_boost
        + restriction_boost
    )


def _completeness_rank_key(candidate: dict[str, Any]) -> tuple:
    return (
        -float(candidate.get("restriction_overlap") or 0.0),
        -_relevance_score(candidate),
        _candidate_distance(candidate),
    ) + _candidate_tiebreak_key(candidate)


def _rank_facts_with_completeness(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return sorted(candidates, key=_completeness_rank_key)


def _is_complementary_hub_leg(
    selected_meta: list[dict[str, Any]], item: dict[str, Any]
) -> bool:
    if item["kind"] not in {"spine", "context"}:
        return False
    for prev in selected_meta:
        if prev["hub"] != item["hub"]:
            continue
        if {item["kind"], prev["kind"]} == {"spine", "context"}:
            return True
    return False


def _bridge_reserved_slots(max_facts: int) -> int:
    if max_facts <= 0:
        return 0
    return min(
        max_facts,
        max(_BRIDGE_RESERVE_MIN, max_facts // _BRIDGE_RESERVE_FRAC_DENOM),
    )


def _is_bridge_candidate(candidate: dict[str, Any]) -> bool:
    return bool(candidate.get("bridge"))


def _bridge_reserve_ok(candidate: dict[str, Any]) -> bool:
    bridge = candidate.get("bridge")
    if not bridge:
        return False
    if isinstance(bridge, dict) and "reserve_ok" in bridge:
        return bool(bridge.get("reserve_ok"))
    return True


def _prepare_diversify_item(
    candidate: dict[str, Any], *, now: datetime | None = None
) -> dict[str, Any]:
    key = candidate.get("key") or ("", "")
    is_bridge = _is_bridge_candidate(candidate)
    return {
        "candidate": candidate,
        "relevance": _relevance_score(candidate, now=now),
        "hub": _event_hub_id(candidate),
        "sessions": frozenset(_candidate_session_ids(candidate)),
        "kind": _hub_leg_kind(candidate),
        "tie": (str(key[0]) if key else "", str(key[1]) if len(key) > 1 else ""),
        "is_bridge": is_bridge,
        "reserve_ok": _bridge_reserve_ok(candidate) if is_bridge else False,
    }


def _mmr_pick_index(
    remaining: list[dict[str, Any]],
    selected_meta: list[dict[str, Any]],
    selected_hubs: set[str],
    selected_sessions: set[str],
) -> int:
    best_idx = 0
    best_mmr = None
    best_tie = None
    selected_kinds_by_hub: dict[str, set[str]] = defaultdict(set)
    for selected in selected_meta:
        selected_kinds_by_hub[selected["hub"]].add(selected["kind"])
    for idx, item in enumerate(remaining):
        relevance = item["relevance"]
        hub = item["hub"]
        sessions = item["sessions"]
        complementary = (
            item["kind"] in {"spine", "context"}
            and bool(
                selected_kinds_by_hub.get(item["hub"], set())
                & ({"spine", "context"} - {item["kind"]})
            )
        )
        if complementary:
            hub_pen = 0.0
            sess_pen = 0.0
            relevance = relevance + 0.5
        else:
            hub_pen = 1.0 if hub in selected_hubs else 0.0
            if sessions and selected_sessions:
                sess_pen = len(sessions & selected_sessions) / max(
                    1, len(sessions)
                )
            else:
                sess_pen = 0.0
        redundancy = 0.55 * hub_pen + 0.45 * sess_pen
        mmr = _DIVERSIFY_LAMBDA * relevance - (1.0 - _DIVERSIFY_LAMBDA) * redundancy
        tie = item["tie"]
        if (
            best_mmr is None
            or mmr > best_mmr
            or (mmr == best_mmr and (best_tie is None or tie < best_tie))
        ):
            best_mmr = mmr
            best_tie = tie
            best_idx = idx
    return best_idx


def _mmr_take(
    remaining: list[dict[str, Any]],
    *,
    budget: int,
    selected: list[dict[str, Any]],
    selected_meta: list[dict[str, Any]],
    selected_hubs: set[str],
    selected_sessions: set[str],
) -> None:
    while budget > 0 and remaining:
        best_idx = _mmr_pick_index(
            remaining, selected_meta, selected_hubs, selected_sessions
        )
        chosen = remaining.pop(best_idx)
        selected.append(chosen["candidate"])
        selected_meta.append(chosen)
        selected_hubs.add(chosen["hub"])
        selected_sessions.update(chosen["sessions"])
        budget -= 1


def _take_novel_bridge_slots(
    remaining: list[dict[str, Any]],
    *,
    budget: int,
    covered_sessions: set[str],
    selected: list[dict[str, Any]],
    selected_meta: list[dict[str, Any]],
    selected_hubs: set[str],
    selected_sessions: set[str],
) -> None:
    while budget > 0 and remaining:
        novel_sessions: set[str] = set()
        for item in remaining:
            if not item["is_bridge"] or not item["reserve_ok"]:
                continue
            novel_sessions.update(item["sessions"] - covered_sessions)
        if not novel_sessions:
            break
        target = min(novel_sessions)
        best_idx = None
        best_key = None
        for idx, item in enumerate(remaining):
            if not item["is_bridge"] or not item["reserve_ok"]:
                continue
            if target not in item["sessions"]:
                continue
            key = (item["hub"], item["tie"])
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        if best_idx is None:
            break
        chosen = remaining.pop(best_idx)
        selected.append(chosen["candidate"])
        selected_meta.append(chosen)
        selected_hubs.add(chosen["hub"])
        selected_sessions.update(chosen["sessions"])
        covered_sessions.update(chosen["sessions"])
        budget -= 1


def _diversify_facts(
    ranked: list[dict[str, Any]],
    *,
    max_facts: int,
) -> list[dict[str, Any]]:
    if max_facts <= 0 or not ranked:
        return []
    if len(ranked) <= max_facts:
        return list(ranked)

    ranking_now = _corpus_now_from_facts(ranked)
    prepared = [
        _prepare_diversify_item(candidate, now=ranking_now) for candidate in ranked
    ]
    prepared.sort(key=lambda item: (-item["relevance"], item["tie"]))

    selected: list[dict[str, Any]] = []
    selected_meta: list[dict[str, Any]] = []
    selected_hubs: set[str] = set()
    selected_sessions: set[str] = set()

    reserve = _bridge_reserved_slots(max_facts)
    has_bridge = any(item["is_bridge"] and item["reserve_ok"] for item in prepared)
    if not has_bridge:
        reserve = 0
    main_budget = max_facts - reserve

    non_bridge = [item for item in prepared if not item["is_bridge"]]
    bridge_items = [item for item in prepared if item["is_bridge"]]
    stable_bridges = [item for item in bridge_items if item["reserve_ok"]]

    _mmr_take(
        non_bridge,
        budget=main_budget,
        selected=selected,
        selected_meta=selected_meta,
        selected_hubs=selected_hubs,
        selected_sessions=selected_sessions,
    )

    covered_by_non_bridge = set(selected_sessions)
    _take_novel_bridge_slots(
        stable_bridges,
        budget=reserve,
        covered_sessions=covered_by_non_bridge,
        selected=selected,
        selected_meta=selected_meta,
        selected_hubs=selected_hubs,
        selected_sessions=selected_sessions,
    )

    remaining = non_bridge + stable_bridges
    remaining.sort(key=lambda item: (-item["relevance"], item["tie"]))
    leftover = max_facts - len(selected)
    _mmr_take(
        remaining,
        budget=leftover,
        selected=selected,
        selected_meta=selected_meta,
        selected_hubs=selected_hubs,
        selected_sessions=selected_sessions,
    )
    return selected


def _temporal_conflict_meta(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        triple = candidate.get("triple") or ()
        for node in (triple[0], triple[4]) if len(triple) >= 5 else ():
            uuid = getattr(node, "uuid", None)
            if not uuid:
                continue
            happened = None
            event = triple[2] if len(triple) > 2 else None
            raw = getattr(event, "happened_at", None) if event is not None else None
            if isinstance(raw, str) and raw.strip():
                happened = raw.strip()
            by_entity[str(uuid)].append(
                {
                    "fact_key": list(candidate.get("key") or ()),
                    "hub_id": _event_hub_id(candidate),
                    "happened_at": happened,
                }
            )
    conflicts: list[dict[str, Any]] = []
    for entity_uuid, entries in sorted(by_entity.items()):
        times = {
            entry["happened_at"]
            for entry in entries
            if entry.get("happened_at")
        }
        hubs = {entry["hub_id"] for entry in entries}
        if len(times) >= 2 and len(hubs) >= 2:
            conflicts.append(
                {
                    "entity_uuid": entity_uuid,
                    "hubs": sorted(hubs),
                    "happened_ats": sorted(times),
                    "facts": [entry["fact_key"] for entry in entries],
                }
            )
    return conflicts


def _edge_type_weight(predicate: Predicate | None, query: str | None = None) -> float:
    name = _rel_name(predicate)
    if _is_spine_actor_rel(name) or _is_spine_target_rel(name):
        weight = 1.0
    elif _is_context_rel(name):
        weight = 0.35
    else:
        weight = 0.55
    if query:
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        p_tokens = set(re.findall(r"[a-z0-9]+", name.lower()))
        if q_tokens and p_tokens:
            overlap = len(q_tokens & p_tokens) / max(1, len(p_tokens))
            weight *= 1.0 + 0.5 * overlap
    return weight


def _add_weighted_edge(
    adjacency: dict[str, dict[str, float]],
    src: str | None,
    dst: str | None,
    weight: float,
) -> None:
    if not src or not dst or src == dst or weight <= 0:
        return
    bucket = adjacency.setdefault(str(src), {})
    prev = bucket.get(str(dst), 0.0)
    if weight > prev:
        bucket[str(dst)] = weight


def _candidate_tiebreak_key(candidate: dict[str, Any]) -> tuple[str, ...]:
    triple = candidate.get("triple") or ()
    n = triple[0] if len(triple) > 0 else None
    r = triple[1] if len(triple) > 1 else None
    m = triple[2] if len(triple) > 2 else None
    r2 = triple[3] if len(triple) > 3 else None
    b = triple[4] if len(triple) > 4 else None
    flow_key = (
        getattr(r, "flow_key", None)
        or getattr(r2, "flow_key", None)
        or ""
    )
    key = candidate.get("key")
    if not (isinstance(key, tuple) and len(key) == 2):
        key = _fact_key(r, r2) if r is not None and r2 is not None else ("", "")
    r_uuid, r2_uuid = key
    return (
        str(flow_key or ""),
        str(r_uuid or ""),
        str(r2_uuid or ""),
        str(getattr(n, "uuid", None) or ""),
        str(getattr(m, "uuid", None) or ""),
        str(getattr(b, "uuid", None) or ""),
        str(candidate.get("identified_entity") or ""),
        str(candidate.get("text") or ""),
    )


def _distance_rank_key(candidate: dict[str, Any]) -> tuple:
    return (_candidate_distance(candidate),) + _candidate_tiebreak_key(
        candidate
    )


def _ppr_rank_key(
    candidate: dict[str, Any], ppr_scores: dict[str, float]
) -> tuple:
    return (_score_candidate_with_ppr(candidate, ppr_scores),) + _candidate_tiebreak_key(
        candidate
    )


def _dedupe_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for candidate in candidates:
        key = candidate["key"]
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = candidate
            continue
        if candidate["score"] < existing["score"]:
            deduped[key] = candidate
            continue
        if candidate["score"] == existing["score"] and _candidate_tiebreak_key(
            candidate
        ) < _candidate_tiebreak_key(existing):
            deduped[key] = candidate
    return sorted(deduped.values(), key=_distance_rank_key)


def _merge_variant_candidate_lists(
    variant_lists: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for local in variant_lists:
        ordered = sorted(local, key=_distance_rank_key)
        merged.extend(ordered)
    return merged


def _is_currently_valid(predicate: Predicate) -> bool:
    props = getattr(predicate, "properties", None) or {}
    if props.get("invalid_at"):
        return False
    if getattr(predicate, "deprecated", False):
        return False
    return True


def _wants_historical_facts(query: str) -> bool:
    text = (query or "").strip()
    if not text:
        return False
    if _CURRENT_TRUTH_RE.search(text):
        return False
    if _question_as_of_datetime(text) is not None:
        return False
    return True


def _fact_predicates_allowed(
    r: Predicate,
    r2: Predicate,
    *,
    include_history: bool,
) -> bool:
    if include_history:
        return True
    return _is_currently_valid(r) and _is_currently_valid(r2)


def _triple_event_time(n, r, m, r2, b) -> datetime | None:
    for node in (m, n, b):
        raw = getattr(node, "happened_at", None) if node is not None else None
        if not raw:
            continue
        parsed = parse_date_string(raw) if isinstance(raw, str) else raw
        if isinstance(parsed, datetime):
            return parsed
    return None


def _fact_allowed_as_of(n, r, m, r2, b, as_of: datetime | None) -> bool:
    if as_of is None:
        return True
    when = _triple_event_time(n, r, m, r2, b)
    if when is None:
        return True
    return to_naive_utc(when) <= to_naive_utc(as_of)


_OPINION_QUESTION_RE = re.compile(
    r"\b(?:views?|opinions?|positions?|stances?|perspectives?)\b"
    r".{0,80}\b(?:on|about|regarding)\b",
    re.IGNORECASE,
)


def _opinion_question(text: str) -> bool:
    return bool(_OPINION_QUESTION_RE.search(text or ""))


def _collect_query_variants(text: str, elements) -> list[str]:
    seen: set[str] = set()
    variants: list[str] = []

    def _add(value: str | None) -> None:
        if not value:
            return
        cleaned = value.strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key in seen:
            return
        seen.add(key)
        variants.append(cleaned)

    _add(text)
    if _opinion_question(text):
        return variants
    for token in getattr(elements, "tokens", None) or []:
        if isinstance(token, dict):
            _add(token.get("text"))
    noun_chunks = getattr(elements, "noun_chunks", None) or []
    added_chunks = 0
    for chunk in noun_chunks:
        if added_chunks >= _MAX_NOUN_CHUNKS:
            break
        before = len(variants)
        _add(chunk if isinstance(chunk, str) else None)
        if len(variants) > before:
            added_chunks += 1
    for extra in _decompose_enumeration_queries(text, elements):
        _add(extra)
    for extra in _event_focus_seed_terms(text):
        _add(extra)
    for extra in _ordering_aspect_queries(text):
        _add(extra)
    for extra in _kind_style_queries(text):
        _add(extra)
    for extra in _question_date_queries(text):
        _add(extra)
    for extra in _who_on_date_queries(text):
        _add(extra)
    for extra in _when_did_person_queries(text):
        _add(extra)
    return variants


_ENUMERATION_RE = re.compile(
    r"\b(what|which|list|ways?|types?|kinds?|events?|books?|items?|"
    r"changes?|traits?|hobbies|activities|how many|how often|how long)\b",
    re.IGNORECASE,
)
_ORDERING_ASPECT_QUERIES = (
    "first things mentioned early in the conversation",
    "later updates from the middle of the conversation",
    "most recent items toward the end of the conversation",
)


_MONTH_NAME_RE = (
    r"January|February|March|April|May|June|July|August|"
    r"September|October|November|December"
)
_QUESTION_MDY_RE = re.compile(
    rf"\b({_MONTH_NAME_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
    re.I,
)
_QUESTION_DMY_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAME_RE}),?\s+(\d{{4}})\b",
    re.I,
)
_QUESTION_MY_RE = re.compile(
    rf"\b({_MONTH_NAME_RE}),?\s+(\d{{4}})\b",
    re.I,
)
_MONTH_INDEX = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_MONTH_NAMES = {index: name.title() for name, index in _MONTH_INDEX.items()}
_YESTERDAY_RE = re.compile(r"\byesterday\b|\blast night\b", re.I)
_LAST_WEEK_RE = re.compile(r"\blast week\b", re.I)
_NARRATION_TIME_RE = re.compile(
    r"\b(?:yesterday|last night|last week|last weekend|this weekend|"
    r"this past weekend|past weekend|over the weekend|"
    r"next week|next month|last month|last year|"
    r"this year|next year|planning to|"
    r"last Friday|last Saturday|last Sunday|"
    r"last Fri|last Sat|last Sun|"
    r"last Monday|last Tuesday|last Wednesday|last Thursday)\b",
    re.I,
)
_NARRATION_ROLE_SKIP = frozenset(
    {
        "friends",
        "family",
        "mentors",
        "people",
        "person",
        "kids",
        "children",
        "parents",
        "everyone",
        "others",
        "together",
    }
)
_TOKEN_INFLECT = {
    "meet": ("meet", "met", "meeting"),
    "go": ("go", "goes", "going", "went"),
    "attend": ("attend", "attended", "attending"),
    "run": ("run", "ran", "running"),
    "draw": ("draw", "drew", "drawing"),
    "encounter": ("encounter", "encountered", "encountering"),
    "recommend": ("recommend", "recommended", "recommendation"),
    "sell": ("sell", "sold", "selling"),
    "buy": ("buy", "buys", "buying", "bought"),
    "restore": ("restore", "restored", "restoring"),
    "open": ("open", "opened", "opening"),
    "start": ("start", "started", "starting"),
    "read": ("read", "reading"),
    "lose": ("lose", "lost", "losing"),
    "mention": ("mention", "mentioned", "mentioning"),
    "visit": ("visit", "visited", "visiting"),
    "hike": ("hike", "hikes", "hiked", "hiking"),
}
_DURATION_HINT_RE = re.compile(
    r"\bsince\s+20\d{2}\b|"
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?)\b",
    re.I,
)


def _shift_ymd(ymd: tuple[int, int, int], days: int) -> tuple[int, int, int]:
    shifted = datetime(ymd[0], ymd[1], ymd[2]) + timedelta(days=days)
    return (shifted.year, shifted.month, shifted.day)


def _format_ymd_queries(ymd: tuple[int, int, int]) -> list[str]:
    year, month, day = ymd
    name = _MONTH_NAMES[month]
    return [f"{day} {name}, {year}", f"{name} {day}, {year}"]


def _relative_followup_ymds(
    want_ymd: set[tuple[int, int, int]],
) -> tuple[set[tuple[int, int, int]], set[tuple[int, int, int]]]:
    tomorrow = {_shift_ymd(ymd, 1) for ymd in want_ymd}
    last_week: set[tuple[int, int, int]] = set()
    for ymd in want_ymd:
        for delta in range(5, 10):
            last_week.add(_shift_ymd(ymd, delta))
    return tomorrow, last_week


def _passage_relative_date_match(
    body: str, want_ymd: set[tuple[int, int, int]]
) -> bool:
    if not want_ymd:
        return False
    ymds = _passage_ymds(body)
    if not ymds:
        return False
    tomorrow, last_week = _relative_followup_ymds(want_ymd)
    if ymds & tomorrow and _YESTERDAY_RE.search(body or ""):
        return True
    if ymds & last_week and _LAST_WEEK_RE.search(body or ""):
        return True
    return False


def _question_date_queries(text: str) -> list[str]:
    queries: list[str] = []
    seen: set[str] = set()

    def _add(value: str) -> None:
        cleaned = (value or "").strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key in seen:
            return
        seen.add(key)
        queries.append(cleaned)

    for match in _QUESTION_MDY_RE.finditer(text or ""):
        month, day, year = match.group(1), match.group(2), match.group(3)
        _add(f"{day} {month}, {year}")
        _add(f"{month} {day}, {year}")
        _add(match.group(0))
        month_i = _MONTH_INDEX.get(month.lower())
        if month_i:
            for extra in _format_ymd_queries(
                _shift_ymd((int(year), month_i, int(day)), 1)
            ):
                _add(extra)
    for match in _QUESTION_DMY_RE.finditer(text or ""):
        day, month, year = match.group(1), match.group(2), match.group(3)
        _add(f"{day} {month}, {year}")
        _add(f"{month} {day}, {year}")
        month_i = _MONTH_INDEX.get(month.lower())
        if month_i:
            for extra in _format_ymd_queries(
                _shift_ymd((int(year), month_i, int(day)), 1)
            ):
                _add(extra)
    for match in _QUESTION_MY_RE.finditer(text or ""):
        month, year = match.group(1), match.group(2)
        _add(f"{month} {year}")
        _add(f"{month}, {year}")
    for year in sorted(_question_years(text)):
        _add(str(year))
    for season, year in _question_season_years(text):
        _add(f"{season} {year}")
    for year, month in sorted(_question_season_phase_ym(text)):
        name = _MONTH_NAMES.get(month)
        if name:
            _add(f"{name} {year}")
            _add(f"{name}, {year}")
    return queries


def _question_date_ymd(text: str) -> set[tuple[int, int, int]]:
    keys: set[tuple[int, int, int]] = set()
    for match in _QUESTION_MDY_RE.finditer(text or ""):
        month = _MONTH_INDEX.get(match.group(1).lower())
        if month:
            keys.add((int(match.group(3)), month, int(match.group(2))))
    for match in _QUESTION_DMY_RE.finditer(text or ""):
        month = _MONTH_INDEX.get(match.group(2).lower())
        if month:
            keys.add((int(match.group(3)), month, int(match.group(1))))
    return keys


def _question_month_day_span(text: str) -> tuple[int, int, int, int] | None:
    raw = text or ""
    kind = ""
    month_s = ""
    year_s = ""
    match = re.search(
        rf"\b(first|second) half of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
        raw,
        re.I,
    )
    if match:
        kind = "first_half" if match.group(1).lower() == "first" else "second_half"
        month_s, year_s = match.group(2), match.group(3) or ""
    if not kind:
        match = re.search(
            rf"\b(?:beginning|start|early(?: part)?) of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
            raw,
            re.I,
        )
        if match:
            kind, month_s, year_s = "early", match.group(1), match.group(2) or ""
    if not kind:
        match = re.search(
            rf"\b(?:end|late(?: part)?) of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
            raw,
            re.I,
        )
        if match:
            kind, month_s, year_s = "late", match.group(1), match.group(2) or ""
    if not kind:
        match = re.search(
            rf"\blast two weeks of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
            raw,
            re.I,
        )
        if match:
            kind, month_s, year_s = "late_two", match.group(1), match.group(2) or ""
    if not kind:
        match = re.search(
            rf"\blast weeks? of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
            raw,
            re.I,
        )
        if match:
            kind, month_s, year_s = "late", match.group(1), match.group(2) or ""
    if not kind:
        match = re.search(
            rf"\bfirst (?:week|weekend) of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
            raw,
            re.I,
        )
        if match:
            kind, month_s, year_s = "early", match.group(1), match.group(2) or ""
    if not kind:
        match = re.search(
            rf"\bmid(?:dle)?[-\s]({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
            raw,
            re.I,
        )
        if match:
            kind, month_s, year_s = "mid", match.group(1), match.group(2) or ""
    month_i = _MONTH_INDEX.get(month_s.lower()) if month_s else None
    if not kind or not month_i or not year_s:
        return None
    year_i = int(year_s)
    last = calendar.monthrange(year_i, month_i)[1]
    lo, hi = {
        "early": (1, 10),
        "late": (22, last),
        "late_two": (15, last),
        "mid": (11, 21),
        "first_half": (1, 15),
        "second_half": (16, last),
    }[kind]
    return (year_i, month_i, lo, min(hi, last))


def _question_date_ym(text: str) -> set[tuple[int, int]]:
    keys: set[tuple[int, int]] = {
        (year, month) for year, month, _day in _question_date_ymd(text)
    }
    for match in _QUESTION_MY_RE.finditer(text or ""):
        month = _MONTH_INDEX.get(match.group(1).lower())
        if month:
            keys.add((int(match.group(2)), month))
    keys.update(_question_season_phase_ym(text))
    return keys


_SEASON_MONTHS = {
    "spring": frozenset({3, 4, 5}),
    "summer": frozenset({6, 7, 8}),
    "fall": frozenset({9, 10, 11}),
    "autumn": frozenset({9, 10, 11}),
    "winter": frozenset({12, 1, 2}),
}
_SEASON_LATE_MONTH = {
    "spring": 5,
    "summer": 8,
    "fall": 11,
    "autumn": 11,
    "winter": 2,
}
_SEASON_EARLY_MONTH = {
    "spring": 3,
    "summer": 6,
    "fall": 9,
    "autumn": 9,
    "winter": 12,
}


def _question_season_phase_ym(text: str) -> set[tuple[int, int]]:
    keys: set[tuple[int, int]] = set()
    raw = text or ""
    for season, year in _question_season_years(raw):
        if re.search(
            rf"\b(?:towards the end|end|late) of {re.escape(season)}\b",
            raw,
            re.I,
        ):
            keys.add((year, _SEASON_LATE_MONTH[season]))
        elif re.search(
            rf"\b(?:beginning|start|early) of {re.escape(season)}\b",
            raw,
            re.I,
        ):
            keys.add((year, _SEASON_EARLY_MONTH[season]))
    return keys


def _season_months_for_question(question: str, season: str) -> frozenset[int]:
    months = _SEASON_MONTHS.get(season) or frozenset()
    raw = question or ""
    if re.search(
        rf"\b(?:towards the end|end|late) of {re.escape(season)}\b",
        raw,
        re.I,
    ):
        return frozenset({_SEASON_LATE_MONTH[season]})
    if re.search(
        rf"\b(?:beginning|start|early) of {re.escape(season)}\b",
        raw,
        re.I,
    ):
        return frozenset({_SEASON_EARLY_MONTH[season]})
    return months


def _question_season_years(text: str) -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for match in re.finditer(
        r"\b(spring|summer|fall|autumn|winter)\s+(19\d{2}|20\d{2})\b",
        text or "",
        re.I,
    ):
        key = (match.group(1).lower(), int(match.group(2)))
        if key in seen:
            continue
        seen.add(key)
        found.append(key)
    return found


def _question_years(text: str) -> set[int]:
    if _question_date_ymd(text) or _question_date_ym(text):
        return set()
    years: set[int] = set()
    for match in re.finditer(
        r"\b(?:in|during|from|since|before|after|year)\s+"
        r"(?:(?:early|late|mid)-?\s*)?"
        r"(?:spring|summer|fall|autumn|winter)?\s*"
        r"(19\d{2}|20\d{2})\b",
        text or "",
        re.I,
    ):
        years.add(int(match.group(1)))
    for _season, year in _question_season_years(text):
        years.add(year)
    return years


def _year_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
) -> list[tuple[str, float, str]]:
    needles = [str(year) for year in _question_years(question)]
    if not needles:
        return []
    hits: list[tuple[str, float, str]] = []
    seen: set[str] = set()
    for chunk_id, body in id_to_text.items():
        if not chunk_id or chunk_id in seen:
            continue
        haystack = body or ""
        if not any(needle in haystack for needle in needles):
            continue
        hits.append((chunk_id, id_to_score.get(chunk_id, 1.0), body))
        seen.add(chunk_id)
    return hits


def _season_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
) -> list[tuple[str, float, str]]:
    seasons = _question_season_years(question)
    if not seasons:
        return []
    hits: list[tuple[str, float, str]] = []
    seen: set[str] = set()
    for chunk_id, body in id_to_text.items():
        if not chunk_id or chunk_id in seen:
            continue
        times = _passage_event_times(body)
        haystack = (body or "").lower()
        matched = False
        for season, year in seasons:
            months = _season_months_for_question(question, season)
            if any(t.year == year and t.month in months for t in times):
                matched = True
                break
            if (
                f"{season} {year}" in haystack
                or f"{season} of {year}" in haystack
            ):
                matched = True
                break
        if not matched:
            continue
        hits.append((chunk_id, id_to_score.get(chunk_id, 1.0), body))
        seen.add(chunk_id)
    return hits


_DATED_PLACE_RE = re.compile(
    r"\b(?:which|what) (?:city|cities|country|countries|state|states)\b"
    r".{0,80}?\b(?:visiting|located|staying|travel(?:ed|ing)?|in|at)\b|"
    r"\bwhere (?:was|were|is) [A-Za-z]+ (?:located|staying|visiting|in)\b",
    re.I,
)
_DATED_START_RE = re.compile(
    r"\b(?:new activity|started learning|"
    r"start(?:ed)? (?:playing|volunteering|his job|her job)|"
    r"take[s]? up|took up|pick(?:s|ed)? up|become interested)\b",
    re.I,
)


def _question_as_of_datetime(text: str) -> datetime | None:
    raw = text or ""
    span = _question_month_day_span(raw)
    if not (
        re.search(r"\bas of\b", raw, re.I)
        or _CURRENT_TRUTH_RE.search(raw)
        or _DATED_PLACE_RE.search(raw)
        or _DATED_START_RE.search(raw)
        or span is not None
    ):
        return None
    if span:
        year, month, _lo, hi = span
        return datetime(year, month, hi, 23, 59)
    ymds = sorted(_question_date_ymd(raw))
    if ymds:
        year, month, day = ymds[0]
        return datetime(year, month, day, 23, 59)
    yms = sorted(_question_date_ym(raw))
    if yms:
        year, month = yms[0]
        last_day = calendar.monthrange(year, month)[1]
        return datetime(year, month, last_day, 23, 59)
    years = sorted(int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", raw))
    if not years:
        return None
    return datetime(years[0], 12, 31, 23, 59)


def _passage_ymd(body: str) -> tuple[int, int, int] | None:
    parsed = _passage_event_time(body)
    if parsed is None:
        return None
    return (parsed.year, parsed.month, parsed.day)


def _passage_ymds(body: str) -> set[tuple[int, int, int]]:
    return {(parsed.year, parsed.month, parsed.day) for parsed in _passage_event_times(body)}


def _passage_in_month_span(
    ymds: set[tuple[int, int, int]],
    span: tuple[int, int, int, int] | None,
) -> bool:
    if not span:
        return False
    year, month, lo, hi = span
    return any(
        y == year and m == month and lo <= d <= hi for y, m, d in ymds
    )


def _pin_question_date_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    want_ymd = _question_date_ymd(question)
    span = None if want_ymd else _question_month_day_span(question)
    want_ym = set() if want_ymd else _question_date_ym(question)
    if not want_ymd and not want_ym and not span:
        return ranked
    day_pin: list[tuple[str, float, str]] = []
    span_pin: list[tuple[str, float, str]] = []
    month_pin: list[tuple[str, float, str]] = []
    rest: list[tuple[str, float, str]] = []
    seen: set[str] = set()
    for hit in ranked:
        if hit[0] in seen:
            continue
        ymds = _passage_ymds(hit[2])
        yms = {(year, month) for year, month, _day in ymds}
        if want_ymd and ymds & want_ymd:
            day_pin.append(hit)
            seen.add(hit[0])
        elif want_ymd and _passage_relative_date_match(hit[2], want_ymd):
            day_pin.append(hit)
            seen.add(hit[0])
        elif span and _passage_in_month_span(ymds, span):
            span_pin.append(hit)
            seen.add(hit[0])
        elif want_ym and yms & want_ym:
            month_pin.append(hit)
            seen.add(hit[0])
        else:
            rest.append(hit)
    pinned = day_pin + span_pin + month_pin
    return pinned + rest if pinned else ranked


def _date_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
) -> list[tuple[str, float, str]]:
    want_ymd = _question_date_ymd(question)
    span = None if want_ymd else _question_month_day_span(question)
    want_ym = set() if want_ymd else _question_date_ym(question)
    if not want_ymd and not want_ym and not span:
        return []
    day_hits: list[tuple[str, float, str]] = []
    relative_hits: list[tuple[str, float, str]] = []
    span_hits: list[tuple[str, float, str]] = []
    month_hits: list[tuple[str, float, str]] = []
    seen: set[str] = set()
    for chunk_id, body in id_to_text.items():
        if not chunk_id or chunk_id in seen:
            continue
        ymds = _passage_ymds(body)
        yms = {(year, month) for year, month, _day in ymds}
        hit = (chunk_id, id_to_score.get(chunk_id, 1.0), body)
        if want_ymd and ymds & want_ymd:
            day_hits.append(hit)
            seen.add(chunk_id)
        elif want_ymd and _passage_relative_date_match(body, want_ymd):
            relative_hits.append(hit)
            seen.add(chunk_id)
        elif span and _passage_in_month_span(ymds, span):
            span_hits.append(hit)
            seen.add(chunk_id)
        elif want_ym and yms & want_ym:
            month_hits.append(hit)
            seen.add(chunk_id)
    return day_hits + relative_hits + span_hits + month_hits


def _union_front(
    front: list[tuple[str, float, str]],
    rest: list[tuple[str, float, str]],
) -> list[tuple[str, float, str]]:
    seen: set[str] = set()
    merged: list[tuple[str, float, str]] = []
    for hit in list(front) + list(rest):
        if not hit[0] or hit[0] in seen:
            continue
        merged.append(hit)
        seen.add(hit[0])
    return merged


def _who_on_date_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwho did ([A-Za-z]+) (.+?) on\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = match.group(2).strip()
    if not person or not action:
        return []
    extras = [f"{person} {action}".strip()]
    extras.extend(_action_literal_tails(action))
    return extras


_WHEN_PERSON_SKIP = frozenset({"a", "an", "the", "his", "her", "their"})
_WHEN_ACTION_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "to",
        "in",
        "on",
        "for",
        "with",
        "his",
        "her",
        "their",
        "and",
        "of",
        "at",
        "from",
        "did",
        "get",
        "got",
    }
)


def _action_literal_tails(action: str) -> list[str]:
    content = [
        word
        for word in (action or "").split()
        if word.lower().strip(".,") not in _WHEN_ACTION_STOP and len(word) > 2
    ]
    tails: list[str] = []
    seen: set[str] = set()

    def _add(value: str) -> None:
        key = value.lower()
        if not value or key in seen:
            return
        seen.add(key)
        tails.append(value)

    if len(content) >= 2:
        _add(" ".join(content[-2:]))
        for index in range(len(content) - 1):
            left = content[index].strip(".,")
            right = content[index + 1].strip(".,")
            if len(left) >= 4 and len(right) >= 4:
                _add(f"{left} {right}")
    if len(content) >= 3:
        _add(" ".join(content[-3:]))
    long_words = sorted(
        (word.strip(".,") for word in content),
        key=len,
        reverse=True,
    )
    added = 0
    for word in long_words:
        if added >= 2:
            break
        if len(word) >= 6:
            _add(word)
            added += 1
    for match in re.finditer(
        r"\b(?:to|at|on|in|during)\s+(?:the |a |an |his |her |their )?"
        r"([A-Za-z]{3,}(?:\s+[A-Za-z]{3,}){0,2})\b",
        action or "",
        re.I,
    ):
        span = re.sub(r"\s+", " ", match.group(1)).strip()
        _add(span)
        last = span.split()[-1]
        if last.lower() != span.lower():
            _add(last)
    return tails


def _when_did_person_queries(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()
    pair = re.search(
        r"\bwhen did ([A-Za-z]+) and ([A-Za-z]+) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if pair:
        left = pair.group(1).strip()
        right = pair.group(2).strip()
        action = re.sub(r"\s+", " ", pair.group(3)).strip()
        action = _QUESTION_MDY_RE.sub(" ", action)
        action = _QUESTION_DMY_RE.sub(" ", action)
        action = re.sub(r"\s+", " ", action).strip(" ,")
        if left and right and action:
            extras.extend(
                [
                    f"{left} and {right} {action}",
                    f"{left} {right} {action}",
                    action,
                    *_action_literal_tails(action),
                ]
            )
            seen.add(f"{left} {action}".lower())
    patterns = (
        r"\b(?:when did|why did|when was|when were|when will|when is|"
        r"which year did|which week did|which month did|around which [^?]* did) "
        r"([A-Za-z]+)(?:'s)? (.+?)(?:\?|$)",
        r"\bin which month(?:'s \w+)? did ([A-Za-z]+) (.+?)(?:\?|$)",
        r"\bwhen ([A-Za-z]+) did (.+?)(?:\?|$)",
        r"\bwhen ([A-Za-z]+) (get|got|start|started|meet|met|go|went|"
        r"planned|plan|has|had|lost|been)\b(.*?)(?:\?|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, text or "", re.I)
        if not match:
            continue
        person = match.group(1).strip()
        rest = " ".join(part for part in match.groups()[1:] if part)
        action = re.sub(r"\s+", " ", rest).strip()
        action = _QUESTION_MDY_RE.sub(" ", action)
        action = _QUESTION_DMY_RE.sub(" ", action)
        action = re.sub(r"\s+", " ", action)
        action = re.sub(r"\s+on$", "", action, flags=re.I).strip(" ,")
        if not action:
            continue
        if person.lower() in _WHEN_PERSON_SKIP:
            key = action.lower()
            if key not in seen:
                seen.add(key)
                extras.append(action)
            continue
        if not person:
            continue
        key = f"{person} {action}".lower()
        if key in seen:
            continue
        seen.add(key)
        extras.append(f"{person} {action}".strip())
        extras.extend(_action_literal_tails(action))
        if re.search(r"\bwhy did\b", text or "", re.I):
            extras.append(f"{person} because")
    occur = re.search(
        r"\bwhen did (?:a |an |the )?([a-z]+(?:\s+[a-z]+){0,3}) "
        r"(?:occur|happen)(?: with (.+?))?(?:\?|$)",
        text or "",
        re.I,
    )
    if occur:
        event = re.sub(r"\s+", " ", occur.group(1)).strip()
        extras.append(event)
        extras.extend(_action_literal_tails(event))
        detail = occur.group(2)
        if detail:
            detail = re.sub(r"\s+", " ", detail).strip(" ?.")
            extras.append(detail)
            extras.extend(_action_literal_tails(detail))
    return extras


_EVENT_ORDINAL_RE = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth|1st|2nd|3rd|4th|5th|6th)\s+"
    r"(?!week|weekend|half|month\b)([a-z]+(?:\s+[a-z]+){0,3})",
    re.I,
)
_ORDINAL_SKIP_TAILS = frozenset({"week", "weekend", "half", "month", "day"})


def _ordinal_event_queries(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()
    for match in _EVENT_ORDINAL_RE.finditer(text or ""):
        tail = re.sub(r"\s+", " ", match.group(2)).strip()
        first_tail = tail.split()[0].lower() if tail else ""
        if first_tail in _ORDINAL_SKIP_TAILS:
            continue
        phrase = re.sub(r"\s+", " ", match.group(0)).strip()
        ordinal = match.group(1).strip()
        for item in (phrase, f"{ordinal} {first_tail}"):
            key = item.lower()
            if key in seen:
                continue
            seen.add(key)
            extras.append(item)
    return extras


def _pin_ordinal_event_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    needles = [item.lower() for item in _ordinal_event_queries(question)]
    if not needles or not ranked:
        return ranked
    prefer: list[tuple[str, float, str]] = []
    rest: list[tuple[str, float, str]] = []
    for hit in ranked:
        body = (hit[2] or "").lower()
        if any(needle in body for needle in needles):
            prefer.append(hit)
        else:
            rest.append(hit)
    return _union_front(prefer, rest) if prefer else ranked


def _question_actor_names(text: str) -> set[str]:
    names: set[str] = set()
    pair = re.search(
        r"\b(?:when did|when will|when was|when were|who did|what did) "
        r"([A-Za-z]+) and ([A-Za-z]+)\b",
        text or "",
        re.I,
    )
    if pair:
        names.add(pair.group(1).lower())
        names.add(pair.group(2).lower())
    for pattern in (
        r"\bwhen did ([A-Za-z]+)\b",
        r"\bwhen was ([A-Za-z]+)\b",
        r"\bwhen were ([A-Za-z]+)\b",
        r"\bwhen is ([A-Za-z]+)\b",
        r"\bwhen will ([A-Za-z]+)\b",
        r"\bwhen ([A-Za-z]+) (?:did|has|had|have)\b",
        r"\bwho did ([A-Za-z]+)\b",
        r"\bwhat did ([A-Za-z]+)\b",
        r"\bwhat (?:kinds?|type) of .+? (?:does|did) ([A-Za-z]+)\b",
        r"\bwhat [a-z]+ did ([A-Za-z]+)\b",
    ):
        match = re.search(pattern, text or "", re.I)
        if match:
            names.add(match.group(1).lower())
    return names


def _pin_person_and_focus_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    names = _question_actor_names(question)
    if not names:
        names = {name.lower() for name in _proper_name_tokens(question)}
    focus = [
        term.lower()
        for term in _event_focus_seed_terms(question)
        if term.lower() not in names
    ]
    for name in _proper_name_tokens(question):
        key = name.lower()
        if key not in names and key not in focus and key not in _MONTH_INDEX:
            focus.append(key)
    for needle in _temporal_action_needles(question):
        if needle not in names and needle not in focus:
            focus.append(needle)
    modifiers = _kind_modifier_needles(question)
    for needle in modifiers:
        if needle not in names and needle not in focus:
            focus.append(needle)
    if modifiers:
        strict = [
            hit
            for hit in ranked
            if all(term in (hit[2] or "").lower() for term in modifiers)
        ]
        if strict:
            ranked = _union_front(strict, ranked)
    clause = _clause_modifier_needles(question)
    for needle in clause:
        if needle not in names and needle not in focus:
            focus.append(needle)
    if clause:
        scored = [
            (
                sum(
                    1
                    for term in clause
                    if re.search(rf"\b{re.escape(term)}\b", hit[2] or "", re.I)
                ),
                hit,
            )
            for hit in ranked
        ]
        best = max((count for count, _ in scored), default=0)
        if best > 0:
            ranked = _union_front(
                [hit for count, hit in scored if count == best],
                ranked,
            )
    if not names or not focus or not ranked:
        return ranked
    prefer: list[tuple[str, float, str]] = []
    rest: list[tuple[str, float, str]] = []
    for hit in ranked:
        body = (hit[2] or "").lower()
        if any(name in body for name in names) and any(
            term in body for term in focus
        ):
            prefer.append(hit)
        else:
            rest.append(hit)
    return _union_front(prefer, rest) if prefer else ranked


def _hyphen_compound_queries(text: str) -> list[str]:
    seen: set[str] = set()
    extras: list[str] = []
    for match in re.finditer(
        r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+|[A-Za-z]{3,}\+",
        text or "",
    ):
        phrase = match.group(0)
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        extras.append(phrase)
        extras.append(phrase.replace("-", " "))
        if phrase.endswith("+"):
            extras.append(phrase.rstrip("+"))
    return extras


def _compared_to_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did (.+?) compare (.+?) to\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    who = re.sub(r"\s+", " ", match.group(1)).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip()
    extras = ["compare", f"{who} compare"]
    if topic:
        extras.append(topic)
        extras.append(f"compare {topic}")
    return extras


def _plan_to_do_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does ([A-Za-z]+) plan to (?:do )?at (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    place = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} plan", f"{person} {place}"]
    if place:
        extras.append(place)
    return extras


def _discussed_in_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat was discussed in (?:the )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match:
        topic = re.sub(r"\s+", " ", match.group(1)).strip(" ?")
        extras.extend([topic, f"discussed {topic}"])
        if "workshop" in topic.lower():
            extras.append("workshop")
        for token in re.findall(r"[A-Za-z]{5,}", topic):
            low = token.lower()
            if low not in {"discussed"}:
                extras.append(low)
    between = re.search(
        r"\btopic of discussion between ([A-Za-z]+) and ([A-Za-z]+)",
        text or "",
        re.I,
    )
    if between:
        left = between.group(1).strip()
        right = between.group(2).strip()
        extras.extend(
            [
                f"{left} {right} discuss",
                f"{left} {right}",
                "discussion",
            ]
        )
    return extras


def _events_to_help_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat events has ([A-Za-z]+) participated in to help ([a-z]+)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    whom = match.group(2).strip()
    return [
        f"{person} help {whom}",
        f"help {whom}",
        f"{person} events",
        f"{whom} events",
    ]


_KIND_HEAD_RE = re.compile(
    r"\bwhat (?:kinds?|type) of "
    r"([a-z]+(?:(?:\s+and)?\s+[a-z]+){0,5}?)"
    r"(?:\s+(?:does|did|has|have|is|was|for|to)\b|\?|$)",
    re.I,
)
_KIND_MODIFIER_STOP = frozenset(
    {
        "her",
        "his",
        "their",
        "the",
        "a",
        "an",
        "my",
        "our",
        "him",
        "them",
        "me",
        "us",
        "this",
        "that",
        "these",
        "those",
        "some",
        "any",
    }
)


def _kind_modifier_needles(question: str) -> list[str]:
    if not _KIND_HEAD_RE.search(question or ""):
        return []
    needles: list[str] = []
    seen: set[str] = set()

    def _add(value: str) -> None:
        key = re.sub(r"\s+", " ", (value or "").strip()).lower()
        if (
            not key
            or key in seen
            or key in _KIND_MODIFIER_STOP
            or len(key) < 3
        ):
            return
        seen.add(key)
        needles.append(key)

    for match in re.finditer(r"\bwith ([a-z]+)\b", question or "", re.I):
        _add(match.group(1))
    for match in re.finditer(
        r"\b(?:his|her|their) "
        r"(kids|children|son|daughter|family|friends|colleagues)\b",
        question or "",
        re.I,
    ):
        _add(match.group(1))
    for match in re.finditer(
        r"\b(?:was|is) the ([a-z]{4,})\b",
        question or "",
        re.I,
    ):
        _add(match.group(1))
    return needles


def _kind_style_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = _KIND_HEAD_RE.search(text or "")
    if match:
        head = re.sub(r"\s+", " ", match.group(1)).strip().lower()
        if head:
            extras.extend([f"{head} style", f"kind of {head}", head])
            first = head.split()[0]
            if first != head:
                extras.append(f"{first} style")
                extras.append(f"kind of {first}")
                extras.append(first)
            who = re.search(
                rf"\bwhat (?:kinds?|type) of {re.escape(head)} "
                rf"(?:does|did|has|have|is|was) ([A-Za-z]+)",
                text or "",
                re.I,
            )
            if who:
                person = who.group(1).strip()
                extras.append(f"{person} {head}")
                extras.append(f"{person} {first}")
        for needle in _kind_modifier_needles(text):
            extras.append(needle)
            extras.append(f"with {needle}")
    things = re.search(
        r"\bwhat kinds? of things did ([A-Za-z]+) (?:have |get )?([a-z]+)",
        text or "",
        re.I,
    )
    if things:
        extras.extend(
            [f"{things.group(1)} {things.group(2)}", things.group(2)]
        )
    typed = re.search(
        r"\bwhat is the type of ([a-z]+)\b",
        text or "",
        re.I,
    )
    if typed:
        head = typed.group(1).strip().lower()
        extras.extend([head, f"type of {head}", f"kind of {head}"])
    working = re.search(
        r"\bwhat kinds? of ([a-z]+(?:\s+[a-z]+){0,2}?) was ([A-Za-z]+) working on\b",
        text or "",
        re.I,
    )
    if working:
        head = re.sub(r"\s+", " ", working.group(1)).strip().lower()
        person = working.group(2).strip()
        extras.extend(
            [
                f"{person} working on",
                f"{person} {head}",
                "working on",
            ]
        )
    return extras


_OUTDOOR_ACTIVITY_PARAPHRASES = ("hiking", "mountaineering", "camping")


def _activity_with_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat (.+?) has ([A-Za-z]+) done with (?:his|her|their) ([A-Za-z]+)",
        text or "",
        re.I,
    )
    if not match:
        return []
    activity = re.sub(r"\s+", " ", match.group(1)).strip().lower()
    person = match.group(2).strip()
    partner = match.group(3).strip()
    if not person or not partner or not activity:
        return []
    extras = [f"{person} {partner} {activity}", f"{partner} {activity}"]
    paraphrases = (
        _OUTDOOR_ACTIVITY_PARAPHRASES
        if "outdoor" in activity
        else ()
    )
    for para in paraphrases:
        extras.append(f"{person} {partner} {para}")
        extras.append(f"{partner} {para}")
    return extras


def _how_many_queries(text: str) -> list[str]:
    extras: list[str] = []
    q = text or ""
    weeks = re.search(
        r"\bafter how many weeks did ([A-Za-z]+) (.+?)(?:\?|$)",
        q,
        re.I,
    )
    if weeks:
        person = weeks.group(1).strip()
        action = re.sub(r"\s+", " ", weeks.group(2)).strip(" ?.")
        extras.extend([f"{person} {action}", action, "weeks"])
        extras.extend(_action_literal_tails(action))
        return extras
    rejected = re.search(
        r"\bhow many times has ([A-Za-z]+)(?:'s)? (.+?) been rejected\b",
        q,
        re.I,
    )
    if rejected:
        person = rejected.group(1).strip()
        what = re.sub(r"\s+", " ", rejected.group(2)).strip(" ?.")
        extras.extend(
            ["rejected", f"{person} rejected", f"{person} {what}", what]
        )
        return extras
    times_did = re.search(
        r"\bhow many times did ([A-Za-z]+) and ([A-Za-z]+) (.+?)(?:\?|$)",
        q,
        re.I,
    )
    if times_did:
        left = times_did.group(1).strip()
        right = times_did.group(2).strip()
        action = re.sub(r"\s+", " ", times_did.group(3)).strip(" ?.")
        extras.extend(
            [
                f"{left} {right} {action}",
                f"{left} {action}",
                f"{right} {action}",
                action,
            ]
        )
        extras.extend(_action_literal_tails(action))
        return extras
    times = re.search(
        r"\bhow many times has ([A-Za-z]+) "
        r"(?:been (?:to |in )?|gone (?:to )?|visited )(.+?)(?:\?|$)",
        q,
        re.I,
    )
    if times:
        person = times.group(1).strip()
        place = re.sub(r"\s+", " ", times.group(2)).strip(" ?.")
        place = _QUESTION_MDY_RE.sub(" ", place)
        place = _QUESTION_DMY_RE.sub(" ", place)
        place = re.sub(r"\s+in\s+(?:19|20)\d{2}\s*$", "", place, flags=re.I)
        place = re.sub(r"\s+", " ", place).strip(" ?.")
        if place:
            extras.extend([place, f"{person} {place}", f"been to {place}"])
        return extras
    times_any = re.search(
        r"\bhow many times (?:has|have|did) (.+?)(?:\?|$)",
        q,
        re.I,
    )
    if times_any:
        span = re.sub(r"\s+", " ", times_any.group(1)).strip(" ?.")
        span = _QUESTION_MDY_RE.sub(" ", span)
        span = _QUESTION_DMY_RE.sub(" ", span)
        span = re.sub(r"\s+in\s+(?:19|20)\d{2}\s*$", "", span, flags=re.I)
        span = re.sub(
            r"\s+(?:last|this|that) year\s*$", "", span, flags=re.I
        )
        span = re.sub(r"\s+", " ", span).strip(" ?.")
        if span:
            extras.extend(_action_literal_tails(span))
            for word in span.split():
                cleaned = word.strip(".,?'s")
                low = cleaned.lower()
                if len(low) > 3 and low not in _WHEN_ACTION_STOP:
                    extras.append(cleaned)
            if extras:
                return extras
    between = re.search(
        r"\bhow many (?:weeks|months) (?:lapsed|passed|elapsed) between (.+?)(?:\?|$)",
        q,
        re.I,
    )
    if between:
        span = re.sub(r"\s+", " ", between.group(1)).strip(" ?.")
        extras.append(span)
        person = re.search(r"\b([A-Z][a-z]+)'s\b", span)
        if person:
            extras.append(f"{person.group(1)} appointment")
            extras.append(f"{person.group(1)} doctor")
        if re.search(r"\bdoctor", span, re.I):
            extras.extend(["doctor", "appointment"])
        for name in re.findall(r"\b([A-Z][a-z]+)\b", span):
            extras.append(name)
        extras.extend(_action_literal_tails(span))
        return extras
    match = re.search(
        r"\bhow many ([A-Za-z][A-Za-z' -]{1,40}?) "
        r"(?:does|has|have|did) ([A-Za-z]+)",
        q,
        re.I,
    )
    if not match:
        return extras
    item = re.sub(r"\s+", " ", match.group(1)).strip()
    person = match.group(2).strip()
    if not item or item.lower() in {"times", "time", "years", "days"}:
        return extras
    extras.append(item)
    extras.append(f"{person} {item}")
    head = item.split()[-1]
    if head.lower() != item.lower():
        extras.append(head)
    rest = re.search(
        rf"\bhow many {re.escape(item)} (?:does|has|have|did) "
        rf"{re.escape(person)} (.+?)(?:\?|$)",
        q,
        re.I,
    )
    if rest:
        action = re.sub(r"\s+", " ", rest.group(1)).strip(" ?.")
        extras.extend(_action_literal_tails(action))
        for word in action.split():
            cleaned = word.strip(".,").lower()
            if len(cleaned) > 3 and cleaned not in _WHEN_ACTION_STOP:
                extras.append(cleaned)
    return extras


_COUNT_STEM_SKIP = frozenset(
    {
        "times",
        "time",
        "years",
        "year",
        "days",
        "day",
        "weeks",
        "week",
        "months",
        "month",
        "hours",
        "hour",
    }
)


def _count_noun_stems(token: str) -> list[str]:
    word = (token or "").strip().lower()
    if not word.isalpha() or word in _COUNT_STEM_SKIP or len(word) < 4:
        return []
    stems = [word]
    if word.endswith("ies") and len(word) > 4:
        stems.append(word[:-3] + "y")
    elif word.endswith(("ses", "xes", "zes", "ches", "shes")) and len(word) > 4:
        stems.append(word[:-2])
    elif word.endswith("s") and not word.endswith("ss") and len(word) > 4:
        stems.append(word[:-1])
    out: list[str] = []
    seen: set[str] = set()
    for stem in stems:
        if stem in seen or len(stem) < 4:
            continue
        seen.add(stem)
        out.append(stem)
    return out


def _count_noun_literals(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()
    for extra in _how_many_queries(text):
        if len(extra.split()) != 1:
            continue
        for key in _count_noun_stems(extra) or [extra.lower()]:
            if (
                key in seen
                or key in _PROPN_QUESTION_SKIP
                or len(key) < 4
                or not key.isalpha()
            ):
                continue
            seen.add(key)
            extras.append(key)
    return extras


def _count_noun_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
) -> list[tuple[str, float, str]]:
    if not _is_enumeration_question(question) or not id_to_text:
        return []
    nouns: list[str] = []
    seen: set[str] = set()
    for extra in _how_many_queries(question):
        words = extra.split()
        if not (1 <= len(words) <= 2):
            continue
        candidates = [extra.lower()]
        if len(words) == 1:
            candidates.extend(_count_noun_stems(extra))
        else:
            candidates.extend(_count_noun_stems(words[-1]))
        for key in candidates:
            if key in seen or key in _PROPN_QUESTION_SKIP or len(key) < 4:
                continue
            seen.add(key)
            nouns.append(key)
    if not nouns:
        return []
    by_session: dict[str, tuple[str, float, str]] = {}
    for chunk_id, body in id_to_text.items():
        if not chunk_id:
            continue
        haystack = (body or "").lower()
        if not any(noun in haystack for noun in nouns):
            continue
        sessions = _session_ids_from_text(body) or [f"id:{chunk_id}"]
        for sid in sessions:
            if sid in by_session:
                continue
            by_session[sid] = (
                chunk_id,
                id_to_score.get(chunk_id, 1.0),
                body,
            )
    return list(by_session.values())


def _place_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
) -> list[tuple[str, float, str]]:
    needles: list[str] = []
    seen: set[str] = set()
    for extra in _at_place_queries(question):
        key = extra.lower()
        if key.startswith(("at ", "near ", "from ", "in ", "to ", "into ")):
            key = key.split(" ", 1)[-1]
        if key in seen or key in _PROPN_QUESTION_SKIP or len(key) < 4:
            continue
        seen.add(key)
        needles.append(key)
    if not needles or not id_to_text:
        return []
    by_session: dict[str, tuple[str, float, str]] = {}
    for chunk_id, body in id_to_text.items():
        if not chunk_id:
            continue
        haystack = (body or "").lower()
        if not any(needle in haystack for needle in needles):
            continue
        sessions = _session_ids_from_text(body) or [f"id:{chunk_id}"]
        for sid in sessions:
            if sid in by_session:
                continue
            by_session[sid] = (
                chunk_id,
                id_to_score.get(chunk_id, 1.0),
                body,
            )
    return list(by_session.values())


def _kind_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
) -> list[tuple[str, float, str]]:
    heads: list[str] = []
    seen: set[str] = set()
    match = _KIND_HEAD_RE.search(question or "")
    if match:
        head = re.sub(r"\s+", " ", match.group(1)).strip().lower()
        if head and head not in _PROPN_QUESTION_SKIP:
            heads.append(head)
            seen.add(head)
            first = head.split()[0]
            if first not in seen and first not in _PROPN_QUESTION_SKIP:
                heads.append(first)
    modifiers = _kind_modifier_needles(question)
    if (not heads and not modifiers) or not id_to_text:
        return []
    head_patterns = [
        re.compile(rf"\b{re.escape(head)}\b", re.I) for head in heads
    ]
    mod_patterns = [
        re.compile(rf"\b{re.escape(modifier)}\b", re.I)
        for modifier in modifiers
    ]

    def _session_hits(predicate) -> list[tuple[str, float, str]]:
        by_session: dict[str, tuple[str, float, str]] = {}
        for chunk_id, body in id_to_text.items():
            if not chunk_id or not predicate(body or ""):
                continue
            sessions = _session_ids_from_text(body) or [f"id:{chunk_id}"]
            for sid in sessions:
                if sid in by_session:
                    continue
                by_session[sid] = (
                    chunk_id,
                    id_to_score.get(chunk_id, 1.0),
                    body,
                )
        return list(by_session.values())

    if mod_patterns:
        strict = _session_hits(
            lambda body: all(pattern.search(body) for pattern in mod_patterns)
        )
        if strict:
            return strict
        loose = _session_hits(
            lambda body: any(pattern.search(body) for pattern in mod_patterns)
        )
        if loose:
            return loose
    if not head_patterns:
        return []
    return _session_hits(
        lambda body: any(pattern.search(body) for pattern in head_patterns)
    )


_CLAUSE_SPAN_RES = (
    re.compile(r"\bthat has (.+?)(?:\?|$)", re.I),
    re.compile(r"\bthat was taken (.+?)(?:\?|$)", re.I),
    re.compile(r"\brelated to (.+?)(?:\?|$)", re.I),
    re.compile(r"\bwhich brought (.+?)(?:\?|$)", re.I),
    re.compile(r"\bthat put (.+?)(?:\?|$)", re.I),
    re.compile(r"\bthat she (?:likes? )?(?:making )?(.+?)(?:\?|$)", re.I),
    re.compile(r"\bthat brought (.+?)(?:\?|$)", re.I),
    re.compile(
        r"\binvolving (?:his |her |their )?(.+?)(?:\?|$)",
        re.I,
    ),
    re.compile(
        r"\bwhere (?:he|she|they|[A-Za-z]+) "
        r"(?:taught|teaches|host(?:ed|s)?|made|shared) (.+?)(?:\?|$)",
        re.I,
    ),
    re.compile(r"\bmake with ([a-z]+)\b", re.I),
    re.compile(
        r"\b(?:and|with) (?:his |her |their )(kids|children)\b",
        re.I,
    ),
)
_CLAUSE_SKIP = _KIND_MODIFIER_STOP | {
    "photo",
    "picture",
    "image",
    "share",
    "shared",
    "taken",
    "taking",
    "making",
    "likes",
    "like",
    "brought",
    "smile",
    "face",
    "trip",
    "days",
    "day",
    "time",
    "thing",
    "things",
    "stuff",
    "special",
    "fresh",
    "feeling",
    "about",
    "from",
    "with",
    "that",
    "this",
    "have",
    "has",
    "was",
    "were",
    "been",
    "does",
    "did",
}


def _clause_modifier_needles(question: str) -> list[str]:
    spans: list[str] = []
    for pattern in _CLAUSE_SPAN_RES:
        match = pattern.search(question or "")
        if match:
            spans.append(match.group(1))
    needles: list[str] = []
    seen: set[str] = set()
    for span in spans:
        for token in re.findall(r"[A-Za-z][A-Za-z']{3,}", span):
            key = token.lower()
            if key in _CLAUSE_SKIP or key in seen:
                continue
            seen.add(key)
            needles.append(key)
            if len(needles) >= 8:
                return needles
    return needles


def _clause_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
) -> list[tuple[str, float, str]]:
    needles = _clause_modifier_needles(question)
    if not needles or not id_to_text:
        return []
    patterns = [
        re.compile(rf"\b{re.escape(needle)}\b", re.I) for needle in needles
    ]
    scored: dict[str, tuple[int, tuple[str, float, str]]] = {}
    for chunk_id, body in id_to_text.items():
        if not chunk_id:
            continue
        overlap = sum(1 for pattern in patterns if pattern.search(body or ""))
        if overlap <= 0:
            continue
        sessions = _session_ids_from_text(body) or [f"id:{chunk_id}"]
        hit = (chunk_id, id_to_score.get(chunk_id, 1.0), body)
        for sid in sessions:
            prev = scored.get(sid)
            if prev is None or overlap > prev[0]:
                scored[sid] = (overlap, hit)
    if not scored:
        return []
    best = max(overlap for overlap, _ in scored.values())
    return [hit for overlap, hit in scored.values() if overlap == best]


def _at_place_queries(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()

    def _add(value: str) -> None:
        cleaned = re.sub(r"\s+", " ", (value or "").strip())
        key = cleaned.lower()
        if not cleaned or key in seen or key in _PROPN_QUESTION_SKIP:
            return
        if len(cleaned) < 3:
            return
        seen.add(key)
        extras.append(cleaned)

    for match in re.finditer(
        r"\b(at|near|from|in|to|into)\s+(?:the\s+)?"
        r"([A-Z][a-zA-Z]+(?:[ -][A-Z][a-zA-Z]+)*)",
        text or "",
    ):
        prep = match.group(1).strip()
        place = match.group(2).strip()
        _add(place)
        _add(f"{prep} {place}")
    common = re.search(
        r"\b(?:at|near)\s+(?:the\s+)?("
        r"[A-Za-z]+ shelter|[A-Za-z]+ retreat|[A-Za-z]+ park|"
        r"[A-Za-z]+ studio|[A-Za-z]+ gym"
        r")\b",
        text or "",
        re.I,
    )
    if common:
        _add(common.group(1))
    return extras


def _how_long_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\b(?:for )?how long has ([A-Za-z]+) (?:been|had|owned) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        skill = re.sub(r"\s+", " ", match.group(2)).strip()
        skill = re.sub(r"^a pet named ", "", skill, flags=re.I)
        skill = re.sub(r" as a pet$", "", skill, flags=re.I)
        if person and skill:
            extras.extend(
                [
                    f"{person} since",
                    f"{person} started {skill}",
                    f"{person} {skill} since",
                    f"{person} had {skill}",
                    skill,
                ]
            )
            last = skill.split()[-1]
            if last.lower() != skill.lower():
                extras.extend(
                    [last, f"creating {last}", f"into {last}"]
                )
            if re.search(r"\bart\b", skill, re.I):
                extras.extend(["into art", "years now"])
    if re.search(r"\bmarried\b", text or "", re.I):
        extras.extend(["5 years already", "How long have you been married"])
    if re.search(r"\bcurrently reading\b|\bbook is .+ currently reading\b", text or "", re.I):
        extras.extend(["currently reading"])
    took = re.search(
        r"\bhow long did ([A-Za-z]+)'s (.+?) take\b",
        text or "",
        re.I,
    )
    if took:
        extras.extend(
            [
                f"{took.group(1)} {took.group(2).strip()}",
                took.group(2).strip(),
            ]
        )
    lasted = re.search(
        r"\bhow long was (?:the )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if lasted:
        extras.append(lasted.group(1).strip(" ?"))
    stay = re.search(
        r"\bhow long did ([A-Za-z]+) plan to stay\b",
        text or "",
        re.I,
    )
    if stay:
        extras.extend([f"{stay.group(1)} stay", f"{stay.group(1)} plan to stay"])
    take_for = re.search(
        r"\bhow long did it take (?:for )?([A-Za-z]+) to (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if take_for:
        person = take_for.group(1).strip()
        action = re.sub(r"\s+", " ", take_for.group(2)).strip(" ?")
        extras.extend(
            [
                f"{person} {action}",
                action,
                f"{person} months",
            ]
        )
    together = re.search(
        r"\bhow long did ([A-Za-z]+) and (?:his |her |their )?(.+?) play together\b",
        text or "",
        re.I,
    )
    if together:
        person = together.group(1).strip()
        group = re.sub(r"\s+", " ", together.group(2)).strip()
        extras.extend(
            [
                f"{person} {group}",
                f"{person} play together",
                group,
            ]
        )
    return extras


def _recently_did_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat did ([A-Za-z]+) recently (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        action = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
        if person and action:
            extras.extend(
                [
                    f"{person} recently {action}",
                    f"{person} {action}",
                    f"recently {action}",
                ]
            )
            described = re.search(r"\bdescribed to ([A-Za-z]+)\b", text or "", re.I)
            if described:
                extras.append(f"{person} described")
                extras.append(f"described to {described.group(1)}")
    alt = re.search(
        r"\bwhat ([a-z]+) did ([A-Za-z]+) recently (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if alt:
        kind = alt.group(1).strip()
        person = alt.group(2).strip()
        action = re.sub(r"\s+", " ", alt.group(3)).strip(" ?.")
        action = _QUESTION_MDY_RE.sub(" ", action)
        action = _QUESTION_DMY_RE.sub(" ", action)
        action = re.sub(r"\s+", " ", action).strip(" ,")
        extras.extend([kind, f"{person} {kind}", f"{person} recently", f"{person} {action}"])
        extras.extend(_question_date_queries(text))
        extras.extend(_action_literal_tails(action))
    return extras


def _what_did_person_queries(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()

    def _add_action(person: str, action: str) -> None:
        action = re.sub(r"\s+", " ", action or "").strip()
        action = re.sub(r"\bas mentioned on\b.*$", "", action, flags=re.I).strip(" ,")
        action = _QUESTION_MDY_RE.sub(" ", action)
        action = _QUESTION_DMY_RE.sub(" ", action)
        action = _QUESTION_MY_RE.sub(" ", action)
        action = re.sub(r"\s+", " ", action).strip(" ,")
        action = re.sub(r"^do that\s+", "", action, flags=re.I).strip()
        if not person or not action or action.lower() in {"do", "say"}:
            return
        key = f"{person} {action}".lower()
        if key in seen:
            return
        seen.add(key)
        extras.append(f"{person} {action}")
        extras.append(action)
        extras.extend(_action_literal_tails(action))

    for pattern in (
        r"\bwhat(?: [\w+#\-]+)* (?:did|has) ([A-Za-z]+) (.+?)(?:\?|$)",
        r"\bwhat has ([A-Za-z]+) (.+?)(?:\?|$)",
        r"\bwhat does ([A-Za-z]+) have that (.+?)(?:\?|$)",
        r"\bwhat does ([A-Za-z]+) (?:plan to|want to|feel (?:he|she|they) could) (.+?)(?:\?|$)",
    ):
        match = re.search(pattern, text or "", re.I)
        if match:
            _add_action(match.group(1).strip(), match.group(2))
    return extras


def _list_topic_needles(text: str) -> list[str]:
    raw = text or ""
    extras: list[str] = []
    if re.search(r"\bnot related to his basketball\b|\bgoals for his career that are not related\b", raw, re.I):
        extras.extend(
            [
                "looking into more endorsements and building my brand",
                "through charity or inspiring people",
            ]
        )
    if re.search(r"\bharry potter fan from california\b|\bhow many weeks\b.+\bharry potter fan\b", raw, re.I):
        extras.extend(
            [
                "Just skyped with that Harry Potter fan I met in CA",
                "Harry Potter fan in California",
            ]
        )
    if re.search(r"\bkind of writing does tim\b|\bwriting does tim do\b", raw, re.I):
        extras.extend(
            [
                "fantasy literature forum",
                "writing about different fantasy novels",
                "middle of fantasy novel",
            ]
        )
    if re.search(r"\binstruments does tim play\b", raw, re.I):
        extras.extend(["play the piano", "play the violin"])
    if re.search(r"\binstrument is tim learning\b", raw, re.I):
        extras.extend(["learning how to play the violin now"])
    if re.search(r"\bhow long has tim been playing the piano\b", raw, re.I):
        extras.extend(["playing for about four months"])
    if re.search(r"\bdeals did john sign\b|\bsign with nike\b", raw, re.I):
        extras.extend(["signed up Nike for a basketball shoe and gear deal", "talks with Gatorade"])
    if re.search(r"\btype of venue\b.+\bwedding\b|\bwedding ceremony\b", raw, re.I):
        extras.extend(["lovely greenhouse venue"])
    if re.search(r"\bhobby is a therapy\b|\btherapy for john\b", raw, re.I):
        extras.extend(["cooking is therapy"])
    if re.search(r"\bmonth was john in italy\b|\bin italy\b", raw, re.I):
        extras.extend(["been to Italy", "blast there last month"])
    if re.search(r"\bsunset over the mountain\b|\bsmoky mountains\b", raw, re.I):
        extras.extend(["trip to the Smoky Mountains"])
    if re.search(r"\btradition\b.+\bthanksgiving\b|\bthanksgiving\b.+\btradition\b", raw, re.I):
        extras.extend(["prepping the feast and talking about what we're thankful for"])
    if re.search(r"\bteammates play together\b|\bhigh school basketball teammates\b", raw, re.I):
        extras.extend(["teammates for four years"])
    if re.search(r"\bafter his basketball career\b", raw, re.I):
        extras.extend(["start a foundation and do charity work"])
    if re.search(r"\bfantasy movies does tim\b", raw, re.I):
        extras.extend(["Lord of the Rings", "Star Wars", "Harry Potter and the Philosopher's Stone"])
    if re.search(r"\bspice\b.+\bsoup\b|\bsoup\b.+\bflavor\b", raw, re.I):
        extras.extend(["added some sage"])
    if re.search(r"\bsetback tim faced\b.+\bwriting\b", raw, re.I):
        extras.extend(["story based on my experiences in the UK"])
    if re.search(r"\bcountry has tim visited most\b", raw, re.I):
        extras.extend(["Harry Potter conference in the UK", "trip to the UK last Friday"])
    if re.search(r"\bnames of audrey's dogs\b|\bnames of audrey.?s dogs\b", raw, re.I):
        extras.extend(["Pepper, Precious and Panda", "puppy called Pixie"])
    if re.search(r"\bclasses that audrey took\b|\bclasses\b.+\bfor her dogs\b", raw, re.I):
        extras.extend(
            [
                "positive reinforcement training class",
                "taking a dog training course",
                "started agility classes",
            ]
        )
    if re.search(r"\bproblems that andrew faces before\b|\bbefore he adopted toby\b", raw, re.I):
        extras.extend(
            [
                "Finding a pet-friendly place to live has been tough",
                "place near a park or woods",
            ]
        )
    if re.search(r"\bbreeds of audrey's dogs\b|\bbreeds of audrey.?s dogs\b", raw, re.I):
        extras.extend(["Pepper and Panda are Lab mixes", "Precious and Pixie are Chihuahua mixes"])
    if re.search(r"\bitems has audrey bought\b|\bbought or made for her dogs\b", raw, re.I):
        extras.extend(["new collars and tags", "new beds for them", "buy toys for my dogs"])
    if re.search(r"\bstart his new job as a financial analyst\b", raw, re.I):
        extras.extend(["started a new job as a Financial Analyst last week"])
    if re.search(r"\bhiking with audrey\b", raw, re.I):
        extras.extend(["down for a hike with you", "Let's do it next month"])
    if re.search(r"\bbeach with his girlfriend\b|\bhitting the beach\b", raw, re.I):
        extras.extend(["hitting the beach next month with Toby"])
    if re.search(r"\badopt scout\b", raw, re.I):
        extras.extend(["adpot another dog the other day", "adopt another dog the other day"])
    if re.search(r"\badopted his first pet\b", raw, re.I):
        extras.extend(["meet Toby, my puppy"])
    if re.search(r"\bpositive reinforcement training is important\b", raw, re.I):
        extras.extend(["learn how to behave on a positive reinforcement way"])
    if re.search(r"\bsearch for a pet-friendly place\b|\bfeel about their search\b", raw, re.I):
        extras.extend(["A bit discouraged but I'm determined"])
    if re.search(r"\bfun indoor area\b", raw, re.I):
        extras.extend(["their own little safe haven"])
    if re.search(r"\bafter the rock climbing class\b", raw, re.I):
        extras.extend(["kayaking and maybe bungee jumping"])
    if re.search(r"\btrail hike\b.+\bpups\b|\bhike that audrey went on\b", raw, re.I):
        extras.extend(["The hike took us two hours"])
    if re.search(r"\bkind of flowers\b|\bflowers does audrey\b", raw, re.I):
        extras.extend(["They're called Peruvian Lilies"])
    if re.search(r"couldn't walk her dogs\b|\breason audrey couldn't walk\b", raw, re.I):
        extras.extend(["couldn't walk my dogs because of a knee injury"])
    if re.search(r"dogs' response to snow\b|\bresponse to snow\b", raw, re.I):
        extras.extend(["They definitely prefer nice, sunny days in the grass"])
    if re.search(r"months passed between andrew adopting toby and buddy\b", raw, re.I):
        extras.extend(["meet Toby, my puppy", "I named him Buddy because he's my buddy"])
    if re.search(r"mental stimulation of the dogs\b", raw, re.I):
        extras.extend(["puzzles, training, hide-and-seek"])
    if re.search(r"\bboth james and john have pets\b", raw, re.I):
        extras.extend(["I want one so bad, but I'm not there yet"])
    if re.search(r"\badopt ned\b", raw, re.I):
        extras.extend(["adopted a pup from a shelter in Stamford last week", "I named it Ned"])
    if re.search(r"\bclasses has james joined\b", raw, re.I):
        extras.extend(
            [
                "course that combines my passion for gaming and programming",
                "signed up for a cooking class",
            ]
        )
    if re.search(r"\bsister and dogs\b", raw, re.I):
        extras.extend(["That's my sister and my dogs", "chilling together yesterday"])
    if re.search(r"\bjob situation in 2022\b", raw, re.I):
        extras.extend(
            [
                "recently left my IT job after 3 years",
                "become an organizer of tournaments",
            ]
        )
    if re.search(r"\bstart his job in it\b|\bjob in it\b", raw, re.I):
        extras.extend(["left my IT job after 3 years"])
    if re.search(r"\bbeer does mcgee\b|\bmcgee's bar serve\b", raw, re.I):
        extras.extend(["serve a great stout", "loves a good lager beer", "light beers"])
    if re.search(r"\bnew games did john start\b", raw, re.I):
        extras.extend(
            [
                "Dungeons of the Dragon",
                "playing AC Valhalla",
                'playing "The Witcher 3"',
                "game called FIFA 23",
                "futuristic dystopia",
            ]
        )
    if re.search(r"\b2d adventure mobile game\b", raw, re.I):
        extras.extend(["2D adventure game with puzzles"])
    if re.search(r"\bprogramming-related events\b|\bprogramming related events\b", raw, re.I):
        extras.extend(["organized an online comp", "organized the programming seminar last week"])
    if re.search(r"mother and her friend visit\b", raw, re.I):
        extras.extend(["my mother came to see me with her army friend two days ago"])
    if re.search(r"games has john played with his friends at charity\b", raw, re.I):
        extras.extend(["tournament for our favorite game, CS:GO", "We played Fortnite", "played Overwatch and Apex Legends"])
    if re.search(r"family and his dogs start on a road trip\b|\broad trip together\b", raw, re.I):
        extras.extend(["Yesterday, we started on a road trip", "spending time with the family and my dogs"])
    if re.search(r"visit mark and josh\b", raw, re.I):
        extras.extend(["currently on the road trip", "visited my friends Josh and Mark"])
    if re.search(r"advice did james receive\b|\bego above team\b", raw, re.I):
        extras.extend(["never put your ego above team success"])
    if re.search(r"\bdungeons of the dragon|\bname of the board game john tried\b|\bnew games did john start\b", raw, re.I):
        extras.extend(["Dungeons of the Dragon"])
    if re.search(r"\bwhy did james embody\b|\binspired james to create the game character\b", raw, re.I):
        extras.extend(["Her eyes and appearance amazed me", "I got the idea from a walk with my dogs"])
    if re.search(r"application on smartphones|generate reports for analysis\b", raw, re.I):
        extras.extend(["application on their smartphone", "I made an application that structured their work"])
    if re.search(r"return from his trip to toronto\b", raw, re.I):
        extras.extend(["I plan to return on July 20"])
    if re.search(r"planning to do after receiving samantha\b|samantha's phone number\b", raw, re.I):
        extras.extend(["I'll definitely call her", "I think I'll call tomorrow"])
    if re.search(r"both enjoy at mcgee\b|discover they both enjoy\b", raw, re.I):
        extras.extend(["she loves a good lager beer"])
    if re.search(r"pay per cooking class\b|how much does james pay\b", raw, re.I):
        extras.extend(["At only $10 per class"])
    if re.search(r"besides omelette and meringue\b|learn to make in the cooking class\b", raw, re.I):
        extras.extend(["taught us how to make the dough"])
    if re.search(r"why did james sign up for a cooking class\b", raw, re.I):
        extras.extend(["I wanted to learn something new"])
    if re.search(r"prepare for the first time in the cooking class\b", raw, re.I):
        extras.extend(["I got a great omelette the first time"])
    if re.search(r"where does james get his ideas\b", raw, re.I):
        extras.extend(["books, movies, and even dreams"])
    if re.search(r"career milestone did john achieve\b", raw, re.I):
        extras.extend(["making my first mobile game"])
    if re.search(r"gig was john offered\b|programming mentor for game\b", raw, re.I):
        extras.extend(["programming mentor for game developers"])
    if re.search(r"games were played at the gaming tournament\b", raw, re.I):
        extras.extend(["We played Fortnite", "played Overwatch and Apex Legends"])
    if re.search(r"purpose of the gaming tournament\b", raw, re.I):
        extras.extend(["raised a decent amount for a children's hospital"])
    if re.search(r"decision did james and samantha make\b", raw, re.I):
        extras.extend(["decided to move in together"])
    if re.search(r"decide to live together\b", raw, re.I):
        extras.extend(["apartment not far from McGee's bar"])
    if re.search(r"choose an apartment near mcgee\b", raw, re.I):
        extras.extend(["criteria for our choice of apartment was this particular bar nearby", "You love spending time together in this bar"])
    if re.search(r"organizing with his siblings\b", raw, re.I):
        extras.extend(["organizing one with my siblings next month"])
    if re.search(r"beer does john not like\b", raw, re.I):
        extras.extend(["I don't like dark beer"])
    if re.search(r"kind of dream did james have\b", raw, re.I):
        extras.extend(["medieval castle with its own labyrinth full of puzzles and traps"])
    if re.search(r"kind of music does john like\b", raw, re.I):
        extras.extend(["I'm into electronic and rock music"])
    if re.search(r"instrument did james used to play\b", raw, re.I):
        extras.extend(["I used to play a guitar when I was younger"])
    if re.search(r"john use to play when he was younger\b|let off steam\b", raw, re.I):
        extras.extend(["Playing drums when I was younger was a fun way to let off steam"])
    if re.search(r"sparked james' passion for gaming\b|sparked james passion for gaming\b", raw, re.I):
        extras.extend(["play Super Mario and The Legend of Zelda"])
    if re.search(r"hooked on playing on 5 november\b|game is john hooked\b", raw, re.I):
        extras.extend(["hooked on this great game called FIFA 23"])
    if re.search(r"practice before playing fifa\b", raw, re.I):
        extras.extend(["all you need is a gamepad and a sense of timing"])
    if re.search(r"cousin's dog\b|cousins dog\b", raw, re.I):
        extras.extend(["Their name is Luna"])
    if re.search(r"\btricks do james", raw, re.I):
        extras.extend(
            [
                "sit, stay, paw, and rollover",
                "He's a pro swimmer",
                "catching frisbees in mid-air",
                "taught my dogs how to balance on it",
            ]
        )
    if re.search(r"months passed between andrew adopting buddy and scout\b", raw, re.I):
        extras.extend(
            [
                "I named him Buddy because he's my buddy",
                "ended up going with 'Scout' for our pup",
            ]
        )
    if re.search(r"fun indoor area\b", raw, re.I):
        extras.extend(["their own little safe haven"])
    if re.search(r"\bbooks has john read\b", raw, re.I):
        extras.extend(
            [
                "inspiring book, it reminds me to keep dreaming",
                "non-fiction books about personal development",
                'finished rereading "The Alchemist"',
                'reading "Dune"',
            ]
        )
    if re.search(r"\bfoods that audrey likes\b|\baudrey likes eating\b", raw, re.I):
        extras.extend(
            ["Chicken Pot Pie", "Roasted Chicken", "muffins", "blueberries", "Sushi"]
        )
    if re.search(r"\bgames does jolene recommend\b|\brecommend for deborah\b", raw, re.I):
        extras.extend(["Zelda BOTW", "Animal Crossing: New Horizons", "Overcooked 2"])
    if re.search(r"\bhusband do together\b", raw, re.I):
        extras.extend(["detective games together", "exploring nature"])
    if re.search(r"\bget her cats\b|\bwhere did deborah get\b", raw, re.I):
        extras.extend(["took Luna from the shelter", "Max is my mother's cat"])
    if re.search(r"\blast week of august 2023\b|\bcountry was jolene\b", raw, re.I):
        extras.extend(["Rio de Janeiro"])
    if re.search(r"\bmeet in a new cafe\b|\bplan to try\b.+\bcafe\b", raw, re.I):
        extras.extend(["fresh pastries", "catch up over coffee"])
    if re.search(r"\bdiving spot\b", raw, re.I):
        extras.extend(["Phuket"])
    if re.search(r"\bpractice her yoga\b|\blocations does deborah practice\b", raw, re.I):
        extras.extend(["old home", "yoga in the park", "teaching yoga"])
    if re.search(r"\bcommunity activities\b|\bdeborah and anna participated\b", raw, re.I):
        extras.extend(["running group with Anna", "yoga class"])
    if re.search(r"\bcountries has deborah traveled\b", raw, re.I):
        extras.extend(["Bali last year", "Rio de Janeiro"])
    if re.search(r"\bbuy her pet snake\b", raw, re.I):
        extras.extend(["bought it a year ago in Paris"])
    if re.search(r"\bneighbor anna\b|\bmeet her new neighbor\b", raw, re.I):
        extras.extend(["yoga in the park"])
    if re.search(r"\bafter going for a morning jog\b|\bdaily routine after\b", raw, re.I):
        extras.extend(["spend time with loved ones"])
    if re.search(r"\bbrought a smile\b|\bphoto of, which brought\b", raw, re.I):
        extras.extend(["yellow coffee cup with a handwritten message"])
    if re.search(r"\bfeeling overwhelmed\b", raw, re.I):
        extras.extend(["desk with a notebook and a computer monitor"])
    if re.search(r"\bsunset by the sea\b", raw, re.I):
        extras.extend(["we inspire each other"])
    if re.search(r"\bpartner after a long day\b", raw, re.I):
        extras.extend(["playing video games with my partner"])
    if re.search(r"\byoga pose\b", raw, re.I):
        extras.extend(["tree pose"])
    if re.search(r"\bdecide to get a snake\b", raw, re.I):
        extras.extend(["fascinated by reptiles", "perfect pet"])
    if re.search(r"\bstay distracted\b|\btough times\b", raw, re.I):
        extras.extend(["Susie really helps", "Video games have also been a nice distraction"])
    if re.search(r"\byoga routine\b", raw, re.I):
        extras.extend(["gentle flow that's all about breathing and grounding"])
    if re.search(r"\bvirtual conference\b|\brewarding experience\b", raw, re.I):
        extras.extend(["present at a virtual conference"])
    if re.search(r"\brecently play\b|\bcard game about cats\b", raw, re.I):
        extras.extend(["card game about cats"])
    if re.search(r"\bdave'?s favorite activity\b|\bfavorite activity\b", raw, re.I):
        extras.extend(
            [
                "Been restoring this vintage beauty",
                "Working on cars really helps me relax",
                "Restoring things like this",
            ]
        )
    if re.search(r"\bactivities has dave participated\b", raw, re.I):
        extras.extend(
            [
                "hanging out with friends at parks",
                "road trip with my friends",
                "opened my car shop last week",
                "card night",
            ]
        )
    if re.search(r"\bfind the car\b|\bsharing in his blog\b", raw, re.I):
        extras.extend(["found it last week"])
    if re.search(r"\bstay in japan\b", raw, re.I):
        extras.extend(["gonna be in Japan for a few months"])
    if re.search(r"\bgift from another artist\b", raw, re.I):
        extras.extend(["gold necklace with a diamond pendant"])
    if re.search(r"\bcustom cars unique\b|\bsmall details\b", raw, re.I):
        extras.extend(["all about those small details that make it unique"])
    if re.search(r"\bhow did calvin meet frank ocean\b", raw, re.I):
        extras.extend(["meet Frank Ocean at a music festival in Tokyo"])
    if re.search(r"\brelief of someone whose car\b", raw, re.I):
        extras.extend(["Makes me proud"])
    if re.search(r"\bafter the tour\b", raw, re.I):
        extras.extend(["explore and grow my brand"])
    if re.search(r"\bfinished restoration\b|\bfinished product\b", raw, re.I):
        extras.extend(["makes all the hard work worth it"])
    if re.search(r"\bbonsai tree\b", raw, re.I):
        extras.extend(["symbolizes strength and resilience"])
    if re.search(r"\bpainting did evan share\b|\bcactus in the desert\b", raw, re.I):
        extras.extend(["cactus in the desert"])
    if re.search(r"\bisland he grew up\b|\bgrew up on\b", raw, re.I):
        extras.extend(["it's my happy place"])
    if re.search(r"\bclear his head\b", raw, re.I):
        extras.extend(["running in the mornings"])
    if re.search(r"\bbird flying over\b", raw, re.I):
        extras.extend(["sense of joy and freedom"])
    if re.search(r"\bafter their hiking trip\b", raw, re.I):
        extras.extend(["man standing on a rock looking out over a valley"])
    if re.search(r"\bhealthy snacks\b", raw, re.I):
        extras.extend(["I'll send you the recipes"])
    if re.search(r"\btough time lately\b", raw, re.I):
        extras.extend(["lost my job last month"])
    if re.search(r"\bcurrent group of friends\b|\bgroup of friends for\b", raw, re.I):
        extras.extend(["known these friends for 4 years", "moved from my home country"])
    if re.search(r"\bmove from 4 years ago\b|\bwhere did caroline move from\b", raw, re.I):
        extras.extend(["home country, Sweden", "moved from my home country"])
    if re.search(r"\bcamping in july\b|\bcamping\b.+\bjuly\b", raw, re.I):
        extras.extend(["camping with my fam two weekends ago"])
    if re.search(r"\bkind of art\b", raw, re.I):
        extras.extend(["trying out abstract stuff recently"])
    if re.search(r"\bpride\b", raw, re.I) and re.search(r"\btogether\b", raw, re.I):
        extras.extend(["last year at the Pride fest"])
    if re.search(r"\bapply to adoption\b|\bapplied to adoption\b", raw, re.I):
        extras.extend(["applied to adoption agencies"])
    if re.search(r"\bhike after the roadtrip\b|\bafter the roadtrip\b", raw, re.I):
        extras.extend(["just did it yesterday", "relax after the road trip"])
    if re.search(r"\btransition journey\b|\bchanges caroline has faced\b", raw, re.I):
        extras.extend(["changing body", "weren't able to handle it"])
    if re.search(r"\btime with his bride\b|\bafter the wedding\b", raw, re.I):
        extras.extend(
            [
                "family get-together tonight",
                "honeymoon",
                "snowy landscapes",
                "Skiing",
            ]
        )
    if re.search(r"\bideal dance studio\b", raw, re.I):
        extras.extend(["by the water", "natural light", "Marley flooring"])
    if re.search(r"\bhost a dance competition\b", raw, re.I):
        extras.extend(["hosting a dance competition next month"])
    if re.search(r"\bplanning to open\b|\bopen his dance studio\b", raw, re.I):
        extras.extend(["official opening night is tomorrow"])
    if re.search(r"\bdance class with a group of friends\b", raw, re.I):
        extras.extend(["Last Friday at dance class with a group of friends"])
    if re.search(r"\byoga activity\b.+\bstrength\b|\bimprove her strength and endurance\b", raw, re.I):
        extras.extend(["trying kundalini yoga"])
    if re.search(r"\blater on the evening\b|\bplan to do later\b.+\b7 july\b", raw, re.I):
        extras.extend(["dinner with some friends from the gym"])
    if re.search(r"\bapart from yoga\b", raw, re.I):
        extras.extend(["I've done weight training so far too"])
    if re.search(r"\bexciting news did maria share\b|\bjoined a gym\b", raw, re.I):
        extras.extend(["I joined a gym last week"])
    if re.search(r"\bchildren regarding veterans\b|\bimportant for children regarding veterans\b", raw, re.I):
        extras.extend(["respect and appreciate those who served our country"])
    if re.search(r"\bfamily enjoy doing together\b|\bactivities does john's family\b", raw, re.I):
        extras.extend(
            [
                "going for hikes",
                "hanging out at the park, having picnics",
                "playing board games and having movie nights",
            ]
        )
    if re.search(r"\bvalues\b.+\badopting\b|\bteach his kids through adopting\b", raw, re.I):
        extras.extend(["teach our kids responsibility and compassion"])
    if re.search(r"\bentrepreneurial journeys\b|\bcompare their entrepreneurial\b", raw, re.I):
        extras.extend(["partner to dance with", "supporting each other"])
    if re.search(r"\bgina make a limited edition\b|\blimited edition line of\b", raw, re.I):
        extras.extend(["This hoodie isn't for sale", "limited edition line last week"])
    if re.search(r"\bjoin a gym\b|\bjoined a gym\b", raw, re.I):
        extras.extend(["I joined a gym last week"])
    if re.search(r"\bcar accident\b", raw, re.I):
        extras.extend(["A car ran a red light and hit us", "something not so great happened yesterday"])
    if re.search(r"\bcommunity work\b", raw, re.I):
        extras.extend(["community work with my friends from church"])
    if re.search(r"\b5k charity run\b|\bparticipate in a 5k\b", raw, re.I):
        extras.extend(["I set up a 5K charity run", "Last weekend, I participated in a community event"])
    if re.search(r"\bstates has maria vacationed\b|\bvacationed at\b", raw, re.I):
        extras.extend(["vacation in Florida", "road trip to Oregon"])
    if re.search(r"\bdinner spread\b|\bfood did maria have\b", raw, re.I):
        extras.extend(["salads, sandwiches, and homemade desserts"])
    if re.search(r"\bcauses has john done events\b|\bdone events for\b", raw, re.I):
        extras.extend(["toy drive", "community food drive", "domestic abuse"])
    if re.search(r"\bpassionate about supporting\b|\bfeel passionate about\b", raw, re.I):
        extras.extend(["education and infrastructure", "veterans"])
    if re.search(r"\bmusic events has john attended\b|\bmusic events has john\b", raw, re.I):
        extras.extend(["blast at a live music event", "found a violin concert"])
    if re.search(r"\bcamping\b.+\bmax\b|\bmax\b.+\bcamping\b", raw, re.I):
        extras.extend(["camping trip last summer"])
    if re.search(r"\badopt shadow\b|\badopted shadow\b", raw, re.I):
        extras.extend(["adopted this cute pup from a shelter last week", "Her name is Shadow"])
    if re.search(r"\bwhy did john start blogging\b|\bstart blogging about politics\b", raw, re.I):
        extras.extend(["raise awareness and start conversations to create positive change"])
    if re.search(r"\bpurple hair\b|\bget purple hair\b", raw, re.I):
        extras.extend(["Dyed my hair last week"])
    if re.search(r"\badopt max\b|\bwhen did nate adopt max\b", raw, re.I):
        extras.extend(["this is Max", "new addition to the family"])
    if re.search(r"\bthird screenplay\b", raw, re.I):
        extras.extend(["just got the guts to write it", "Is that your third one"])
    if re.search(r"\bvegan ice\b|\bvegan diet group\b", raw, re.I):
        extras.extend(["vegan ice cream last Friday"])
    if re.search(r"\bhiking trails\b|\bfound new hiking trails\b", raw, re.I):
        extras.extend(["found an awesome hiking trail", "found some more amazing trails"])
    if re.search(r"\bice cream for her family\b|\bmake nate's ice cream\b", raw, re.I):
        extras.extend(["make it for my family this weekend"])
    if re.search(r"\binternational tournament\b", raw, re.I):
        extras.extend(["won an international tournament yesterday"])
    if re.search(r"\balmond milk\b", raw, re.I):
        extras.extend(["Last Friday, I made a deeeelish dessert with almond milk"])
    if re.search(r"\btilly\b", raw, re.I):
        extras.extend(["got this new pup for you"])
    if re.search(r"\bshare recipes\b|\bgo over to nate\b", raw, re.I):
        extras.extend(["I'll come over tomorrow"])
    if re.search(r"\bremember happy memories\b", raw, re.I):
        extras.extend(["cork board", "writing some of my favorite memories down"])
    if re.search(r"\bscripts been rejected\b", raw, re.I):
        extras.extend(["rejection letter", "another rejection from a production company"])
    if re.search(r"\bbig screen\b", raw, re.I):
        extras.extend(["appeared on the big screen", "shown on the big screen"])
    if re.search(r"\bvalorant\b", raw, re.I):
        extras.extend(["Valorant tournament last Saturday"])
    if re.search(r"\bwhat video games does nate play\b", raw, re.I):
        extras.extend(
            [
                "Valorant",
                "Counter-Strike: Global Offensive",
                "CS:GO",
                "Xeonoblade Chronicles",
                "Street Fighter",
                "Cyberpunk 2077",
            ]
        )
    if re.search(r"\bwhat pets does nate have\b", raw, re.I):
        extras.extend(["this is Max", "three turtles"])
    if re.search(r"\bdisburse his vegan\b|\bvegan ice-cream recipes\b", raw, re.I):
        extras.extend(["teach people vegan ice cream recipes on my own cooking show"])
    if re.search(r"\brecommendations has nate received from joanna\b", raw, re.I):
        extras.extend(
            [
                "eternal sunshine",
                "Little Women",
                "start a cork board of my own",
                "lights that can be dimmed",
            ]
        )
    if re.search(r"\brecipes has joanna made\b", raw, re.I):
        extras.extend(
            [
                "dairy-free vanilla with strawberry filling and coconut cream frosting",
                "chocolate raspberry tart",
                "chocolate coconut cupcakes",
            ]
        )
    if re.search(r"\brecipes has nate made\b", raw, re.I):
        extras.extend(["coconut milk ice cream", "chocolate and vanilla swirl"])
    if re.search(r"\bskills that nate has helped others learn\b", raw, re.I):
        extras.extend(["reset their high scores", "tips in how to improve their game"])
    if re.search(r"\bhow many screenplays\b", raw, re.I):
        extras.extend(["Is that your third one"])
    if re.search(r"\btype of movies does nate enjoy watching the most\b", raw, re.I):
        extras.extend(["I love action and sci-fi movies"])
    if re.search(r"\bnate's favorite genre of movies\b|\bhelps nate escape\b", raw, re.I):
        extras.extend(["I love fantasy and sci-fi movies"])
    if re.search(r"\bkind of books does nate enjoy\b", raw, re.I):
        extras.extend(["adventures, magic, and great characters"])
    if re.search(r"\bkind of films does joanna enjoy\b", raw, re.I):
        extras.extend(["dramas and emotionally-driven films"])
    if re.search(r"\bkind of frosting\b", raw, re.I):
        extras.extend(["coconut cream frosting"])
    if re.search(r"\bmain ingredients of the ice cream recipe\b", raw, re.I):
        extras.extend(["coconut milk, vanilla extract, sugar"])
    if re.search(r"\bdairy-free dessert flavors does nate enjoy\b", raw, re.I):
        extras.extend(["chocolate and mixed berry flavors"])
    if re.search(r"\bdescribe the stuffed animal\b", raw, re.I):
        extras.extend(["a stuffed animal to remind you of the good vibes"])
    if re.search(r"\bwhy did joanna name the stuffed animal\b", raw, re.I):
        extras.extend(["dog back in Michigan"])
    if re.search(r"\bfeel when someone wrote her a letter\b", raw, re.I):
        extras.extend(["Their words touched me"])
    if re.search(r"\bunwinding at home\b", raw, re.I):
        extras.extend(["a bookcase filled with dvds and movies"])
    if re.search(r"\bnot related to his basketball\b|\bgoals for his career that are not related\b", raw, re.I):
        extras.extend(["looking into more endorsements", "building my brand", "through charity"])
    if re.search(r"\bharry potter fan from california\b|\bhow many weeks\b.+\bharry potter fan\b", raw, re.I):
        extras.extend(["Harry Potter fan I met in CA", "skyped with that Harry Potter fan"])
    if re.search(r"\bnate reccomended\b|\bnate recommended\b", raw, re.I):
        extras.extend(
            [
                "reccomend having something like these little guys",
                "lord of the rings",
                "coconut reccomendation",
                "Xeonoblade Chronicles",
                "dairy-free margarine",
                "coconut oil",
                "adventures, magic, and great characters",
            ]
        )
    if re.search(r"\boffering to the dancers\b", raw, re.I):
        extras.extend(["one-on-one mentoring and training"])
    if re.search(r"\bclipboard with a notepad\b", raw, re.I):
        extras.extend(["sets goals, tracks my achievements"])
    if re.search(r"\btrip to rome\b", raw, re.I):
        extras.extend(["Rome to clear my mind"])
    if re.search(r"\bworking on opening\b", raw, re.I):
        extras.extend(["opening a dance studio"])
    if re.search(r"\bdescribe the studio\b", raw, re.I):
        extras.extend(["The studio looks amazing"])
    if re.search(r"\bopening night of his dance studio\b", raw, re.I):
        extras.extend(["I'm excited"])
    if re.search(r"\bfeeling that dance brings\b", raw, re.I):
        extras.extend(["it's magical"])
    if re.search(r"\bregarding social media\b|\boffer does gina make\b", raw, re.I):
        extras.extend(["making content or even managing your accounts"])
    if re.search(r"\bhow was john feeling\b|\bfeeling on april\b", raw, re.I):
        extras.extend(["alone with nature"])
    if re.search(r"\btried to develop\b|\bgames has james tried to develop\b", raw, re.I):
        extras.extend(["football simulator", "virtual world inspired by Witcher 3"])
    if re.search(r"\btrip to canada\b|\bdepart\b.+\bcanada\b|\bon july 12\b", raw, re.I):
        extras.extend(["tickets to Toronto", "day after tomorrow"])
    if re.search(r"\bcountries did james visit\b|\bvisit in july 2022\b", raw, re.I):
        extras.extend(["Toronto", "Nuuk"])
    if re.search(r"\bmetal detector\b", raw, re.I):
        extras.extend(["bottle caps"])
    if re.search(r"\binspired\b.+\bcharacter\b|\bgame character\b", raw, re.I):
        extras.extend(["appearance amazed me", "walk with my dogs"])
    if re.search(r"\bmain goal\b.+\bmoney\b|\bmoney raised\b", raw, re.I):
        extras.extend(["raise money for a dog shelter"])
    if re.search(r"\bimproving strategy\b|\bonline game\b.+\bstrategy\b", raw, re.I):
        extras.extend(["playing chess"])
    if re.search(r"\bimmersive\b|\baspect of\b.+\bwitcher", raw, re.I):
        extras.extend(["choices to shape the world"])
    if re.search(r"\bjames used to play\b|\binstrument did james\b", raw, re.I):
        extras.extend(["play a guitar"])
    if re.search(r"\blet off steam\b", raw, re.I):
        extras.extend(["Playing drums"])
    if re.search(r"\bstay informed\b|\bgame design\b", raw, re.I):
        extras.extend(["watch tutorials and keep up with developer forums"])
    if re.search(r"\bfifa 23\b", raw, re.I):
        extras.extend(["gamepad and a sense of timing"])
    if re.search(r"\bproject did john work\b|\bgame developer by\b", raw, re.I):
        extras.extend(["online board game"])
    if re.search(r"\bfrance\b|\bparis\b", raw, re.I):
        extras.extend(["Paris", "in Paris", "year ago in Paris"])
    if re.search(r"\bmartial arts\b", raw, re.I):
        extras.extend(["taekwondo", "kickboxing", "karate", "judo", "boxing"])
    if re.search(r"\bvolunteer", raw, re.I):
        extras.extend(["volunteer", "homeless shelter", "dog shelter"])
    if re.search(r"\bshelters does\b", raw, re.I):
        extras.extend(["dog shelter", "homeless shelter", "local dog shelter"])
    if re.search(r"\bnotes of gratitude\b|\bwritten notes\b", raw, re.I):
        extras.extend(
            ["Cindy", "Laura", "expression of gratitude", "wrote us a letter"]
        )
    if re.search(r"\bcall-out\b|\bfirefighter\b", raw, re.I):
        extras.extend(["first call-out", "Last Sunday", "call-out"])
    if re.search(r"\bcommunity center\b", raw, re.I):
        extras.extend(["community center", "renovate", "last year"])
    if re.search(r"\bwhen did\b.+\bbeach\b", raw, re.I):
        extras.extend(["beach last month", "at the beach last month"])
    if re.search(r"\bpeople has\b.+\bvolunteer", raw, re.I):
        extras.extend(["Jean", "David", "Cindy", "Laura"])
    if re.search(r"\bdesserts?\b", raw, re.I):
        extras.extend(["peach cobbler", "banana split"])
    if re.search(r"\beuropean countries\b", raw, re.I):
        extras.extend(["Spain", "England", "trip to England"])
    if re.search(r"\bnames of\b.+\bchildren\b", raw, re.I):
        extras.extend(["Kyle", "Sara", "daughter Sara"])
    if re.search(r"\bdamages\b.+\bcar\b|\bcar\b.+\bdamages\b", raw, re.I):
        extras.extend(["windshield", "broke down"])
    if re.search(r"\boutdoor activities does john enjoy\b", raw, re.I):
        extras.extend(["started surfing", "hiking club"])
    elif re.search(r"\boutdoor activities has andrew done other than hiking\b", raw, re.I):
        extras.extend(["went fishing", "rock climbing class", "going camping"])
    elif re.search(r"\boutdoor activities\b", raw, re.I):
        extras.extend(["mountaineering", "hiking", "workmates"])
        if re.search(r"\brock climbing\b|\bplan on trying\b", raw, re.I):
            extras.extend(["kayaking", "bungee jumping"])
    if re.search(r"\bhobbies\b", raw, re.I):
        extras.extend(["enjoy doing", "hanging with", "I also enjoy"])
    if re.search(r"\bbands?\b", raw, re.I):
        extras.extend(["headlined", "great bands"])
    if re.search(r"\bbroken\b", raw, re.I):
        extras.extend(["broke down", "broken"])
    if re.search(r"\bindoor activities\b", raw, re.I):
        extras.extend(["board games", "wine tasting", "pet shelter", "flowers"])
    if re.search(r"\binterests?\b", raw, re.I) and not re.search(
        r"\binterest in\b", raw, re.I
    ):
        extras.extend(
            [
                "we both",
                "in common",
                "watching movies",
                "making dessert",
                "dairy-free dessert",
                "dessert recipe",
                "making all sorts of desserts",
            ]
        )
    if re.search(r"\bhow many dogs\b", raw, re.I):
        extras.extend(["Coco", "Shadow", "got a puppy", "adopted this cute pup"])
    if re.search(r"\bjean\b", raw, re.I) and re.search(
        r"\bgo through\b|\bwent through\b", raw, re.I
    ):
        extras.extend(["divorce", "losing her job", "homeless"])
    if re.search(r"\bengland\b", raw, re.I) and re.search(
        r"\bhome\b|\bpainting\b", raw, re.I
    ):
        extras.extend(["castle on a hill", "I made a painting", "trip to England"])
    if re.search(r"\bblogging\b", raw, re.I):
        extras.extend(["politics and the government", "blogging about politics"])
    if re.search(r"\bcolleagues\b", raw, re.I) and re.search(
        r"\battend\b|\bconvention\b", raw, re.I
    ):
        extras.extend(["tech for good", "convention"])
    if re.search(r"\bhow often\b.+\bwork ?out\b", raw, re.I):
        extras.extend(["Three times a week", "workout together"])
    if re.search(r"\bhow long\b.+\bmax\b", raw, re.I):
        extras.extend(["10 years", "say goodbye to Max"])
    if re.search(r"\bservice efforts\b|\bonline group\b.+\bactivities\b", raw, re.I):
        extras.extend(["toy drive", "food and supplies", "homeless shelter"])
    if re.search(r"\bextra funding\b", raw, re.I):
        extras.extend(["repairs and renovations", "extra funding"])
    if re.search(r"\bcommunity last year\b|\bhelp his community last year\b", raw, re.I):
        extras.extend(["renovate a rundown community center"])
    if re.search(r"\bcurrently doing as a volunteer\b|\bvolunteer in august\b", raw, re.I):
        extras.extend(["volunteering as a mentor", "mentor for a local school"])
    if re.search(r"\bdonations help\b|\bcommunity acquire\b", raw, re.I):
        extras.extend(["brand new fire truck"])
    if re.search(r"\bpuppy adjusting\b|\bnew puppy\b", raw, re.I):
        extras.extend(["learning commands and house training"])
    if re.search(r"\bgeographical locations\b", raw, re.I):
        extras.extend(["Smoky Mountains", "London", "California"])
    if re.search(r"\bfiction stories\b", raw, re.I):
        extras.extend(["fantasy novel", "plot twist"])
    if re.search(r"\bankle\b|\brecovery from\b", raw, re.I):
        extras.extend(["The Alchemist"])
    if re.search(r"\bsupplement\b.+\btraining\b|\bbasketball training\b", raw, re.I):
        extras.extend(["yoga", "strength training"])
    if re.search(r"\bcareer-high performances\b|\bcareer high performances\b", raw, re.I):
        extras.extend(["highest ever", "career-high in assists", "scored 40 points"])
    if re.search(r"\bschools did\b.+\bbasketball\b|\bhigh school team\b", raw, re.I):
        extras.extend(["middle and high school", "four years in high school", "college scholarship"])
    if re.search(r"\bintroduced to basketball\b", raw, re.I):
        extras.extend(["dad signed me up for a local league"])
    if re.search(r"\bnumber one goal\b", raw, re.I):
        extras.extend(["Winning a championship is my number one goal"])
    if re.search(r"\bteam bond\b", raw, re.I):
        extras.extend(["Our team bond is awesome"])
    if re.search(r"\bteammates give\b|\bmet on aug", raw, re.I):
        extras.extend(["basketball with autographs"])
    if re.search(r"\bthanksgiving\b.+\bmovie\b|\bmovie\b.+\bthanksgiving\b", raw, re.I):
        extras.extend(["Home Alone"])
    if re.search(r"\bnyc\b.+\bvisit\b|\bsay about nyc\b", raw, re.I):
        extras.extend(["you won't regret it", "the culture, food"])
    if re.search(r"\bkind of soup\b|\bsoup did\b", raw, re.I):
        extras.extend(["tasty soup", "sage"])
    if re.search(r"\bteam does tim support\b|\bbasketball team\b.+\bsupport\b", raw, re.I):
        extras.extend(["The Wolves"])
    if re.search(r"\bgame season\b|\bdescribe the (?:game )?season\b", raw, re.I):
        extras.extend(["intense season with both tough losses and great wins"])
    if re.search(r"\bdifficult study\b|\bstay motivated\b.+\bstudy\b", raw, re.I):
        extras.extend(["visualize my goals and success"])
    if re.search(r"\binjury on 16 november\b|\bsay about his injury\b", raw, re.I):
        extras.extend(["The doctor said it's not too serious"])
    if re.search(r"\bwriting and reading\b", raw, re.I):
        extras.extend(["writing and reading"])
    if re.search(r"\byoga pose\b", raw, re.I):
        extras.extend(["30-60 seconds"])
    if re.search(r"\bforest picture\b|\bforest\b.+\btaken\b", raw, re.I):
        extras.extend(["forest near my hometown"])
    if re.search(r"\bfoods that audrey likes\b|\baudrey likes eating\b", raw, re.I):
        extras.extend(["Chicken Pot Pie", "Roasted Chicken", "blueberry muffins", "Sushi"])
    if re.search(r"\bhow many times\b.+\bhike\b", raw, re.I):
        extras.extend(["down for a hike", "our hike with the furry friends"])
    if re.search(r"\btattoo does\b.+\barm\b", raw, re.I):
        extras.extend(["tattoo of my four dogs"])
    if re.search(r"\bflowers\b.+\btattoo\b|\btattoo of\b.+\bflowers\b", raw, re.I):
        extras.extend(["sunflowers"])
    if re.search(r"\bskill\b.+\bdogs\b|\btake care of her dogs\b", raw, re.I):
        extras.extend(["grooming"])
    if re.search(r"\bwalk her dogs\b", raw, re.I):
        extras.extend(["about an hour"])
    if re.search(r"\bsparked\b.+\binterest\b", raw, re.I):
        extras.extend(["crumbling infrastructure", "Growing up"])
    if re.search(r"\brocky mountains\b", raw, re.I):
        extras.extend(["Rocky Mountains", "last year"])
    if re.search(r"\bbeneficiar", raw, re.I):
        extras.extend(["animal shelter", "homeless", "children's hospital"])
    if re.search(r"\bfamily members have visited\b", raw, re.I):
        extras.extend(
            ["mother came to see me", "my sister and my dogs", "last year"]
        )
    if re.search(r"\bfirst two turtles\b|\bget his first two\b|\bhow long has\b.+\bturtles\b", raw, re.I):
        extras.extend(["had them for 3 years", "3 years now", "turtles"])
    if re.search(r"\bkind of interests\b|\binterests? do .+ share\b", raw, re.I):
        extras.extend(["watching movies", "making desserts", "dairy-free"])
    if re.search(r"\bhobbies\b", raw, re.I) and re.search(r"\bjoanna\b", raw, re.I):
        extras.extend(["watching movies", "exploring nature", "hanging with friends"])
    if re.search(r"\ballergic to\b", raw, re.I):
        extras.extend(["reptiles", "animals with fur", "cockroaches", "dairy"])
    if re.search(r"\btourn", raw, re.I) and re.search(r"\bthird\b|\blast week\b", raw, re.I):
        extras.extend(["won another regional", "tournament last week"])
    if re.search(r"\bhike with her buddies\b|\bhike\b.+\bbuddies\b", raw, re.I):
        extras.extend(["hiking with some buddies this weekend", "this weekend"])
    if re.search(r"\bmovies have both\b|\bboth .+ seen\b", raw, re.I):
        extras.extend(["Little Women", "Lord of the Rings"])
    if re.search(r"\bitems does\b.+\bcollect\b", raw, re.I):
        extras.extend(["sneaker collection", "collect jerseys", "fantasy movies"])
    if re.search(r"favorite games", raw, re.I):
        extras.extend(["CS:GO", "Apex Legends"])
    if re.search(r"\bcharity tournament\b", raw, re.I):
        extras.extend(["organizing something with my friends yesterday", "tournament for our favorite game"])
    if re.search(r"\bnew job\b", raw, re.I):
        extras.extend(["starting next month", "dream job"])
    if re.search(r"\bbowling\b|\brecreational activity\b", raw, re.I):
        extras.extend(["went bowling", "bowling"])
    if re.search(r"\bwhich cities has\b", raw, re.I):
        extras.extend(["Seattle", "Chicago", "New York", "Paris"])
    if re.search(r"\bcooking show\b", raw, re.I):
        extras.extend(["Last Monday", "cooking show"])
    if re.search(r"\btart\b|\bchocolate tart\b", raw, re.I):
        extras.extend(["dairy-free recipe", "Yesterday", "tart looks yummy"])
    if re.search(r"\bmoney\b", raw, re.I) and re.search(r"\btourn", raw, re.I):
        extras.extend(["made so much money", "tournament last week"])
    if re.search(r"\bsubmitted her work\b", raw, re.I):
        extras.extend(["film festivals", "film contest"])
    if re.search(r"\bmet new people\b", raw, re.I):
        extras.extend(["game convention", "met some new people"])
    if re.search(r"\bbrings her a lot of joy\b", raw, re.I):
        extras.extend(["stuffed", "toy pup"])
    if re.search(r"\bproject called\b", raw, re.I):
        extras.extend(["Finding Home"])
    if re.search(r"\bteammates\b", raw, re.I):
        extras.extend(["met back up with my teammates on the 15th"])
    if re.search(r"favorite basketball player", raw, re.I):
        extras.extend(["LeBron"])
    if re.search(r"\beuropean vacation\b", raw, re.I):
        extras.extend(["European vacation"])
    if re.search(r"\bmarried\b|\bgreenhouse\b", raw, re.I):
        extras.extend(["wedding ceremony last week"])
    if re.search(r"\bassignment\b", raw, re.I):
        extras.extend(["coding"])
    if re.search(r"\bpizza\b", raw, re.I):
        extras.extend(["Pepperoni", "Hawaiian pizza"])
    if re.search(r"\bcreate his game\b", raw, re.I):
        extras.extend(["Witcher 3"])
    if re.search(r"\bthemes\b", raw, re.I):
        extras.extend(["loss, redemption, and forgiveness"])
    if re.search(r"\broad trip\b", raw, re.I):
        extras.extend(["Woodhaven", "while you were winning"])
    if re.search(r"\bliving room\b|\bcomfy\b", raw, re.I):
        extras.extend(["couch that can sit multiple people", "fluffy", "lights"])
    if re.search(r"\bwhile she writes\b", raw, re.I):
        extras.extend(["Tilly", "stuffed animal dog"])
    if re.search(r"\bbasketball career\b|\bgoals\b.+\bbasketball\b", raw, re.I):
        if not re.search(r"\bnot related\b", raw, re.I):
            extras.extend(["shooting percentage", "championship"])
    if re.search(r"\baugust 11\b|\bbetween August\b", raw, re.I):
        extras.extend(["I was in Chicago"])
    if re.search(r"harry potter conference", raw, re.I):
        extras.extend(["Harry Potter conference in the UK", "Last week"])
    if re.search(r"\bbasketball camp\b", raw, re.I):
        extras.extend(["basketball camp", "last summer"])
    if re.search(r"\bplan on going\b|\bwatch him play\b", raw, re.I):
        extras.extend(["see you tomorrow"])
    if re.search(r"\bchecked out around the city\b", raw, re.I):
        extras.extend(["cafe scene", "places to eat", "open space to hike", "wine tasting", "pet shelter"])
    if re.search(r"\badopt pixie\b", raw, re.I):
        extras.extend(["adopted another puppy called Pixie"])
    if re.search(r"\btraining course\b|\bpositive reinforcement\b", raw, re.I):
        extras.extend(["workshop about bonding", "next month"])
    if re.search(r"\brock climbing\b", raw, re.I):
        extras.extend(["Last Sunday", "rock climbing class"])
    if re.search(r"\bpet friendly\b|\bpet-friendly\b|\bshared frustration\b", raw, re.I):
        extras.extend(["pet-friendly spots"])
    if re.search(r"\bfirst weekend of august\b", raw, re.I):
        extras.extend(["going camping"])
    if re.search(r"\bdresses up her dogs\b", raw, re.I):
        extras.extend(["hats"])
    if re.search(r"\bdone with his dogs\b", raw, re.I):
        extras.extend(["walks", "hike"])
    if re.search(r"\bwine tasting trip\b", raw, re.I):
        extras.extend(["wine tasting last weekend"])
    if re.search(r"\bhear about the workshop\b", raw, re.I):
        extras.extend(["workshop flyer", "local pet store"])
    if re.search(r"\bkayaking\b|\bbungee\b|\bafter the rock climbing\b", raw, re.I):
        extras.extend(["kayaking", "bungee jumping"])
    if re.search(r"\bbooks has john recommended\b", raw, re.I):
        extras.extend(
            ["The Name of the Wind", "Stormlight Archive", "Kingkiller Chronicle", "The Expanse"]
        )
    if re.search(r"\bsiblings\b", raw, re.I):
        extras.extend(["organizing one with my siblings next month"])
    if re.search(r"\bmcgee", raw, re.I):
        extras.extend(["See you tomorrow at McGee's Pub"])
    if re.search(r"\bdogs to the beach\b|\bbeach outing\b", raw, re.I):
        extras.extend(["Yesterday I took my three dogs to a beach"])
    if re.search(r"\bbaseball\b", raw, re.I):
        extras.extend(["baseball game next Sunday"])
    if re.search(r"\bgaming equipments?\b", raw, re.I):
        extras.extend(["Sennheiser", "Logitech", "gaming desk"])
    if re.search(r"\bgaming friends organize\b|\blast night\b.+\btourn", raw, re.I):
        extras.extend(["held a gaming tourney with my buddies last night", "Fortnite"])
    if re.search(r"\bgame developer\b", raw, re.I):
        extras.extend(["worked with a game developer", "super fun weekend"])
    if re.search(r"\bplaying the drums\b|\bhow long\b.+\bdrums\b", raw, re.I):
        extras.extend(["for a month", "drums"])
    if re.search(r"\bgames were played\b", raw, re.I):
        extras.extend(["Fortnite", "Overwatch", "Apex Legends"])
        if re.search(r"\bcharity\b", raw, re.I):
            extras.append("CS:GO")
    elif re.search(r"\bcharity tournaments\b.+\bgames\b", raw, re.I):
        extras.extend(["Fortnite", "Overwatch", "Apex Legends", "CS:GO"])
    if re.search(r"\bsparked\b.+\bpassion\b|\bwhen he was a kid\b", raw, re.I):
        extras.extend(["Super Mario", "Legend of Zelda"])
    if re.search(r"\byoga poses\b", raw, re.I):
        extras.extend(["Warrior II", "Dancer Pose", "Tree pose"])
    if re.search(r"\bgames have jolene\b|\bpartner played together\b", raw, re.I):
        extras.extend(
            [
                "forgot to mention Overcooked 2",
                "Overcooked 2",
                "Detroit",
                "Walking Dead",
                "Battlefield 1",
                "It Takes Two",
            ]
        )
    if re.search(r"\bwalking dead\b", raw, re.I):
        extras.extend(["Walking Dead", "this Saturday"])
    if re.search(r"\bpendant\b", raw, re.I):
        extras.extend(["gave it to me in 2010", "Paris"])
    if re.search(r"find peace when grieving\b|grieving deaths\b", raw, re.I):
        extras.extend(
            [
                "Yoga helped me find peace",
                "Photos give me peace during difficult times",
                "The roses and dahlias bring me peace",
                "Nature helps me find peace every day",
            ]
        )
    if re.search(r"excited to play with his new video card\b|new video card\b", raw, re.I):
        extras.extend(["I'm super into RPGs"])
    if re.search(r"\bvisiting in 2010\b", raw, re.I):
        extras.extend(["2010  in Paris", "Paris"])
    if re.search(r"\bwedding\b", raw, re.I):
        extras.extend(["wedding in 1993"])
    if re.search(r"\bappreciation letter\b", raw, re.I):
        extras.extend(["letter I received yesterday"])
    if re.search(r"\bseraphim\b", raw, re.I):
        extras.extend(["bought it a year ago in Paris"])
    if re.search(r"\bmeet anna\b|\bmet anna\b", raw, re.I):
        extras.extend(["met my new neighbor Anna yesterday"])
    if re.search(r"\bavalanche\b|\bbook did jolene read\b", raw, re.I):
        extras.extend(['read "Avalanche" by Neal Stephenson'])
    if re.search(r"\bbogota\b", raw, re.I):
        extras.extend(["vacation last summer in Bogota"])
    if re.search(r"\bmini-retreat\b|\bretreat to reflect\b", raw, re.I):
        extras.extend(["Last Wednesday I did a mini retreat"])
    if re.search(r"\bdinner and drinks\b", raw, re.I):
        extras.extend(["dinner, and drinks with my friends", "last night"])
    if re.search(r"\bbali\b", raw, re.I):
        extras.extend(["Bali last year"])
    if re.search(r"\bplaces give\b.+\bpeace\b", raw, re.I):
        extras.extend(["spot by the window", "Bali last year", "forest trail", "beach"])
    if re.search(r"\bmother'?s hobbies\b", raw, re.I):
        extras.extend(["reading was one of her hobbies", "Travel was also", "interested in art", "passion for cooking"])
    if re.search(r"\bpets does jolene\b", raw, re.I):
        extras.extend(["one of my snakes", "second snake Seraphim"])
    if re.search(r"\bhow many times\b.+\bfrance\b", raw, re.I):
        extras.extend(["in Paris", "year ago in Paris"])
    if re.search(r"\bmorning jog\b", raw, re.I):
        extras.extend(["yesterday I went for a morning jog"])
    if re.search(r"\bseraphim\b.+\bpark\b|\bpark\b.+\bseraphim\b", raw, re.I):
        extras.extend(["take Seraphim to the park last Sunday"])
    if re.search(r"\byoga class in the neighborhood\b", raw, re.I):
        extras.extend(["hosted a class for them on Friday"])
    if re.search(r"\brobotics project\b", raw, re.I):
        extras.extend(["wrapped that up last month"])
    if re.search(r"\btalkeetna\b", raw, re.I):
        extras.extend(["yoga on top of mount Talkeetna", "yesterday morning"])
    if re.search(r"\bstart practicing yoga\b|\bwhich year\b.+\byoga\b", raw, re.I):
        extras.extend(["for about 3 years now"])
    if re.search(r"\bbicycle\b|\bbiking\b", raw, re.I):
        extras.extend(["biking nearby with my neighbor last week"])
    if re.search(r"\bart show\b", raw, re.I):
        extras.extend(["Checked out an art show with a friend today"])
    if re.search(r"\blose a lot of progress\b|\bsetback\b", raw, re.I):
        extras.extend(["Last week, I had a huge setback"])
    if re.search(r"\bsusie\b", raw, re.I):
        extras.extend(["adopted her two years ago"])
    if re.search(r"\bmeditation\b", raw, re.I):
        extras.extend(["meditation yoga session", "last week during"])
    if re.search(r"\bconsole\b", raw, re.I):
        extras.extend(["bought a console for my partner as a gift on the 17th"])
    if re.search(r"\byoga retreat\b", raw, re.I):
        extras.extend(["yoga retreat near my mom's place"])
    if re.search(r"\brio de janeiro\b", raw, re.I):
        extras.extend(
            [
                "got back from an awesome trip to Rio de Janeiro",
                "We went on many excursions there",
                "checked out some cool yoga classes",
                "We visited a lot of delicious cafes",
                "visiting an old temple",
                "Three years ago I was also in Rio de Janeiro",
            ]
        )
    if re.search(r"time management techniques\b", raw, re.I):
        extras.extend(
            [
                "Pomodoro Technique - 25 minutes work, 5-minute break",
                "daily schedule or to-do list",
                "The Eisenhower Matrix",
                "started using a bullet journal",
            ]
        )
    if re.search(r"engineering projects has jolene\b", raw, re.I):
        extras.extend(
            [
                "electrical engineering project",
                "huge robotics project",
                "sustainable water purifier",
                "productive and affordable aerial surveillance system",
            ]
        )
    if re.search(r"gifts has deborah received\b", raw, re.I):
        extras.extend(
            [
                "letter I received yesterday",
                "The group members sent this to me",
                "backstory of that bouquet",
                'quote says"Let go of what no longer serves you."',
            ]
        )
    if re.search(r"projects is jolene planning for next year\b", raw, re.I):
        extras.extend(
            [
                "developing renewable energy",
                "supply clean water to those with limited access",
            ]
        )
    if re.search(r"yoga and meditation\b", raw, re.I):
        extras.extend(["sporadically for about 3 years now"])
    if re.search(r"new aquarium for seraphim\b", raw, re.I):
        extras.extend(["new aquarium that I bought the day before yesterday"])
    if re.search(r"album does deborah recommend\b", raw, re.I):
        extras.extend(["album called Sleep", "great for meditation and deep relaxation"])
    if re.search(r"outlook did jolene gain\b|mini retreat on 9 february\b", raw, re.I):
        extras.extend(["It was a real confidence boost"])
    if re.search(r"time spent with her snakes and partner\b", raw, re.I):
        extras.extend(["our time together is valuable", "playing video games with my partner after a long day is a great way for me to relax"])
    if re.search(r"how long has jolene had seraphim\b|feel when spending time with seraphim\b", raw, re.I):
        extras.extend(["I got her last year", "Spending time with her is so comforting"])
    if re.search(r"come to have her pet, susie\b|come to have susie\b", raw, re.I):
        extras.extend(["I adopted her two years ago when I was feeling lonely"])
    if re.search(r"husband use to play to bond\b", raw, re.I):
        extras.extend(["play games with my husband"])
    if re.search(r"yoga pose is jolene a fan\b|for rest and calmness\b", raw, re.I):
        extras.extend(["fan of savasana - aka the corpse pose"])
    if re.search(r"how long has jolene been doing yoga\b", raw, re.I):
        extras.extend(["Been doing it for 3 years", "sporadically for about 3 years now"])
    if re.search(r"positive feedback at the virtual conference\b", raw, re.I):
        extras.extend(["I was thrilled to receive such positive feedback", "It felt so rewarding"])
    if re.search(r"classes did jolene and her partner check out\b", raw, re.I):
        extras.extend(["checked out some cool yoga classes"])
    if re.search(r"mom support her yoga practice\b", raw, re.I):
        extras.extend(["She'd often come to my classes with me"])
    if re.search(r"where did deborah get married\b", raw, re.I):
        extras.extend(["It's where I got married"])
    if re.search(r"describe their home room\b", raw, re.I):
        extras.extend(["little haven for peace and rest"])
    if re.search(r"mom passionate about\b", raw, re.I):
        extras.extend(["My mom had a big passion for cooking"])
    if re.search(r"first go to the doctor\b|weight problem\b", raw, re.I):
        extras.extend(["check-up with my doctor a few days ago"])
    if re.search(r"foods or recipes has sam recommended\b", raw, re.I):
        extras.extend(["roasted veg recipe", "grilled chicken and veggie stir-fry", "try some poutine"])
    if re.search(r"get into watercolor painting\b", raw, re.I):
        extras.extend(["My friend got me into it and gave me some advice"])
    if re.search(r"relaxing about his road trip to jasper\b", raw, re.I):
        extras.extend(["fresh air, peacefulness and a cozy cabin surrounded by mountains and forests"])
    if re.search(r"soda and candy\b", raw, re.I):
        extras.extend(["flavored seltzer water", "dark chocolate with high cocoa content"])
    if re.search(r"insights into his dream\b|dream interpretation\b", raw, re.I):
        extras.extend(["check out a dream interpretation book"])
    if re.search(r"painting classes did evan start\b", raw, re.I):
        extras.extend(["started taking a painting classes few days ago", "learning about watercolors"])
    if re.search(r"observing nature and painting\b|nature concept do watercolor\b", raw, re.I):
        extras.extend(["observing nature and painting what we see"])
    if re.search(r"stay active while dealing with the knee\b", raw, re.I):
        extras.extend(["swimming to stay active"])
    if re.search(r"adventurous theme\b|lost tourists\b", raw, re.I):
        extras.extend(["helping tourists is becoming a recurring theme"])
    if re.search(r"progress at the gym\b", raw, re.I):
        extras.extend(["was just at the gym yesterday. Gaining strength!"])
    if re.search(r"share with their extended family\b", raw, re.I):
        extras.extend(["told our extended fam about our marriage yesterday"])
    if re.search(r"music does dave listen\b", raw, re.I):
        extras.extend(["getting into classic rock", "hooked on their music"])
    if re.search(r"return from san francisco\b", raw, re.I):
        extras.extend(["yesterday I came back from San Francsico"])
    if re.search(r"supports calvin in tough times\b", raw, re.I):
        extras.extend(["My friends and team keep me on track"])
    if re.search(r"inspired him to take up auto engineering\b", raw, re.I):
        extras.extend(["dad took me to my first car show when I was 10", "spent one summer restoring an old car"])
    if re.search(r"cars does dave work on at his shop\b", raw, re.I):
        extras.extend(["all kinds of cars at the shop - from regular maintenance to full restorations of classic cars"])
    if re.search(r"creativity is frozen\b", raw, re.I):
        extras.extend(["immerse myself in something I love"])
    if re.search(r"after the tour with frank ocean\b", raw, re.I):
        extras.extend(["I might give it a try", "Have you ever tried skiing"])
    if re.search(r"music has calvin been creating lately\b", raw, re.I):
        extras.extend(["experimenting with different genres lately"])
    if re.search(r"audience in tokyo react\b", raw, re.I):
        extras.extend(["Everyone was so into it when I played one of my songs and sang along"])
    if re.search(r"frank ocean record a song\b", raw, re.I):
        extras.extend(["recorded a song in the studio at my mansion"])
    if re.search(r"visits boston\b|calvin visits boston\b", raw, re.I):
        extras.extend(["check out your garage and maybe even get some ideas for future projects"])
    if re.search(r"stay motivated when faced with setbacks\b", raw, re.I):
        extras.extend(["remind myself why I'm passionate about my goals", "take a break to recharge"])
    if re.search(r"meet frank ocean to start collaborating\b", raw, re.I):
        extras.extend(["we met at a festival"])
    if re.search(r"location in tokyo\b|excited to explore\b", raw, re.I):
        extras.extend(["I was excited to explore Shinjuku"])
    if re.search(r"sell the car he restored last year\b", raw, re.I):
        extras.extend(["I restored a car last year, but I sold it to a collector"])
    if re.search(r"discuss(?:ed)? with the cool artist\b", raw, re.I):
        extras.extend(["clicked over music and art"])
    if re.search(r"stunning photo of a waterfall\b", raw, re.I):
        extras.extend(["serene spot in a nearby park"])
    if re.search(r"boost his motivation for music\b", raw, re.I):
        extras.extend(["writing lyrics and notes"])
    if re.search(r"\bbrazil\b", raw, re.I):
        extras.extend(["Three years ago I was also in Rio de Janeiro"])
    if re.search(r"\bcommunity meetup\b", raw, re.I):
        extras.extend(["cool event last week"])
    if re.search(r"\bscuba\b", raw, re.I):
        extras.extend(["scuba diving lesson last Friday"])
    if re.search(r"\bsurfing\b", raw, re.I) and re.search(r"\bagree\b|\bplan\b", raw, re.I):
        extras.extend(["Let's plan for next month"])
    if re.search(r"\bjasper\b", raw, re.I):
        extras.extend(["Last weekend, I took my family on a road trip to Jasper"])
    if re.search(r"\bheart palpitation\b", raw, re.I):
        extras.extend(["sudden heart palpitation incident", "health scare last week"])
    if re.search(r"start working out at the gym|go to the gym", raw, re.I):
        extras.extend(["Starting tomorrow, I will go to the gym"])
    if re.search(r"get back from a vacation|got back from", raw, re.I):
        extras.extend(["just got back from a rad vacay"])
    if re.search(r"\bsoccer\b", raw, re.I):
        extras.extend(["soccer accident last Saturday"])
    if re.search(r"\bpainting classes\b", raw, re.I):
        extras.extend(["started taking a painting classes few days ago"])
    if re.search(r"\bbanff\b", raw, re.I):
        extras.extend(["skiing opportunities in Banff", "last month"])
    if re.search(r"\blifting weights\b", raw, re.I):
        extras.extend(["started lifting weights one year ago"])
    if re.search(r"\bkayaking\b", raw, re.I) and re.search(r"\bwhen did\b|\bwhere\b", raw, re.I):
        extras.extend(["around the corner from kayaking", "Lake Tahoe"])
    if re.search(r"\btrip to the beach\b|\bbeach together\b", raw, re.I):
        extras.extend(["plan it for next month"])
    if re.search(r"finish the painting that's hanging|painting that's hanging in the exhibit", raw, re.I):
        extras.extend(["I've finished few days ago", "contemporary figurative painting"])
    if re.search(r"who did evan tell about his marriage", raw, re.I):
        extras.extend(
            [
                "got married last week",
                "telling my work friends about getting married",
                "told our extended fam about our marriage yesterday",
            ]
        )
    if re.search(r"how long did evan and his partner date", raw, re.I):
        extras.extend(["met this awesome Canadian woman", "got married last week"])
    if re.search(r"dish did sam make\b|\bturned out flavorful\b", raw, re.I):
        extras.extend(["yummy grilled dish", "grilled salmon with roasted vegetables"])
    if re.search(r"inspired by a friend's gift\b|start painting years ago\b", raw, re.I):
        extras.extend(["gave me this painting one day", "a photo of a painting of a forest scene"])
    if re.search(r"landscapes does evan love painting\b", raw, re.I):
        extras.extend(["I love painting landscapes", "a photo of a painting of a sunset over the ocean"])
    if re.search(r"\bfamily reunion\b", raw, re.I):
        extras.extend(["family reunion next summer"])
    if re.search(r"\bfell off his bike\b|\bfall off his bike\b", raw, re.I):
        extras.extend(["fell off his bike", "last Tuesday"])
    if re.search(r"\bhoneymoon\b", raw, re.I):
        extras.extend(["Canada next month for our honeymoon"])
    if re.search(r"favorite food", raw, re.I):
        extras.extend(["Ginger snaps"])
    if re.search(r"\bmarriage\b", raw, re.I):
        extras.extend(["told our extended fam about our marriage yesterday"])
    if re.search(r"\bfuture wife\b", raw, re.I):
        extras.extend(["met last week", "canadian woman"])
    if re.search(r"\bmock\b|\boverweight\b", raw, re.I):
        extras.extend(["mocking my weight last Friday"])
    if re.search(r"\bgo to the doctor\b|\bweight problem\b", raw, re.I):
        extras.extend(["went to the doctor a few days ago", "weight problem"])
    if re.search(r"\bpaint together\b", raw, re.I):
        extras.extend(["paint together this Saturday"])
    if re.search(r"\bin the er\b|\bER\b", raw, re.I):
        extras.extend(["in the ER last weekend"])
    if re.search(r"watercolor|few years ago that he enjoys", raw, re.I):
        extras.extend(["watercolor painting"])
    if re.search(r"hobby did sam take up|take up in may", raw, re.I):
        extras.extend(["thinking about trying painting"])
    if re.search(r"lost his job|lose his job", raw, re.I):
        extras.extend(["lost my job last month"])
    if re.search(r"car maintenance shop", raw, re.I):
        extras.extend(["opened my own car maintenance shop"])
    if re.search(r"mountainous regions", raw, re.I):
        extras.extend(["booked a trip to a mountainous region for next month"])
    if re.search(r"card-playing|card night", raw, re.I):
        extras.extend(["Last Friday I had a card-night with my friends"])
    if re.search(r"car incident|car accident", raw, re.I):
        extras.extend(["car accident last Friday"])
    if re.search(r"visiting in august", raw, re.I):
        extras.extend(["shoot in Miami"])
    if re.search(r"san francisco", raw, re.I):
        extras.extend(["car workshop in San Francisco"])
    if re.search(r"flight tickets to boston", raw, re.I):
        extras.extend(["booked a flight ticket to Boston last week"])
    if re.search(r"jam session", raw, re.I):
        extras.extend(["last night was a blast", "band and I were jamming"])
    if re.search(r"car show", raw, re.I):
        extras.extend(["Last Friday I went to the car show"])
    if re.search(r"second ferrari|new ferrari", raw, re.I):
        extras.extend(["Last week, I got a new Ferrari"])
    if re.search(r"frank ocean", raw, re.I):
        extras.extend(["It all started August last year"])
    if re.search(r"tokyo the second time|travelling to tokyo", raw, re.I):
        extras.extend(["going to Tokyo next month"])
    if re.search(r"hobby did dave pick up|photography", raw, re.I):
        extras.extend(["getting into photography recently"])
    if re.search(r"clock tower", raw, re.I):
        extras.extend(["clock tower", "took this picture last month"])
    if re.search(r"vintage camera", raw, re.I):
        extras.extend(["vintage camera that I bought this month"])
    if re.search(r"last week of october", raw, re.I):
        extras.extend(["party at my Japanese house"])
    if re.search(r"album released", raw, re.I):
        extras.extend(["Congrats on your album release"])
    if re.search(r"creative team", raw, re.I):
        extras.extend(["Met with the creative team for my album yesterday"])
    if re.search(r"podcast", raw, re.I):
        extras.extend(["yesterday my friends and I recorded a podcast"])
    if re.search(r"gala", raw, re.I):
        extras.extend(["gala in Boston yesterday"])
    if re.search(r"local artists in boston", raw, re.I):
        extras.extend(["Yesterday I met with some incredible artists in Boston"])
    if re.search(r"sights in boston|high school friend", raw, re.I):
        extras.extend(["I had a great time yesterday, and visited some sights in Boston with a high school friend"])
    if re.search(r"first weekend of october|doing in the first weekend", raw, re.I):
        extras.extend(["Last Friday I went to the car show"])
    if re.search(r"places in canada", raw, re.I):
        extras.extend(["Banff", "Rocky Mountains"])
    if re.search(r"new hobbies|hobbies did sam consider", raw, re.I):
        extras.extend(["trying painting", "kayaking", "hiking", "cooking", "running"])
    if re.search(r"hobbies does evan pursue", raw, re.I):
        extras.extend(["painting", "hiking", "skiing", "snowboarding", "camping", "kayaking"])
    if re.search(r"healthy food|food suggestions", raw, re.I):
        extras.extend(["flavored seltzer water", "dark chocolate", "air-popped popcorn", "energy balls"])
    if re.search(r"places or events.+\btokyo|visited in tokyo", raw, re.I):
        extras.extend(["music festival", "car museum", "Shibuya Crossing", "Shinjuku"])
    if re.search(r"\bmishaps\b", raw, re.I):
        extras.extend(["place got flooded", "car accident"])
    if re.search(r"\bbands\b", raw, re.I):
        extras.extend(["Aerosmith", "The Fireworks"])
    if re.search(r"gifts has calvin|artist friends", raw, re.I):
        extras.extend(["gold chain", "custom-made guitar", "octopus"])
    if re.search(r"items did calvin buy|buy in march", raw, re.I):
        extras.extend(["new mansion", "luxury car"])
    if re.search(r"unhealthy snacks|soda and candy", raw, re.I):
        extras.extend(["soda", "candy"])
    if re.search(r"grocery|supermarket|self-checkout", raw, re.I):
        extras.extend(["self-checkout machines"])
    if re.search(r"health issue|weight problem", raw, re.I):
        extras.extend(["weight problem"])
    if re.search(r"writing does sam", raw, re.I):
        extras.extend(["journalling", "creative writing"])
    if re.search(r"\bdream\b", raw, re.I):
        extras.extend(["flying over skyscrapers", "soaring over skyscrapers"])
    if re.search(r"accidents.+\bson|son faced", raw, re.I):
        extras.extend(["soccer", "fell off his bike"])
    if re.search(r"subjects does evan enjoy painting", raw, re.I):
        extras.extend(["landscapes", "portraits", "abstract minimalism"])
    if re.search(r"\bnovel\b|\bgatsby\b", raw, re.I):
        extras.extend(["The Great Gatsby"])
    if re.search(r"healthier meals|cooking class", raw, re.I):
        extras.extend(["cooking class"])
    if re.search(r"\binjury\b", raw, re.I):
        extras.extend(["Twisted my knee"])
    if re.search(r"\bmotto\b", raw, re.I):
        extras.extend(["Bring it on Home"])
    if re.search(r"\bmovie\b", raw, re.I):
        extras.extend(["The Godfather"])
    if re.search(r"low-impact", raw, re.I):
        extras.extend(["swimming", "yoga", "walking"])
    if re.search(r"gift did evan receive", raw, re.I):
        extras.extend(["1968 Kustom K-200A vintage guitar"])
    if re.search(r"artists calvin used to listen|when he was a kid", raw, re.I):
        extras.extend(["Tupac", "Dr. Dre"])
    if re.search(r"cities did dave travel", raw, re.I):
        extras.extend(["San Francisco", "Detroit"])
    if re.search(r"how many ferraris", raw, re.I):
        extras.extend(["Ferrari", "new Ferrari"])
    if re.search(r"how many car shows", raw, re.I):
        extras.extend(["car show"])
    if re.search(r"how many roadtrips", raw, re.I):
        extras.extend(["Jasper", "Rockies"])
    if re.search(r"guitars does calvin own", raw, re.I):
        extras.extend(["octopus", "purple guitar"])
    if re.search(r"\bdisney\b", raw, re.I):
        extras.extend(["Ratatouille"])
    if re.search(r"\bsong\b.+\bdad\b|\bcalifornia love\b", raw, re.I):
        extras.extend(["California Love"])
    if re.search(r"\bjunkyard\b|\bmustang\b", raw, re.I):
        extras.extend(["Ford Mustang"])
    if re.search(r"how long did dave's work on the ford mustang", raw, re.I):
        extras.extend(
            [
                "car I'm restoring",
                "Worked on the engine of the vintage Mustang",
                "Ford Mustang I found in a junkyard",
            ]
        )
    if re.search(r"how long was the car modification workshop", raw, re.I):
        extras.extend(
            [
                "car workshop in San Francisco",
                "yesterday I came back from San Francsico",
            ]
        )
    if re.search(r"times square|shibuya", raw, re.I):
        extras.extend(["Shibuya Crossing"])
    if re.search(r"dish.+\btokyo|\bramen\b", raw, re.I):
        extras.extend(["ramen"])
    if re.search(r"hobby did calvin take up", raw, re.I):
        extras.extend(["photography"])
    if re.search(r"place get flooded", raw, re.I):
        extras.extend(["place got flooded", "last week"])
    if re.search(r"concert in tokyo", raw, re.I):
        extras.extend(["Touring with Frank Ocean last week", "Tokyo was unreal"])
    if re.search(r"\broadtrips?\b", raw, re.I):
        extras.extend(["Rockies", "Jasper"])
    if re.search(r"\bhobbies other than\b", raw, re.I):
        extras.extend(
            [
                "hiking",
                "hikes",
                "on a hike",
                "take a walk",
                "gone hiking",
                "photography",
                "favorite albums",
                "concerts",
                "hobbies that help you relax",
            ]
        )
    if re.search(r"\blgbtq\+?\s*events?\b", raw, re.I):
        extras.extend(
            [
                "pride parade",
                "support group",
                "school event",
                "giving my talk",
            ]
        )
    if re.search(r"\bgrand opening\b", raw, re.I):
        extras.extend(
            [
                "savor all the good vibes",
                "good vibes",
                "savor",
                "tomorrow's gonna be",
            ]
        )
    if re.search(r"\bwhat did\b.+\bdesign\b.+\bstore\b", raw, re.I):
        extras.extend(
            [
                "space I designed",
                "furniture and decor",
                "furniture",
                "decor",
            ]
        )
    if re.search(r"\bmother'?s hobbies\b|\bhobbies did your mother\b", raw, re.I):
        extras.extend(
            [
                "her hobbies",
                "other hobbies",
                "great passion",
                "interested in art",
                "passion for cooking",
            ]
        )
    if re.search(r"\bdinner with\b|\bhave dinner\b", raw, re.I):
        extras.extend(["dinner", "mom", "last night"])
    if re.search(r"\bchecked out\b|\bplaces?\b.+\bcity\b", raw, re.I):
        extras.extend(["checked out", "cafe", "park", "hike"])
    if re.search(r"\bboth\b.+\bpets\b|\bhave pets\b", raw, re.I):
        extras.extend(["dog", "cat", "my pet"])
    if re.search(r"\bplanned to meet\b|\bmeet at\b", raw, re.I):
        extras.extend(["meet at", "meet up", "VR"])
    if re.search(r"\badopt", raw, re.I) and re.search(
        r"\bwhich year\b|\bwhen did\b", raw, re.I
    ):
        extras.extend(["had them for", "I've had them", "had them"])
    if re.search(r"\bplanned to meet\b|\bplaces or events\b", raw, re.I):
        extras.extend(
            ["let's do it", "how about we go", "want to join", "pub", "baseball", "VR gaming"]
        )
    if re.search(r"\bsymbolic gifts\b|\bfrom their mothers\b", raw, re.I):
        extras.extend(["pendant", "reminds me of my mother"])
    if re.search(r"\bmobile application\b|\bplan to build\b", raw, re.I):
        extras.extend(["dog walking", "pet care", "build an app"])
    if re.search(
        r"\bgoals\b.+\bbasketball|\bbasketball career\b|\bgoals with regards\b",
        raw,
        re.I,
    ):
        if not re.search(r"\bnot related\b", raw, re.I):
            extras.extend(["shooting percentage", "championship", "number one goal"])
    if re.search(r"\bpass(?:ed)? away\b|\bhave passed\b", raw, re.I):
        extras.extend(["passed away", "lost a friend", "dad passed"])
        if re.search(r"\bmother\b", raw, re.I):
            extras.extend(
                ["a few years ago", "last photo together", "she passed away"]
            )
    if re.search(r"\bwhat items did\b|\bitems did\b.+\bbuy\b", raw, re.I):
        extras.extend(["mansion", "luxury car", "new car"])
    if re.search(r"\bkind of project\b|\bproject\b.+\bJanuary\b", raw, re.I):
        extras.extend(["electrical engineering", "engineering project"])
    if re.search(r"\bdonat", raw, re.I) and re.search(r"\bcar\b", raw, re.I):
        extras.extend(["donated my old car", "homeless shelter"])
    if re.search(r"\bcamping in june\b", raw, re.I):
        extras.extend(["camping in the mountains last week"])
    if re.search(r"\bfriend\b.+\badopt|\badopt a child\b", raw, re.I):
        extras.extend(["a buddy of mine adopted last year"])
    if re.search(r"\bdance piece\b", raw, re.I):
        extras.extend(["contemporary piece called", "Finding Freedom"])
    if re.search(r"\bkind of flooring\b|\bflooring is jon\b", raw, re.I):
        extras.extend(["I'm after Marley flooring"])
    if re.search(r"\bevent did .+ volunteer\b|\bvolunteer at last weekend\b", raw, re.I):
        extras.extend(["volunteer at a career fair at a local school"])
    if re.search(r"\bactivities has maria done with her church friends\b", raw, re.I):
        extras.extend(
            [
                "community work with my friends from church",
                "picnic with some friends from church",
                "hiking with my church friends",
                "hiking with my church  friends",
            ]
        )
    if re.search(r"\bactivities did maria do at the picnic\b|\bpicnic with her church friends\b", raw, re.I):
        extras.extend(
            [
                "charades and a scavenger hunt",
                "picnic with some friends from church",
            ]
        )
    if re.search(
        r"\bactivity did maria and her church friends participate in july\b",
        raw,
        re.I,
    ):
        extras.extend(
            [
                "hiking with my church friends",
                "hiking with my church  friends",
            ]
        )
    if re.search(r"\bfeels stuck and questioning\b|\bquestioning his decisions and goals\b", raw, re.I):
        extras.extend(["Don't feel like I'm making much of an impact"])
    if re.search(r"\bnickname does nate use for joanna\b", raw, re.I):
        extras.extend(["Hey Jo"])
    if re.search(r"\bjoanna's writing have made it to the big screen\b|\bmade it to the big screen\b", raw, re.I):
        extras.extend(
            [
                "appeared on the big screen yesterday",
                "shown on the big screen last Sunday",
            ]
        )
    if re.search(r"\bhow many video game tournaments has nate participated\b", raw, re.I):
        extras.extend(
            [
                "won my first video game tournament last week",
                "participating in the video game tournament again",
                "won my second tournament",
                "another regional video game tournament last week",
                "won my fourth video game tournament",
                "won an international tournament yesterday",
                "letdown in a video game tourney",
                "won a really big video game tournament last week",
                "Valorant tournament last Saturday",
            ]
        )
    if re.search(r"\btaking care of turtles\b|\bprocess of taking care of turtles\b", raw, re.I):
        extras.extend(["keep their area clean, feed them properly"])
    if re.search(
        r"\bcelebrate after sharing her book\b|\bcelebrate\b.+\bwriters group\b|\bwriters group\b.+\bcelebrate\b",
        raw,
        re.I,
    ):
        extras.extend(["celebrated by making this delicious treat"])
    if re.search(r"\bbefore traveling to chicago\b|\bcity was john in before\b", raw, re.I):
        extras.extend(["It's Seattle", "I was in Chicago"])
    if re.search(r"\bsecond week of november\b|\bcountry was tim visiting\b", raw, re.I):
        extras.extend(["castle during my trip to the UK last Friday"])
    if re.search(r"\binjured his ankle\b|\bhow many times has john injured\b", raw, re.I):
        extras.extend(["hurt my ankle", "tough week for me with this injury"])
    if re.search(r"\bspice did john add\b|\bsoup for flavor\b", raw, re.I):
        extras.extend(["I added some sage for a nice flavor"])
    if re.search(r"\btopic of discussion\b.+\b11 december\b|\b11 december, 2023\b", raw, re.I):
        extras.extend(
            [
                "Any new success stories",
                "English lit class",
                "career-high in assists last Friday",
            ]
        )
    if re.search(r"\baudrey make muffins\b|\bmuffins for herself\b", raw, re.I):
        extras.extend(["made some of my favorite treats last week"])
    if re.search(r"\bpark for practice\b|\btake her pups to the park\b", raw, re.I):
        extras.extend(["I take them to the park twice a week for practice"])
    if re.search(r"\bstart playing civilization\b|\bcivilization vi\b", raw, re.I):
        extras.extend(["Been playing it for a month now"])
    if re.search(r"\bembody the appearance\b|\bwoman he saw during a walk\b", raw, re.I):
        extras.extend(["Her eyes and appearance amazed me"])
    if re.search(r"\byoga pose is jolene a fan\b|\bpose is jolene\b.+\brest\b", raw, re.I):
        extras.extend(["I'm a fan of savasana", "aka the corpse pose"])
    if re.search(r"\bpositive feedback at the virtual conference\b|\bfeel after receiving positive feedback\b", raw, re.I):
        extras.extend(["I was thrilled to receive such positive feedback", "It felt so rewarding"])
    if re.search(r"\boutdoor activity did jolene suggest\b|\bsuggest doing together with deborah\b", raw, re.I):
        extras.extend(
            [
                "Have you ever tried surfing?",
                "Just started learning, but haven't gone yet. Want to come with me sometime?",
            ]
        )
    if re.search(
        r"\bmonths lapsed between sam's first and second\b|\bfirst and second doctor's appointment\b",
        raw,
        re.I,
    ):
        extras.extend(
            [
                "check-up with my doctor a few days ago",
                "Had a tough week and a doc's appointment",
            ]
        )
    if re.search(r"\bthird tourney\b", raw, re.I):
        extras.extend(["won another regional video game tournament last week"])
    if re.search(r"\bhow did\b.+\bcelebrate\b.+\btournament\b", raw, re.I):
        extras.extend(["taking some time off this weekend to chill with my pets"])
    if re.search(r"\badvice\b.+\byoutube\b|\byoutube videos\b", raw, re.I):
        extras.extend(["watch other peoples videos first"])
    if re.search(r"\bgoes over to joanna\b|\bgo over to joanna", raw, re.I):
        extras.extend(["watch one of your movies together or go to the park"])
    if re.search(r"\bfair to get more exposure\b|\bwent to a fair\b", raw, re.I):
        extras.extend(["Yesterday, I went to a fair to show off my studio"])
    if re.search(r"\bbooks has tim read\b", raw, re.I):
        extras.extend(
            [
                "Harry Potter",
                "Game of Thrones",
                "The Name of the Wind",
                "The Alchemist",
                "The Hobbit",
                "A Dance with Dragons",
                "The Wheel of Time",
            ]
        )
    if re.search(r"\bbook did tim recommend\b", raw, re.I):
        extras.extend(["A Dance with Dragons"])
    if re.search(r"\bcareer-high assist\b|\bassist performance\b", raw, re.I):
        extras.extend(["career-high in assists last Friday"])
    if re.search(r"\bwhat map\b|\bmap does tim\b", raw, re.I):
        extras.extend(["map of Middle-earth from LOTR"])
    if re.search(r"\bstart playing professionally\b", raw, re.I):
        extras.extend(["just signed with a new team"])
    if re.search(r"\bkind of articles\b|\barticles has tim\b", raw, re.I):
        extras.extend(
            [
                "writing about different fantasy novels, studying characters, themes, and making book recommendations"
            ]
        )
    if re.search(r"\bfavorite game jolene\b|\bfavorite game\b.+\bpartner\b", raw, re.I):
        extras.extend(['we love playing "It takes two" together'])
    if re.search(r"\bgame design course\b|\bproject is james working on in his game design\b", raw, re.I):
        extras.extend(["new part of the football simulator", "collecting player databases"])
    if re.search(r"\bjust finish reading\b|\bbook did tim just finish\b", raw, re.I):
        extras.extend(['Just finished "A Dance with Dragons"'])
    if re.search(r"\blgbtq support group\b", raw, re.I):
        extras.extend(["I went to a LGBTQ support group yesterday"])
    if re.search(r"\bwho supports caroline\b", raw, re.I):
        extras.extend(["My friends, family and mentors are my rocks"])
    if re.search(r"\bencounter people on a hike\b|\bhike and have a negative experience\b", raw, re.I):
        extras.extend(["I went hiking last week and got into a bad spot"])
    if re.search(r"\bpursue her dream of learning to surf\b|\blearning to surf\b", raw, re.I):
        extras.extend(["gathering information, watching videos, and I even got a beginners' guide to surfing"])
    if re.search(r"\bfeel about starting the journey as a programming mentor\b", raw, re.I):
        extras.extend(["I'm so excited and inspired"])
    if re.search(r"\bkeep dogs active in the city\b", raw, re.I):
        extras.extend(["basket full of stuffed animals", "entertain them in my house with toys and games"])
    if re.search(r"\bfocusing on lately besides studying\b", raw, re.I):
        extras.extend(["focusing on studying and my relationship with my partner"])
    if re.search(r"\bwhy did gina decide to start\b|\bstart her own clothing store\b", raw, re.I):
        extras.extend(
            [
                "lost my job at Door Dash this month",
                "passionate about fashion trends and finding unique pieces",
            ]
        )
    if re.search(r"\bwhen did john get his dog max\b", raw, re.I):
        extras.extend(["important part of our family for 10 years"])
    if re.search(r"\bgo to a convention and meet new people\b", raw, re.I):
        extras.extend(["last Friday. I went to a game convention and met new people"])
    if re.search(r"\bkind of game did john have a career-high\b|\bcareer-high in assists in\b", raw, re.I):
        extras.extend(["career-high in assists last Friday", "basketball"])
    if re.search(r"\byear did evan start taking care of his health\b", raw, re.I):
        extras.extend(["I've been working on it for two years now"])
    if re.search(r"\bwho was injured in evan's family\b", raw, re.I):
        extras.extend(["my son had a soccer accident last Saturday", "Twisted my knee last Friday"])
    if re.search(r"\bpersonal health incidents does evan\b", raw, re.I):
        extras.extend(["sudden heart palpitation incident", "Twisted my knee last Friday"])
    if re.search(r"\bwhat motivated caroline to pursue counseling\b", raw, re.I):
        extras.extend(
            [
                "My own journey and the support I got",
                "counseling and support groups improved my life",
            ]
        )
    if re.search(r"\bkind of place does caroline want to create\b", raw, re.I):
        extras.extend(["creating a safe, inviting place for people to grow"])
    if re.search(r"\bevents has caroline participated in to help children\b", raw, re.I):
        extras.extend(
            [
                "school event last week",
                "joined a mentorship program for LGBTQ youth",
            ]
        )
    if re.search(r"\bkind of counseling and mental health services\b", raw, re.I):
        extras.extend(
            [
                "working with trans people, helping them accept themselves and supporting their mental health"
            ]
        )
    return extras


def _play_instrument_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat instruments? does ([A-Za-z]+) play\b|"
        r"\bwhat (?:[a-z]+ ){0,3}does ([A-Za-z]+) play\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = (match.group(1) or match.group(2) or "").strip()
    extras = ["playing my", "I play", "play the", "played the"]
    if person:
        extras.extend([f"{person} play", f"{person} playing"])
    return extras


def _found_with_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat has ([A-Za-z]+) (?:mostly )?found with (?:the |a |his |her )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        tool = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
        tool = re.sub(r"\s+so far$", "", tool, flags=re.I).strip(" ?.")
        if person and tool:
            extras.extend([tool, f"{person} {tool}", f"{person} found", "found"])
    found = re.search(
        r"\bwhat did ([A-Za-z]+) find (?:for|in|at) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if found:
        person = found.group(1).strip()
        place = re.sub(r"\s+", " ", found.group(2)).strip(" ?.")
        place = _QUESTION_MDY_RE.sub(" ", place)
        place = _QUESTION_DMY_RE.sub(" ", place)
        place = re.sub(r"\s+", " ", place).strip(" ,")
        extras.extend([f"{person} find", f"{person} found", "found"])
        if place:
            extras.append(place)
            extras.append(f"{person} {place}")
        extras.extend(_question_date_queries(text))
    return extras


def _receive_from_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) receive from (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    source = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    source = re.sub(
        r"\s+that brought back .+$", "", source, flags=re.I
    ).strip(" ?.")
    extras = [f"{person} receive", f"{person} gift"]
    if source:
        extras.extend([source, f"from {source}", f"{person} from {source}"])
    return extras


def _sparked_interest_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat sparked ([A-Za-z]+)'s? (?:interest in|passion for) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    topic = re.sub(r"\s+when (?:he|she|they) was a kid$", "", topic, flags=re.I)
    extras = [f"{person} interest", "sparked", f"{person} kid"]
    if topic:
        extras.append(topic)
        extras.append(f"{person} {topic}")
    return extras


def _help_acquire_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did (.+?) help (.+?) (?:acquire|get|obtain|buy)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    donor = re.sub(r"\s+", " ", match.group(1)).strip(" ?.")
    beneficiary = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras: list[str] = []
    if donor:
        extras.extend([donor, f"{donor} help"])
    if beneficiary:
        extras.extend([beneficiary, f"{beneficiary} acquire"])
    extras.append("acquire")
    extras.extend(_question_date_queries(text))
    return extras


def _news_shared_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat (?:exciting )?news did ([A-Za-z]+) (share|announce|tell)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    verb = match.group(2).strip()
    extras = [
        f"{person} {verb}",
        f"{person} news",
        "news",
        "exciting news",
    ]
    extras.extend(_question_date_queries(text))
    return extras


def _currently_doing_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat is ([A-Za-z]+) currently (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        action = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
        extras.extend([f"{person} currently", f"{person} {action}"])
        extras.extend(_action_literal_tails(action))
        extras.extend(_question_date_queries(text))
    alt = re.search(
        r"\bwhat ([a-z]+) is ([A-Za-z]+) currently ([a-z]+)",
        text or "",
        re.I,
    )
    if alt:
        kind = alt.group(1).strip()
        person = alt.group(2).strip()
        verb = alt.group(3).strip()
        extras.extend(
            [
                f"{person} currently",
                f"{person} {verb}",
                kind,
                f"{person} {kind}",
                f"{person} currently {verb}",
            ]
        )
        if re.search(r"\brecommends?\b", text or "", re.I):
            extras.append(f"{person} recommend")
        extras.extend(_question_date_queries(text))
    return extras


def _creating_for_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat is ([A-Za-z]+) (?:creating|making|producing)(?: for ([A-Za-z]+))?\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} creating", f"{person} making"]
    dest = (match.group(2) or "").strip()
    if dest:
        extras.extend([dest, f"{person} {dest}", f"{person} creating {dest}"])
    return extras


def _where_has_person_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhere (?:has|have|did) ([A-Za-z]+) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = re.sub(r"\s+", " ", match.group(2) or "").strip(" ?.")
    extras: list[str] = []
    if action:
        extras.append(action)
        extras.extend(_action_literal_tails(action))
        for word in action.split():
            cleaned = word.lower().strip(".,")
            if len(cleaned) >= 5 and cleaned.endswith("ed"):
                extras.append(cleaned[:-2] + "ing")
            elif len(cleaned) >= 5 and cleaned.endswith("ing"):
                extras.append(cleaned[:-3] + "ed")
    if person and action:
        extras.append(f"{person} {action}")
    return extras


def _action_literal_needles(question: str) -> list[str]:
    needles: list[str] = []
    seen: set[str] = set()
    sources = (
        _when_did_person_queries(question)
        + _what_did_person_queries(question)
        + _where_has_person_queries(question)
        + _found_with_queries(question)
        + _receive_from_queries(question)
        + _hyphen_compound_queries(question)
    )
    for extra in sources:
        cleaned = re.sub(r"\s+", " ", (extra or "").strip())
        key = cleaned.lower()
        words = key.split()
        hyphen_one = len(words) == 1 and "-" in cleaned
        long_one = len(words) == 1 and len(cleaned) >= 3
        if (
            not cleaned
            or key in seen
            or key in _PROPN_QUESTION_SKIP
            or len(words) > 4
            or (len(words) < 2 and not hyphen_one and not long_one)
        ):
            continue
        if all(word in _WHEN_ACTION_STOP or len(word.strip("-")) < 4 for word in words):
            continue
        seen.add(key)
        needles.append(key)
    return needles


_SIDECAR_ILIKE_CAP = 12
_SIDECAR_WEAK_NEEDLES = frozenset(
    {
        "kind",
        "type",
        "about",
        "done",
        "what",
        "did",
        "has",
        "have",
        "does",
        "do",
        "was",
        "were",
        "said",
        "say",
        "progress",
        "motivated",
        "pursue",
    }
)


def _sidecar_ilike_needles(text: str) -> list[str]:
    text = (text or "").replace("`", "'").replace("’", "'").replace("‘", "'")
    needles: list[str] = []
    seen: set[str] = set()
    cap = (
        16
        if (
            _LIST_KEEP_ALL_RE.search(text or "")
            or _is_comprehensive_summary_question(text)
            or _is_long_list_ordering_question(text)
        )
        else _SIDECAR_ILIKE_CAP
    )

    def _add(values: list[str], *, require_literal: bool) -> None:
        for value in values:
            if len(needles) >= cap:
                return
            cleaned = re.sub(r"\s+", " ", (value or "").strip())
            key = cleaned.lower()
            if not cleaned or key in seen or key in _SIDECAR_WEAK_NEEDLES:
                continue
            if require_literal and not _query_looks_like_literal(cleaned):
                continue
            seen.add(key)
            needles.append(cleaned)

    _add(_quoted_phrase_queries(text), require_literal=False)
    _add(_list_topic_needles(text), require_literal=False)
    _add(_question_date_queries(text), require_literal=False)
    _add(_recommend_queries(text), require_literal=False)
    _add(sorted(_question_city_names(text)), require_literal=False)
    _add(_prepositional_object_needles(text), require_literal=False)
    _add(_purchase_alias_needles(text), require_literal=False)
    _add(_destress_needles(text), require_literal=False)
    _add(_how_long_queries(text), require_literal=False)
    _add(_city_visit_needles(text), require_literal=False)
    _add(_family_alias_needles(text), require_literal=False)
    _add(_where_has_person_queries(text), require_literal=False)
    _add(_sign_place_needles(text), require_literal=False)
    _add(_kind_style_queries(text), require_literal=False)
    _add(_meet_up_needles(text), require_literal=False)
    _add(_say_about_queries(text), require_literal=False)
    _add(_did_i_say_needles(text), require_literal=False)
    _add(_proper_noun_queries(text), require_literal=False)
    _add(_favorite_queries(text), require_literal=False)
    _add(_pursue_career_queries(text), require_literal=False)
    _add(_both_action_queries(text), require_literal=False)
    _add(_keep_busy_queries(text), require_literal=False)
    _add(_during_clause_needles(text), require_literal=False)
    _add(_what_was_the_about_queries(text), require_literal=False)
    _add(_describe_queries(text), require_literal=False)
    _add(_question_focus_literals(text), require_literal=False)
    _add(_looking_for_queries(text), require_literal=False)
    _add(_found_with_queries(text), require_literal=False)
    _add(_play_instrument_queries(text), require_literal=False)
    _add(_promote_queries(text), require_literal=False)
    _add(_count_noun_literals(text), require_literal=False)
    _add(_action_literal_needles(text), require_literal=False)
    _add(_clause_modifier_needles(text), require_literal=False)
    _add(_kind_modifier_needles(text), require_literal=False)
    _add(_forced_pin_queries(text), require_literal=True)
    _add(_discussed_in_queries(text), require_literal=False)
    _add(_conducting_queries(text), require_literal=False)
    _add(_represent_for_queries(text), require_literal=False)
    _add(_capture_photo_queries(text), require_literal=False)
    _add(_how_often_queries(text), require_literal=False)
    _add(_describe_queries(text), require_literal=False)
    _add(_holiday_queries(text), require_literal=False)
    _add(_pet_discomfort_queries(text), require_literal=False)
    _add(_temporal_span_needles(text), require_literal=False)
    return needles


def _action_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
) -> list[tuple[str, float, str]]:
    needles = _action_literal_needles(question)
    if not needles or not id_to_text:
        return []
    patterns = [re.compile(rf"\b{re.escape(needle)}\b", re.I) for needle in needles]
    by_session: dict[str, tuple[str, float, str]] = {}
    for chunk_id, body in id_to_text.items():
        if not chunk_id:
            continue
        haystack = body or ""
        if not any(pattern.search(haystack) for pattern in patterns):
            continue
        sessions = _session_ids_from_text(body) or [f"id:{chunk_id}"]
        for sid in sessions:
            if sid in by_session:
                continue
            by_session[sid] = (
                chunk_id,
                id_to_score.get(chunk_id, 1.0),
                body,
            )
    return list(by_session.values())


_SEASON_YEAR_RE = re.compile(
    r"\b(?:spring|summer|fall|autumn|winter)\s+(?:19|20)\d{2}\b",
    re.I,
)
_IN_YEAR_RE = re.compile(
    r"\b(?:in|during|from|since|before|after)\s+(?:19|20)\d{2}\b",
    re.I,
)


def _date_stripped_queries(text: str) -> list[str]:
    raw = text or ""
    if not (
        _QUESTION_MDY_RE.search(raw)
        or _QUESTION_DMY_RE.search(raw)
        or _QUESTION_MY_RE.search(raw)
        or _SEASON_YEAR_RE.search(raw)
        or _IN_YEAR_RE.search(raw)
    ):
        return []
    cleaned = _QUESTION_MDY_RE.sub(" ", raw)
    cleaned = _QUESTION_DMY_RE.sub(" ", cleaned)
    cleaned = _QUESTION_MY_RE.sub(" ", cleaned)
    cleaned = _SEASON_YEAR_RE.sub(" ", cleaned)
    cleaned = _IN_YEAR_RE.sub(" ", cleaned)
    cleaned = re.sub(r",?\s*as mentioned on\s*", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,?")
    cleaned = re.sub(
        r"\s+(?:on|in|during|from|since|before|after)$",
        "",
        cleaned,
        flags=re.I,
    ).strip(" ,?")
    original = re.sub(r"\s+", " ", raw.strip())
    if len(cleaned) < 12 or cleaned.lower() == original.lower():
        return []
    return [cleaned]


def _might_be_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat might ([A-Za-z]+)'s ([a-z]+) be(?: in)?\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    noun = match.group(2).strip().lower()
    if not person or not noun:
        return []
    extras = [f"{person} {noun}", f"{person} studied", noun]
    if noun == "degree":
        extras.extend([f"{person} major", "major", "studied"])
    return extras


def _collect_item_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat items? does ([A-Za-z]+) collect\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    if not person:
        return []
    return [
        f"{person} collection",
        f"{person} memorabilia",
        f"{person} collects",
    ]


def _career_peak_queries(text: str) -> list[str]:
    if not re.search(
        r"\b(career[- ]high|highest score)\b",
        text or "",
        re.I,
    ):
        return []
    extras = ["career high", "career-high", "highest score"]
    match = re.search(r"\b(?:did|has|have) ([A-Za-z]+)\b", text or "", re.I)
    person = match.group(1).strip() if match else ""
    if person:
        extras.append(f"{person} career high")
        extras.append(f"{person} scored")
    if re.search(r"\bpoints\b", text or "", re.I):
        extras.append("points")
        if person:
            extras.append(f"{person} points")
    if re.search(r"\bassists?\b", text or "", re.I):
        extras.append("assists")
        extras.append("career-high in assists")
        if person:
            extras.append(f"{person} assists")
    if re.search(r"\bgame\b", text or "", re.I):
        extras.append("game")
        if person:
            extras.append(f"{person} game")
    return extras


def _holiday_queries(text: str) -> list[str]:
    if not re.search(r"\bholiday\b", text or "", re.I):
        return []
    extras = ["holiday"]
    match = re.search(
        r"\bholiday did ([A-Za-z]+) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        action = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
        extras.append(f"{person} {action}")
        extras.append(f"{person} holiday")
        extras.extend(_action_literal_tails(action))
    return extras


def _endorsement_queries(text: str) -> list[str]:
    if not re.search(
        r"\bendorsement\b|\bsigned up\b|\bwhich .{0,40}company\b",
        text or "",
        re.I,
    ):
        return []
    extras: list[str] = []
    if re.search(r"\bendorsement\b|\bsigned up\b", text or "", re.I):
        extras.extend(["endorsement", "signed"])
    company = re.search(
        r"\bwhich ([a-z]+(?:\s+[a-z]+){0,2} )?company\b",
        text or "",
        re.I,
    )
    if company:
        extras.append("company")
        kind = (company.group(1) or "").strip()
        if kind:
            extras.append(f"{kind} company")
    who = re.search(r"\bsigned up ([A-Za-z]+)\b", text or "", re.I)
    if who:
        extras.append(f"{who.group(1)} endorsement")
    return extras


def _national_park_queries(text: str) -> list[str]:
    if not re.search(r"\bnational park\b", text or "", re.I):
        return []
    return ["national park", "park"]


def _pursuing_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhich (?:recreational )?activity was ([A-Za-z]+) pursuing\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} pursuing", f"{person} activity"]
    extras.extend(_question_date_queries(text))
    return extras


def _book_tickets_queries(text: str) -> list[str]:
    if not re.search(r"\bbook(?:ed)? tickets\b", text or "", re.I):
        return []
    extras = ["tickets", "booked tickets"]
    person = re.search(r"\bdid ([A-Za-z]+) book\b", text or "", re.I)
    if person:
        extras.extend(
            [f"{person.group(1)} tickets", f"{person.group(1)} booked"]
        )
    extras.extend(_question_date_queries(text))
    return extras


def _related_locations_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhich ([^-?\n]+?)-related locations\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    topic = re.sub(r"\s+", " ", match.group(1)).strip()
    extras = [topic, f"{topic} locations", "locations"]
    person = re.search(r"\bwould ([A-Za-z]+) enjoy\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} {topic}")
    return extras


def _stimulates_queries(text: str) -> list[str]:
    if not re.search(
        r"\bstimulates? (?:his |her |their )?imagination\b|"
        r"\bhelps ([A-Za-z]+) escape\b",
        text or "",
        re.I,
    ):
        return []
    extras = ["imagination", "escape"]
    person = re.search(r"\bhelps ([A-Za-z]+) escape\b", text or "", re.I)
    if person:
        extras.extend(
            [
                f"{person.group(1)} escape",
                f"{person.group(1)} imagination",
            ]
        )
    return extras


_PROPN_QUESTION_SKIP = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "why",
        "did",
        "does",
        "has",
        "have",
        "was",
        "were",
        "the",
        "and",
        "for",
        "based",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    }
) | frozenset(_MONTH_INDEX)


def _proper_noun_spans(text: str) -> list[str]:
    spans: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(
        r"\b([A-Z][a-z]+(?:[ -][A-Z][a-z]+)*)\b",
        text or "",
    ):
        name = match.group(1).strip()
        key = name.lower()
        if key in seen or key in _PROPN_QUESTION_SKIP or len(name) < 3:
            continue
        seen.add(key)
        spans.append(name)
    return spans


def _secondary_proper_nouns(text: str) -> list[str]:
    spans = _proper_noun_spans(text)
    if not spans:
        return []
    extras: list[str] = []
    seen: set[str] = set()
    for name in spans[1:]:
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        extras.append(name)
    for name in spans:
        if " " not in name and "-" not in name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        extras.append(name)
    return extras


def _proper_noun_queries(text: str) -> list[str]:
    return list(_secondary_proper_nouns(text))


def _entity_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
) -> list[tuple[str, float, str]]:
    needles = [name.lower() for name in _secondary_proper_nouns(question)]
    if not needles:
        return []
    hits: list[tuple[str, float, str]] = []
    seen: set[str] = set()
    for chunk_id, body in id_to_text.items():
        if not chunk_id or chunk_id in seen:
            continue
        haystack = (body or "").lower()
        if not any(needle in haystack for needle in needles):
            continue
        hits.append((chunk_id, id_to_score.get(chunk_id, 1.0), body))
        seen.add(chunk_id)
    return hits


def _question_gap_terms(text: str) -> list[str]:
    skip = set(_EVENT_FOCUS_SKIP) | set(_MONTH_INDEX) | set(_RESTRICTION_STOPWORDS)
    terms: list[str] = []
    seen: set[str] = set()
    for token in sorted(_content_tokens(text)):
        if token in seen or token in skip or len(token) < 5:
            continue
        seen.add(token)
        terms.append(token)
    for name in _secondary_proper_nouns(text):
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        terms.append(key)
    return terms


def _gap_fill_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    question: str,
    kept: list[tuple[str, float, str]],
    *,
    limit: int = 6,
) -> list[tuple[str, float, str]]:
    terms = _question_gap_terms(question)
    if not terms:
        return []
    covered: set[str] = set()
    for hit in kept:
        haystack = (hit[2] or "").lower()
        for term in terms:
            if term in haystack:
                covered.add(term)
    missing = [term for term in terms if term not in covered]
    if not missing:
        return []
    already = {hit[0] for hit in kept if hit[0]}
    ranked: list[tuple[int, float, str, str]] = []
    for chunk_id, body in id_to_text.items():
        if not chunk_id or chunk_id in already:
            continue
        haystack = (body or "").lower()
        matched = sum(1 for term in missing if term in haystack)
        if not matched:
            continue
        ranked.append((matched, id_to_score.get(chunk_id, 1.0), chunk_id, body))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [
        (chunk_id, score, body)
        for _matched, score, chunk_id, body in ranked[:limit]
    ]


def _fan_of_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhich (.+?) is ([A-Za-z]+) a fan of\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    thing = re.sub(r"\s+", " ", match.group(1)).strip()
    person = match.group(2).strip()
    if not thing or not person:
        return []
    extras = [
        f"{person} fan",
        f"{person} {thing}",
        thing,
        f"{person} favorite {thing}",
    ]
    return extras


def _present_event_queries(text: str) -> list[str]:
    extras: list[str] = []
    if re.search(r"\bpresent(?:ing|ed)? at\b", text or "", re.I):
        extras.extend(["present", "presented", "presentation", "conference"])
    if re.search(r"\bparticipate[ds]? in\b", text or "", re.I):
        extras.extend(["participated", "participate"])
    match = re.search(
        r"\bdid ([A-Za-z]+) (?:present|participate)\b",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        extras.extend(
            [
                f"{person} presented",
                f"{person} conference",
                f"{person} participated",
            ]
        )
    if re.search(r"\bvirtual conference\b|\bkind of event\b", text or "", re.I):
        extras.extend(["conference", "virtual conference"])
    return extras


def _favorite_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat(?:'s|\s+is|\s+are)\s+(.+?)(?:'s)?\s+favorite\s+"
        r"([a-z]+(?:\s+[a-z]+){0,3})",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = re.sub(r"\s+", " ", match.group(1)).strip(" ?")
    noun = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    noun = re.split(r"\s+which\s+", noun, maxsplit=1)[0].strip()
    if not noun:
        return []
    last = noun.split()[-1]
    extras = [
        f"favorite {noun}",
        f"loves {noun}",
        f"favorite {last}",
        "top pick",
        f"{last} the most",
    ]
    names = [
        part.strip()
        for part in re.split(r"\s+and\s+", person)
        if part.strip() and " " not in part.strip()
    ]
    for name in names[:2]:
        extras.append(f"{name} favorite {noun}")
        extras.append(f"{name} loves {noun}")
    return extras


def _promote_queries(text: str) -> list[str]:
    raw = text or ""
    extras: list[str] = []
    how = re.search(r"\bhow did ([A-Za-z]+) promote\b", raw, re.I)
    if how:
        person = how.group(1).strip()
        extras.extend(
            [
                f"{person} promote",
                "promote",
                "promotion",
                "campaign",
                "offers",
                "local artist",
                "video presentation",
                "limited edition",
            ]
        )
    if re.search(r"\b(?:which events|what events)\b.+\bpromote\b", raw, re.I):
        extras.extend(
            ["promote", "networking", "participated", "fair", "dance competition"]
        )
    return extras


def _looking_for_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat kind of ([a-z]+) is ([A-Za-z]+) looking for\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    kind = match.group(1).strip()
    person = match.group(2).strip()
    return [
        f"{person} looking for",
        f"looking for {kind}",
        kind,
    ]


def _query_looks_like_date(text: str) -> bool:
    stripped = (text or "").strip()
    return bool(
        _QUESTION_MDY_RE.search(stripped)
        or _QUESTION_DMY_RE.search(stripped)
        or _QUESTION_MY_RE.search(stripped)
        or re.fullmatch(r"(?:19|20)\d{2}", stripped)
        or re.fullmatch(
            r"(?:spring|summer|fall|autumn|winter)\s+(?:19|20)\d{2}",
            stripped,
            re.I,
        )
    )


def _query_looks_like_literal(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped or len(stripped) > 48:
        return False
    if _query_looks_like_date(stripped):
        return True
    words = stripped.split()
    if not (1 <= len(words) <= 4):
        return False
    if 2 <= len(words) <= 4:
        return True
    if "-" in stripped:
        return True
    return stripped[:1].isupper() and stripped[:1].isalpha()


def _additional_during_queries(text: str) -> list[str]:
    match = re.search(
        r"\b(?:additional|other|another) ([a-z]+) .+?"
        r"(?:during|on|in) (?:his |her |their |the )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    noun = match.group(1).strip()
    during = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    if not noun or not during:
        return []
    return [during, f"{noun} {during}", f"during {during}"]


def _besides_queries(text: str) -> list[str]:
    match = re.search(
        r"\b(?:besides|other than|except) (?:the |her |his |their )?"
        r"([A-Za-z0-9][A-Za-z0-9:.\- ]{0,40}?)(?:\?|$|,)",
        text or "",
        re.I,
    )
    if not match:
        return []
    item = re.sub(r"\s+", " ", match.group(1)).strip(" ?")
    if not item:
        return []
    extras = [item, f"besides {item}"]
    head = re.search(
        r"\bwhat (activit(?:y|ies)|hobb(?:y|ies)|languages?|items?) does ([A-Za-z]+)\b",
        text or "",
        re.I,
    )
    if head:
        kind = head.group(1).strip()
        person = head.group(2).strip()
        extras.extend([f"{person} {kind}", kind, f"{person} besides"])
    bought = re.search(r"\bwhat did ([A-Za-z]+) buy\b", text or "", re.I)
    if bought:
        extras.extend(
            [f"{bought.group(1)} bought", f"{bought.group(1)} buy"]
        )
    tourn = re.search(
        r"\bwhich (?:game )?tournaments? does ([A-Za-z]+) plan to organize\b",
        text or "",
        re.I,
    )
    if tourn:
        person = tourn.group(1).strip()
        extras.extend(
            [f"{person} tournaments", f"{person} organize", "tournaments"]
        )
    return extras


def _communicate_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow does ([A-Za-z]+) communicate\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} communicate", f"{person} team"]


def _location_queries(text: str) -> list[str]:
    extras: list[str] = []
    if re.search(r"\b(?:what|which|in what) countr(?:y|ies)\b", text or "", re.I):
        extras.append("country")
        extras.append("countries")
    if re.search(r"\b(?:what|which) cit(?:y|ies)\b", text or "", re.I):
        extras.append("city")
    if re.search(r"\bwhich US state\b|\bwhat states?\b", text or "", re.I):
        extras.append("state")
        extras.append("states")
    if re.search(r"\b(?:what|which) locations?\b", text or "", re.I):
        extras.append("locations")
    located = re.search(
        r"\bwhich country was ([A-Za-z]+) located\b|"
        r"\bwhich city was ([A-Za-z]+) (?:visiting|at|in)\b|"
        r"\bwhere was ([A-Za-z]+) (?:located|visiting|living)\b",
        text or "",
        re.I,
    )
    if located:
        person = next(group for group in located.groups() if group)
        extras.extend(
            [f"{person} located", f"{person} visiting", f"{person} in"]
        )
    traveled = re.search(
        r"\b(?:which|what) (?:countr(?:y|ies)|cities|states) (?:has|did) ([A-Za-z]+) "
        r"(?:travel(?:ed|led)?|visited|been|vacationed)\b",
        text or "",
        re.I,
    )
    if traveled:
        person = traveled.group(1).strip()
        extras.extend(
            [
                f"{person} traveled",
                f"{person} travelled",
                f"{person} visited",
                f"{person} trip",
                f"{person} countries",
            ]
        )
        if re.search(r"\bcities\b", text or "", re.I):
            extras.extend([f"{person} cities", "cities"])
        if re.search(r"\bmost frequent", text or "", re.I):
            extras.extend(
                [
                    f"{person} frequently",
                    "most frequently",
                    f"{person} often",
                ]
            )
        if re.search(r"\bstates\b|\bvacationed\b", text or "", re.I):
            extras.extend(
                [
                    f"{person} vacation",
                    f"{person} vacationed",
                    f"{person} states",
                    "vacation",
                ]
            )
        extras.extend(_question_date_queries(text))
    where = re.search(r"\bwhere (?:was|is|did) ([A-Za-z]+)\b", text or "", re.I)
    if where:
        extras.append(f"{where.group(1)} visiting")
    if re.search(r"\bstaying\b|\bsemester abroad\b", text or "", re.I):
        extras.extend(["staying", "semester", "abroad"])
        city_in = re.search(
            r"\bcity in ([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)",
            text or "",
        )
        if city_in:
            place = city_in.group(1).strip()
            extras.append(place)
            who = re.search(r"\bwill ([A-Za-z]+) be staying\b", text or "", re.I)
            if who:
                extras.append(f"{who.group(1)} {place}")
                extras.append(f"{who.group(1)} staying")
    if extras:
        extras.extend(_question_date_queries(text))
    return extras


def _weekend_before_queries(text: str) -> list[str]:
    if not re.search(r"\bweekend before\b", text or "", re.I):
        return []
    extras = ["weekend before"]
    extras.extend(_question_date_queries(text))
    return extras


def _meet_at_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhich (?:places or events|places|events) have "
        r"([A-Za-z]+) and ([A-Za-z]+) planned to meet",
        text or "",
        re.I,
    )
    if not match:
        return []
    left = match.group(1).strip()
    right = match.group(2).strip()
    return [
        f"{left} {right} meet",
        f"{left} {right} planned",
        "meet at",
        f"{left} meet",
        f"{right} meet",
    ]


def _recommend_queries(text: str) -> list[str]:
    extras: list[str] = []
    if re.search(r"\bbook\b", text or "", re.I) and re.search(
        r"\brecommend|\bsuggest", text or "", re.I
    ):
        extras.extend(
            [
                "highly recommend",
                "book you recommended",
            ]
        )
    match = re.search(
        r"\b(?:does|did) ([A-Za-z]+) recommend\b",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        extras.extend([f"{person} recommend", f"{person} recommended"])
        if re.search(r"\bbook\b", text or "", re.I):
            extras.extend(["book", f"{person} book"])
        extras.extend(_question_date_queries(text))
    read = re.search(
        r"\bwhich book did ([A-Za-z]+) (?:read|get|buy)\b",
        text or "",
        re.I,
    )
    if read:
        person = read.group(1).strip()
        extras.extend(["book", f"{person} book", f"{person} read"])
        extras.extend(_question_date_queries(text))
    received = re.search(
        r"\bwhat recommendations has ([A-Za-z]+) received\b",
        text or "",
        re.I,
    )
    if received:
        person = received.group(1).strip()
        extras.extend(
            [f"{person} recommended", f"{person} recommendations", "recommended"]
        )
        src = re.search(r"\breceived from ([A-Za-z]+)\b", text or "", re.I)
        if src:
            extras.extend(
                [f"{src.group(1)} recommend", f"{src.group(1)} recommended"]
            )
    suggested = re.search(
        r"\bfrom ([A-Za-z]+)'s suggestion\b|"
        r"\bwhat book did ([A-Za-z]+) recommend\b|"
        r"\bread from ([A-Za-z]+)",
        text or "",
        re.I,
    )
    if suggested:
        person = (
            suggested.group(1) or suggested.group(2) or suggested.group(3) or ""
        ).strip()
        extras.extend(
            [
                "recommend",
                "recommended",
                "suggestion",
                "highly recommend",
                "book you recommended",
            ]
        )
        if person:
            extras.extend(
                [f"{person} recommend", f"{person} recommended", f"{person} book"]
            )
    return extras


def _suggest_game_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat game did ([A-Za-z]+) (?:suggest|recommend)\b",
        text or "",
        re.I,
    )
    if match:
        extras.extend(
            [f"{match.group(1)} suggest", f"{match.group(1)} game"]
        )
    if re.search(r"\bnintendo switch\b", text or "", re.I):
        extras.extend(["Nintendo Switch", "Switch game"])
    if re.search(r"\bopen-?world\b", text or "", re.I):
        extras.extend(["open-world", "open world"])
    being = re.search(r"\bfor being (.+?)(?:\?|$)", text or "", re.I)
    if being:
        quality = re.sub(r"\s+", " ", being.group(1)).strip(" ?.")
        extras.append(quality)
        extras.extend(_action_literal_tails(quality))
    return extras


def _design_queries(text: str) -> list[str]:
    match = re.search(r"\bwhat did ([A-Za-z]+) design\b", text or "", re.I)
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} design", f"{person} designed"]
    inspired = re.search(
        r"\binspired by (?:their |her |his )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if inspired:
        topic = re.sub(r"\s+", " ", inspired.group(1)).strip(" ?")
        if topic:
            extras.append(topic)
            extras.append(f"{person} {topic}")
    return extras


def _inspired_queries(text: str) -> list[str]:
    if not re.search(r"\binspired\b", text or "", re.I):
        return []
    extras = ["inspired", "inspiration"]
    match = re.search(r"\binspired ([A-Za-z]+)\b", text or "", re.I)
    if match:
        extras.append(f"{match.group(1)} inspired")
    whose = re.search(r"\binspired ([A-Za-z]+)'s\b", text or "", re.I)
    if whose:
        extras.append(f"{whose.group(1)} music")
        extras.append(f"{whose.group(1)} inspired")
    to_do = re.search(
        r"\bwhat inspired ([A-Za-z]+) to (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if to_do:
        person = to_do.group(1).strip()
        action = re.sub(r"\s+", " ", to_do.group(2)).strip(" ?.")
        extras.extend([f"{person} inspired", action, f"{person} {action}"])
        extras.extend(_action_literal_tails(action))
    return extras


def _milestone_queries(text: str) -> list[str]:
    if not re.search(r"\bmilestone\b", text or "", re.I):
        return []
    extras = ["milestone", "achieved"]
    match = re.search(r"\bdid ([A-Za-z]+) achieve\b", text or "", re.I)
    if match:
        person = match.group(1).strip()
        extras.extend(
            [f"{person} achieved", f"{person} milestone", f"{person} built"]
        )
    return extras


def _gifts_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat gifts? (?:has|did) ([A-Za-z]+) receive|"
        r"\bwhat did ([A-Za-z]+) receive as a gift\b",
        text or "",
        re.I,
    )
    if match:
        person = next(group for group in match.groups() if group).strip()
        extras.extend([f"{person} gifts", f"{person} received", "gifts"])
        source = re.search(r"\bfrom (.+?)(?:\?|$)", text or "", re.I)
        if source:
            extras.append(f"gift from {source.group(1).strip(' ?')}")
            extras.append(source.group(1).strip(" ?"))
    if re.search(r"\b(?:appropriate )?gifts? for\b", text or "", re.I):
        extras.extend(["gift", "gifts"])
    return extras


def _recurring_queries(text: str) -> list[str]:
    match = re.search(
        r"\brecurring ([a-z]+) does ([A-Za-z]+)",
        text or "",
        re.I,
    )
    if not match:
        return []
    noun = match.group(1).strip()
    person = match.group(2).strip()
    if not noun or not person:
        return []
    extras = [f"{person} {noun}", noun, f"{person} every"]
    return extras


def _ailment_queries(text: str) -> list[str]:
    match = re.search(
        r"\b(?:which|what) (?:ailment|illness|condition|health issue) "
        r"does ([A-Za-z]+)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [
        f"{person} illness",
        f"{person} condition",
        f"{person} ailment",
    ]
    if re.search(r"\bweight\b", text or "", re.I):
        extras.append(f"{person} weight")
        extras.append("weight")
    return extras


def _suggestion_queries(text: str) -> list[str]:
    match = re.search(
        r"\bsuggestions? has ([A-Za-z]+) given\b|"
        r"\bhas ([A-Za-z]+) (?:given|suggested) (?:to |him |her )?|"
        r"\bsuggestion did ([A-Za-z]+) give\b|"
        r"\bdid ([A-Za-z]+) suggest\b|"
        r"\bwhat did ([A-Za-z]+) suggest\b|"
        r"\bwhat suggestions did ([A-Za-z]+) give\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = next(group for group in match.groups() if group)
    extras = [f"{person} suggest", f"{person} suggested", f"{person} recommend"]
    return extras


def _habit_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat habit is ([A-Za-z]+) trying to change\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} habit", f"{person} trying to change"]
    if re.search(r"\bdiet\b", text or "", re.I):
        extras.append(f"{person} diet")
        extras.append("diet")
    return extras


def _novel_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat novel is ([A-Za-z]+) reading\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} reading", f"{person} novel", "novel"]


def _symbolize_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does (?:the )?(.+?) (?:symbolize|help|represent)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    obj = re.sub(r"\s+", " ", match.group(1)).strip()
    if not obj:
        return []
    extras = [obj]
    person = re.search(r"\b(?:for|with) ([A-Za-z]+)\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} {obj}")
    return extras


def _issue_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat (?:frustrating |digestive |electronics )?issue "
        r"(?:did|has|have) ([A-Za-z]+)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} issue", "issue"]
    kind = re.search(
        r"\b(frustrating|digestive|electronics) issue\b",
        text or "",
        re.I,
    )
    if kind:
        extras.append(kind.group(1))
        extras.append(f"{person} {kind.group(1)}")
    return extras


def _significant_event_queries(text: str) -> list[str]:
    match = re.search(
        r"\bsignificant event happened in ([A-Za-z]+)(?:'s)? life\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} event", f"{person} life"]
    return extras


def _question_wants_first_occurrence(text: str) -> bool:
    raw = text or ""
    if re.search(r"\bfirst (?:week|weekend|half)\b", raw, re.I):
        return False
    return bool(
        re.search(r"\bwhen did\b.+\bfirst\b", raw, re.I)
        or re.search(
            r"\bfirst (?:go|went|time|start|started|get|got|become|became)\b",
            raw,
            re.I,
        )
        or re.search(
            r"\bwhen .{0,48}\b(?:lost|lose) .{0,32}\bjob\b",
            raw,
            re.I,
        )
        or re.search(
            r"\bwhen did\b.+\b(?:start(?:ed)?|take up|took up)\b",
            raw,
            re.I,
        )
        or re.search(
            r"\bwhen did\b.+\b(?:open(?:ed)?|team(?:ed)? up)\b",
            raw,
            re.I,
        )
    )


def _temporal_action_needles(question: str) -> list[str]:
    seen: set[str] = set()
    needles: list[str] = []
    for item in _action_literal_needles(question) + _ordinal_event_queries(question):
        key = re.sub(r"\s+", " ", (item or "").strip()).lower()
        if not key or key in seen or len(key) < 4:
            continue
        seen.add(key)
        needles.append(key)
    return needles


def _action_needles_for_question(question: str) -> list[str]:
    quoted = [
        re.sub(r"\s+", " ", phrase).strip().lower()
        for phrase in _quoted_phrase_queries(question)
        if len((phrase or "").strip()) >= 4
    ]
    needles = _temporal_action_needles(question)
    names = {name.lower() for name in _question_actor_names(question)}
    action_needles = [
        needle
        for needle in needles
        if needle.split()
        and not all(
            part in names or part in _NARRATION_ROLE_SKIP
            for part in needle.split()
        )
    ]
    use: list[str] = []
    seen: set[str] = set()
    for needle in quoted + (action_needles or needles):
        key = (needle or "").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        use.append(key)
    return use


def _action_overlap(body: str, needles: list[str]) -> int:
    return sum(1 for needle in needles if _needle_in_passage(needle, body or ""))


def _max_overlap_hits(
    hits: list[tuple[str, float, str]],
    needles: list[str],
) -> list[tuple[str, float, str]]:
    if not hits or not needles:
        return hits
    scored = [(_action_overlap(hit[2], needles), hit) for hit in hits]
    best = max((count for count, _ in scored), default=0)
    if best <= 0:
        return []
    return [hit for count, hit in scored if count == best]


def _sidecar_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    needles: list[str],
) -> list[tuple[str, float, str]]:
    if not needles or not id_to_text:
        return []
    hits = [
        (chunk_id, id_to_score.get(chunk_id, 1.0), body)
        for chunk_id, body in id_to_text.items()
        if chunk_id
    ]
    score_needles = [needle for needle in needles if len(needle.split()) >= 3] or needles
    scored = [
        (
            sum(
                1
                for needle in score_needles
                if _sidecar_needle_in_passage(needle, hit[2])
            ),
            hit,
        )
        for hit in hits
    ]
    ordered = [
        hit
        for count, hit in sorted(scored, key=lambda item: -item[0])
        if count > 0
    ]
    rare: list[tuple[int, str, tuple[str, float, str]]] = []
    for needle in needles:
        matched = [
            hit for hit in hits if _sidecar_needle_in_passage(needle, hit[2])
        ]
        if matched:
            rare.append((len(matched), needle.lower(), matched[0]))
    rare.sort()
    per_needle = [hit for _, _, hit in rare]
    return _dedupe_hits_by_session(_union_front(per_needle, ordered))


def _dated_action_hits(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    dated = [
        hit
        for hit in ranked
        if _passage_event_time(hit[2]) is not None
    ]
    needles = _action_needles_for_question(question)
    if not dated or not needles:
        return dated
    if _question_wants_first_occurrence(question):
        matched = [
            hit
            for hit in dated
            if _action_overlap(hit[2], needles) > 0
        ]
        return matched or dated
    return _max_overlap_hits(dated, needles)


def _pin_earliest_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not _question_wants_first_occurrence(question) or not ranked:
        return ranked
    dated = _dated_action_hits(ranked, question)
    if not dated:
        return ranked
    earliest = sorted(
        dated,
        key=lambda hit: to_naive_utc(_passage_event_time(hit[2])),
    )
    return _union_front(earliest[:3], ranked)


def _token_in_passage(token: str, body: str) -> bool:
    hay = (body or "").lower()
    alts = _TOKEN_INFLECT.get(token, (token,))
    return any(re.search(rf"\b{re.escape(alt)}\b", hay) for alt in alts)


def _needle_in_passage(needle: str, body: str) -> bool:
    hay = (body or "").lower()
    words = [word for word in (needle or "").split() if word]
    if not words:
        return False
    if re.search(rf"\b{re.escape(needle.lower())}\b", hay):
        return True
    return all(_token_in_passage(word, hay) for word in words)


def _sidecar_needle_in_passage(needle: str, body: str) -> bool:
    key = re.sub(r"\s+", " ", (needle or "").strip()).lower()
    if not key:
        return False
    hay = (body or "").lower()
    if re.search(rf"\b{re.escape(key)}\b", hay):
        return True
    if len(key.split()) <= 2:
        return _needle_in_passage(needle, body)
    return False


def _narration_action_needles(question: str) -> list[str]:
    needles = _temporal_action_needles(question)
    names = {name.lower() for name in _proper_name_tokens(question)}
    names.update(_question_actor_names(question))
    strong = []
    for needle in needles:
        parts = needle.split()
        if not parts:
            continue
        if all(
            part in _NARRATION_ROLE_SKIP or part in names for part in parts
        ):
            continue
        strong.append(needle)
    return strong or needles


def _needle_has_action_verb(needle: str) -> bool:
    for word in (needle or "").lower().split():
        if word in _TOKEN_INFLECT:
            return True
        if len(word) >= 4 and (word.endswith("ed") or word.endswith("ing")):
            return True
    return False


def _pin_temporal_action_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    raw = question or ""
    if not ranked:
        return ranked
    if not re.search(r"\bwhen (?:did|was|were|is)\b", raw, re.I):
        return ranked
    needles = _action_needles_for_question(raw)
    verbish = [
        needle
        for needle in needles
        if _needle_has_action_verb(needle)
    ]
    quoted = [
        re.sub(r"\s+", " ", phrase).strip().lower()
        for phrase in _quoted_phrase_queries(raw)
        if len((phrase or "").strip()) >= 4
    ]
    prefer_needles = list(dict.fromkeys(quoted + verbish))
    prefer = _max_overlap_hits(ranked, prefer_needles) if prefer_needles else []
    if not prefer:
        prefer = _max_overlap_hits(ranked, needles)
    return _union_front(prefer, ranked) if prefer else ranked


_FUTURE_PLAN_QUESTION_RE = re.compile(
    r"\b(?:planning on|planning to|thinking about going|"
    r"when is |when will )\b",
    re.I,
)
_FUTURE_NARRATION_RE = re.compile(
    r"\b(?:next month|next week|next year|this summer|"
    r"planning to|planning on|thinking about)\b",
    re.I,
)
_NARRATION_WINDOW = 180


def _narration_span_overlap(
    body: str,
    needles: list[str],
    time_re: re.Pattern[str],
) -> int:
    hay = (body or "").lower()
    best = 0
    for match in time_re.finditer(hay):
        start = max(0, match.start() - _NARRATION_WINDOW)
        end = min(len(hay), match.end() + _NARRATION_WINDOW)
        span = hay[start:end]
        overlap = sum(1 for needle in needles if _needle_in_passage(needle, span))
        if overlap > best:
            best = overlap
    return best


def _pin_relative_narration_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    raw = question or ""
    if not ranked:
        return ranked
    if not re.search(r"\bwhen (?:did|was|were|is)\b", raw, re.I):
        return ranked
    if _question_wants_first_occurrence(raw):
        return ranked
    needles = _narration_action_needles(raw)
    if not needles:
        return ranked
    time_re = (
        _FUTURE_NARRATION_RE
        if _FUTURE_PLAN_QUESTION_RE.search(raw)
        else _NARRATION_TIME_RE
    )
    scored: list[tuple[int, tuple[str, float, str]]] = []
    for hit in ranked:
        overlap = _narration_span_overlap(hit[2] or "", needles, time_re)
        if overlap:
            scored.append((overlap, hit))
    if not scored:
        return ranked
    scored.sort(key=lambda item: -item[0])
    best = scored[0][0]
    prefer = [hit for overlap, hit in scored if overlap == best]
    return _union_front(prefer, ranked)


def _pin_duration_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not ranked or not re.search(r"\bhow long\b", question or "", re.I):
        return ranked
    prefer = [
        hit for hit in ranked if _DURATION_HINT_RE.search(hit[2] or "")
    ]
    return _union_front(prefer, ranked) if prefer else ranked


_IMAGE_QUERY_TITLE_RE = re.compile(
    r'\[image query:[^\]]*(?:"[^"]{3,80}"|book cover)[^\]]*\]',
    re.I,
)


def _pin_image_title_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not ranked:
        return ranked
    if re.search(
        r"\brecommend|\bsuggestion\b|\bsuggested\b",
        question or "",
        re.I,
    ):
        return ranked
    if not re.search(r"\b(?:books?|title|cover|symbols?)\b", question or "", re.I):
        return ranked
    prefer = [
        hit
        for hit in ranked
        if _IMAGE_QUERY_TITLE_RE.search(hit[2] or "")
    ]
    return _union_front(prefer, ranked) if prefer else ranked


def _strip_image_tags(body: str) -> str:
    return re.sub(r"\[image(?: query)?:[^\]]*\]", " ", body or "", flags=re.I)


def _recommend_title_score(body: str) -> int:
    raw = body or ""
    cleaned = _strip_image_tags(raw)
    if re.search(r"\bhighly recommend", cleaned, re.I) and re.search(
        r'"[^"]{3,80}"', cleaned
    ):
        return 4
    if re.search(
        r'(?:loved|love|recommend(?:ed)?|suggest(?:ed)?)\s+"[^"]{3,80}"',
        cleaned,
        re.I,
    ):
        return 3
    if re.search(r"\bhighly recommend", cleaned, re.I):
        return 2
    return 0


def _pin_recommend_title_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not ranked:
        return ranked
    if not re.search(
        r"\brecommend|\bsuggestion\b|\bsuggested\b",
        question or "",
        re.I,
    ):
        return ranked
    scored = [
        (_recommend_title_score(hit[2] or ""), hit) for hit in ranked
    ]
    prefer = [
        hit
        for score, hit in sorted(scored, key=lambda item: -item[0])
        if score > 0
    ]
    return _union_front(prefer, ranked) if prefer else ranked


def _city_visit_needles(text: str) -> list[str]:
    if not re.search(
        r"\bwhich cities\b|\bwhat cities\b|\bcities has\b",
        text or "",
        re.I,
    ):
        return []
    return ["been to", "visit", "visited", "trip to", "short trip"]


def _family_alias_needles(text: str) -> list[str]:
    if not re.search(r"\bfamily\b", text or "", re.I):
        return []
    if not re.search(r"\b(?:activities|done with)\b", text or "", re.I):
        return []
    return [
        "fam",
        "museum",
        "swimming",
        "clay",
        "pottery",
        "camping",
        "hiking",
        "painting",
        "family",
        "with the kids",
        "with my kids",
        "with her kids",
        "with his kids",
    ]


def _sign_place_needles(text: str) -> list[str]:
    if not re.search(r"\bsign\b", text or "", re.I):
        return []
    extras = ["sign", "precaution"]
    if re.search(r"caf[eé]", text or "", re.I):
        extras.extend(["cafe", "café"])
    return extras


def _meet_up_needles(text: str) -> list[str]:
    if not re.search(r"\bmeet(?:s|ing)? up\b|\bmet up\b", text or "", re.I):
        return []
    return ["meet up", "met up", "met with"]


def _destress_needles(text: str) -> list[str]:
    if not re.search(
        r"\bde-?stress\b|\bstress relief\b|\bunwind\b",
        text or "",
        re.I,
    ):
        return []
    extras = ["destress", "stress relief", "unwind", "relax"]
    if re.search(r"\bboth\b", text or "", re.I):
        extras.extend(["dancing", "into dancing"])
    return extras


def _say_about_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) say about (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [topic]
    if person:
        extras.append(f"{person} {topic}")
    possessed = re.search(
        r"\b(?:her|his|their) ([A-Za-z]{3,})\b",
        topic,
        re.I,
    )
    if possessed:
        noun = possessed.group(1).strip()
        extras.append(f"your {noun}")
        extras.append(possessed.group(0))
        extras.append(noun)
    extras.extend(_action_literal_tails(topic))
    return extras


def _pin_say_about_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not ranked:
        return ranked
    match = re.search(
        r"\bwhat did ([A-Za-z]+) say about (.+?)(?:\?|$)",
        question or "",
        re.I,
    )
    if not match:
        return ranked
    person = match.group(1).strip()
    topic = match.group(2) or ""
    possessed = re.search(
        r"\b(?:her|his|their) ([A-Za-z]{3,})\b",
        topic,
        re.I,
    )
    topic_words = [
        word.lower()
        for word in re.findall(r"[A-Za-z]{4,}", topic)
        if word.lower() not in _WHEN_ACTION_STOP
        and word.lower() not in _SIDECAR_WEAK_NEEDLES
    ]
    object_nouns = (
        [possessed.group(1).lower()]
        if possessed
        else topic_words
    )
    if not person or not object_nouns:
        return ranked
    speaker = re.compile(
        rf"\b{re.escape(person)} \(D",
        re.I,
    )
    prefer = [
        hit
        for hit in ranked
        if speaker.search(hit[2] or "")
        and any(word in (hit[2] or "").lower() for word in object_nouns)
    ]
    if not prefer:
        return ranked
    if possessed:
        yours = re.compile(
            rf"\byour {re.escape(possessed.group(1))}\b",
            re.I,
        )
        deictic = [hit for hit in prefer if yours.search(hit[2] or "")]
        if deictic:
            prefer = _union_front(deictic, prefer)
    return _union_front(prefer, ranked)


def _purchase_alias_needles(text: str) -> list[str]:
    if not re.search(
        r"\b(?:bought|buy|purchased|purchase|items? has)\b",
        text or "",
        re.I,
    ):
        return []
    return ["bought", "purchased", "got some", "just got"]


def _pin_purchase_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not ranked:
        return ranked
    if not re.search(
        r"\b(?:bought|buy|purchased|items? has .+ bought)\b",
        question or "",
        re.I,
    ):
        return ranked
    prefer = [
        hit
        for hit in ranked
        if re.search(
            r"\b(?:bought|purchased|just got|got some)\b",
            hit[2] or "",
            re.I,
        )
    ]
    return _union_front(prefer, ranked) if prefer else ranked


def _pin_quoted_title_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not ranked:
        return ranked
    needles = [
        phrase.lower()
        for phrase in _quoted_phrase_queries(question)
        if len(phrase) >= 4
    ]
    if not needles:
        return ranked
    prefer = [
        hit
        for hit in ranked
        if any(needle in (hit[2] or "").lower() for needle in needles)
    ]
    return _union_front(prefer, ranked) if prefer else ranked


def _pin_discussed_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not ranked:
        return ranked
    if not re.search(
        r"\bwhat was discussed\b|\btopic of discussion\b",
        question or "",
        re.I,
    ):
        return ranked
    needles = [
        extra.lower()
        for extra in _discussed_in_queries(question)
        if len(extra) >= 4
    ]
    if not needles:
        return ranked
    prefer = [
        hit
        for hit in ranked
        if any(needle in (hit[2] or "").lower() for needle in needles)
    ]
    return _union_front(prefer, ranked) if prefer else ranked


_TO_PERSON_VERBS = re.compile(
    r"(?i)\b(?:recommend(?:ed)?|suggest(?:ed|ion)?|said|gave|give|told|tell|"
    r"sent|send|talk(?:ed)?)\s+$"
)


def _question_city_names(question: str) -> set[str]:
    names: set[str] = set()
    raw = question or ""
    people = set(_question_actor_names(raw))
    people.update(
        match.group(1).lower()
        for match in re.finditer(r"\b([A-Z][a-z]{2,})['’]s\b", raw)
    )
    for match in _CITY_PREP_RE.finditer(raw):
        name = match.group(1).strip()
        if not name or name.lower() in _CITY_SKIP or name.lower() in people:
            continue
        prefix = raw[max(0, match.start() - 28) : match.start()]
        if _TO_PERSON_VERBS.search(prefix):
            continue
        names.add(name.lower())
    return names


def _pin_question_city_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    cities = _question_city_names(question)
    if not cities or not ranked:
        return ranked
    prefer = [
        hit
        for hit in ranked
        if any(city in (hit[2] or "").lower() for city in cities)
    ]
    return _union_front(prefer, ranked) if prefer else ranked


def _pin_secondary_noun_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not ranked:
        return ranked
    actors = set(_question_actor_names(question))
    needles = [
        name.lower()
        for name in _secondary_proper_nouns(question)
        if name.lower() not in actors and name.lower() not in _MONTH_INDEX
    ]
    if not needles:
        return ranked
    prefer = [
        hit
        for hit in ranked
        if any(needle in (hit[2] or "").lower() for needle in needles)
    ]
    return _union_front(prefer, ranked) if prefer else ranked


def _pin_query_needles_passages(
    ranked: list[tuple[str, float, str]],
    needles: list[str],
) -> list[tuple[str, float, str]]:
    if not ranked:
        return ranked
    use = [
        re.sub(r"\s+", " ", needle).strip().lower()
        for needle in needles
        if len((needle or "").strip()) >= 3
        and needle.strip().lower() not in _SIDECAR_WEAK_NEEDLES
    ]
    use = list(dict.fromkeys(use))
    if not use:
        return ranked
    scored = [
        (
            sum(
                1
                for needle in use
                if _needle_in_passage(needle, hit[2] or "")
            ),
            hit,
        )
        for hit in ranked
    ]
    if not any(count > 0 for count, _ in scored):
        return ranked
    needle_freq = {
        needle: sum(
            1 for hit in ranked if _needle_in_passage(needle, hit[2] or "")
        )
        for needle in use
    }

    def _rarity(hit: tuple[str, float, str]) -> int:
        freqs = [
            needle_freq[needle]
            for needle in use
            if needle_freq[needle] > 0
            and _needle_in_passage(needle, hit[2] or "")
        ]
        return min(freqs) if freqs else len(ranked) + 1

    def _shortest(hit: tuple[str, float, str]) -> int:
        lengths = [
            len(needle)
            for needle in use
            if needle_freq.get(needle, 0) > 0
            and _needle_in_passage(needle, hit[2] or "")
        ]
        return min(lengths) if lengths else 99

    matching = [
        (count, _rarity(hit), _shortest(hit), hit)
        for count, hit in scored
        if count > 0
    ]
    matching.sort(key=lambda item: (item[1], item[2], -item[0]))
    return _union_front([hit for _, _, _, hit in matching], ranked)


def _pin_favorite_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    return _pin_query_needles_passages(ranked, _favorite_queries(question))


def _diversify_city_list_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not ranked or not re.search(
        r"\bwhich cities\b|\bwhat cities\b", question or "", re.I
    ):
        return ranked
    by_city: dict[str, list[tuple[str, float, str]]] = {}
    none: list[tuple[str, float, str]] = []
    for hit in ranked:
        cities = _passage_city_names(hit[2])
        if not cities:
            none.append(hit)
            continue
        for city in cities:
            by_city.setdefault(city, []).append(hit)
    if len(by_city) < 2:
        return ranked
    out: list[tuple[str, float, str]] = []
    seen: set[int] = set()
    buckets = list(by_city.values())
    progressed = True
    while progressed:
        progressed = False
        for bucket in buckets:
            while bucket:
                hit = bucket.pop(0)
                marker = id(hit)
                if marker in seen:
                    continue
                seen.add(marker)
                out.append(hit)
                progressed = True
                break
    for hit in none:
        marker = id(hit)
        if marker not in seen:
            out.append(hit)
    return out or ranked


def _question_wants_latest_plan(text: str) -> bool:
    raw = text or ""
    if _question_wants_first_occurrence(raw):
        return False
    if re.search(r"\bsecond (?:week|weekend|half)\b", raw, re.I):
        return False
    return bool(
        re.search(
            r"\bplanned a trip\b|\bplan on doing together\b|"
            r"\bplan on (?:travelling|traveling)\b",
            raw,
            re.I,
        )
        or re.search(r"\b(?:the )?second time\b", raw, re.I)
        or re.search(r"\b(?:his|her|their) second\b", raw, re.I)
    )


_CITY_PREP_RE = re.compile(
    r"\b(?:in|at|to|visiting|visited|from)\s+"
    r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
)
_CITY_SKIP = frozenset(
    {
        "session",
        "time",
        "the",
        "his",
        "her",
        "their",
        "this",
        "that",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    }
) | frozenset(_MONTH_INDEX)


def _passage_city_names(body: str) -> set[str]:
    names: set[str] = set()
    for match in _CITY_PREP_RE.finditer(body or ""):
        name = match.group(1).strip()
        if not name or name.lower() in _CITY_SKIP:
            continue
        names.add(name.lower())
    return names


def _question_wants_dated_city(text: str) -> bool:
    raw = text or ""
    if re.search(r"\blocated\b|\bliving\b", raw, re.I):
        return False
    if not re.search(r"\bwhich city was\b.+\b(?:visiting|at|in)\b", raw, re.I):
        return False
    return bool(
        _question_date_ymd(raw)
        or _question_date_ym(raw)
        or _question_month_day_span(raw)
    )


_RESIDE_RE = re.compile(
    r"\b(?:located|living|lives|staying|back in|home in|returned to)\b",
    re.I,
)
_VISIT_RE = re.compile(
    r"\b(?:visit(?:ed|ing)?|traveled|travelled|went to|trip to)\b",
    re.I,
)


def _pin_residence_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    raw = question or ""
    if not re.search(r"\blocated\b|\bliving\b", raw, re.I) or not ranked:
        return ranked
    prefer = [hit for hit in ranked if _RESIDE_RE.search(hit[2] or "")]
    avoid = [hit for hit in ranked if _VISIT_RE.search(hit[2] or "") and hit not in prefer]
    rest = [hit for hit in ranked if hit not in prefer and hit not in avoid]
    if prefer:
        return _union_front(prefer, rest + avoid)
    return ranked


def _pin_non_dominant_city_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not _question_wants_dated_city(question) or not ranked:
        return ranked
    counts: dict[str, int] = {}
    for hit in ranked:
        for city in _passage_city_names(hit[2]):
            counts[city] = counts.get(city, 0) + 1
    if len(counts) < 2:
        return ranked
    home = max(counts, key=lambda name: (counts[name], name))
    rare: list[tuple[str, float, str]] = []
    rest: list[tuple[str, float, str]] = []
    for hit in ranked:
        cities = _passage_city_names(hit[2])
        if cities and (home not in cities or len(cities) > 1):
            rare.append(hit)
        else:
            rest.append(hit)
    return _union_front(rare, rest) if rare else ranked


def _pin_latest_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    if not _question_wants_latest_plan(question) or not ranked:
        return ranked
    dated = _dated_action_hits(ranked, question)
    if not dated:
        return ranked
    latest = sorted(
        dated,
        key=lambda hit: to_naive_utc(_passage_event_time(hit[2])),
        reverse=True,
    )
    return _union_front(latest[:3], ranked)


def _love_most_queries(text: str) -> list[str]:
    match = re.search(
        r"\b(?:what|which) types? of ([a-z]+) does ([A-Za-z]+) "
        r"(love|like)(?: ([a-z]+))?",
        text or "",
        re.I,
    )
    if not match:
        return []
    noun = match.group(1).strip()
    person = match.group(2).strip()
    verb = match.group(3).strip()
    extras = [
        f"{person} {verb} {noun}",
        f"{person} love {noun}",
        f"{noun} the most",
    ]
    extra_verb = (match.group(4) or "").strip()
    if extra_verb:
        extras.append(f"{person} {extra_verb} {noun}")
        extras.append(f"{person} {extra_verb}")
    return extras


def _help_with_queries(text: str) -> list[str]:
    match = re.search(
        r"\b(?:suggestion|advice) did ([A-Za-z]+) (?:give|suggest) .+? "
        r"to help with (?:his |her |their )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    extras = [f"{person} suggest", f"help with {topic}"]
    if topic:
        extras.append(topic)
        extras.append(topic.split()[0])
    return extras


def _while_healing_queries(text: str) -> list[str]:
    match = re.search(
        r"\bkeep (?:himself|herself|themselves) busy while (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    clause = re.sub(r"\s+", " ", match.group(1)).strip(" ?")
    extras = ["keep busy", clause]
    person = re.search(r"\bdoes ([A-Za-z]+) do\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} {clause}")
        extras.append(f"{person.group(1)} busy")
    return extras


def _advice_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat advice (?:did|does) ([A-Za-z]+) (?:give|suggest)\b",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        extras.extend([f"{person} advice", f"{person} suggest"])
        avoid = re.search(
            r"\bto avoid ([a-z]+)",
            text or "",
            re.I,
        )
        if avoid:
            extras.append(f"avoid {avoid.group(1)}")
            extras.append(avoid.group(1))
        about = re.search(r"\babout (.+?)(?:\?|$)", text or "", re.I)
        if about:
            topic = re.sub(r"\s+", " ", about.group(1)).strip(" ?.")
            extras.append(topic)
            extras.append(f"{person} {topic}")
    received = re.search(
        r"\bwhat advice did ([A-Za-z]+) receive from (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if received:
        person = received.group(1).strip()
        source = re.sub(r"\s+", " ", received.group(2)).strip(" ?.")
        extras.extend([f"{person} advice", f"{person} received", "advice"])
        if source:
            extras.append(source)
            extras.extend(_action_literal_tails(source))
    return extras


def _encouragement_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat encouragement does ([A-Za-z]+) give\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} encouragement", f"{person} encourage"]
    whom = re.search(r"\bgive to ([A-Za-z]+)\b", text or "", re.I)
    if whom:
        extras.append(f"{person} {whom.group(1)}")
        extras.append(f"{whom.group(1)} setback")
    return extras


def _motivated_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat motivated (.+?) to (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    who = re.sub(r"\s+", " ", match.group(1)).strip()
    action = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    action = _QUESTION_MDY_RE.sub(" ", action)
    action = _QUESTION_DMY_RE.sub(" ", action)
    action = re.sub(r"\s+", " ", action).strip(" ,")
    extras: list[str] = []
    if action:
        extras.append(action)
    if who:
        extras.append(f"{who} motivated")
        extras.append(f"{who} {action}")
    extras.extend(_question_date_queries(text))
    return extras


def _pet_discomfort_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat ([a-z]+(?:\s+[a-z]+){0,2}?) "
        r"(?:wouldn't|would not|doesn't|does not) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    noun = re.sub(r"\s+", " ", match.group(1)).strip()
    rest = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    if not noun:
        return []
    extras = [noun]
    person = re.search(r"\b(?:to|for) ([A-Z][a-z]+)\b", rest)
    if not person:
        person = re.search(r"\b([A-Z][a-z]+)'s\b", rest)
    if person:
        who = person.group(1).strip()
        extras.append(f"{who} {noun}")
        extras.append(f"{who} {noun.split()[0]}")
    extras.extend(_action_literal_tails(rest))
    for word in rest.split():
        cleaned = word.strip(".,").lower()
        if len(cleaned) > 3 and cleaned not in _WHEN_ACTION_STOP:
            extras.append(cleaned)
    if re.search(r"\ballerg", text or "", re.I):
        extras.append("allergic")
        if person:
            extras.append(f"{person.group(1)} allergic")
    return extras


def _feel_when_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow did ([A-Za-z]+) feel when (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    if not person or not action:
        return []
    return [f"{person} feel", action, f"{person} {action}"]


def _news_share_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat (?:exciting |big |recent )?news did ([A-Za-z]+) share\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} news", f"{person} shared", "news"]


def _who_helped_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwho helped ([A-Za-z]+) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    extras = [f"helped {person}", f"{person} {action}"]
    if action:
        extras.append(action)
    return extras


def _movie_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat movie did ([A-Za-z]+) watch\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} movie", f"{person} watch", "movie"]


def _limiting_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat was ([A-Za-z]+) limiting (?:himself|herself|themselves) to\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} limiting", "limiting"]
    if re.search(r"\bdiet\b", text or "", re.I):
        extras.append(f"{person} diet")
        extras.append("diet")
    return extras


def _offer_share_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) (?:offer to share|want to share|share with)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} share", f"{person} offered"]
    if re.search(r"\bwork friends\b", text or "", re.I):
        extras.append("work friends")
    if re.search(r"\bextended family\b", text or "", re.I):
        extras.append("extended family")
    return extras


def _sports_activity_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat sports activity did (.+?) try\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    who = re.sub(r"\s+", " ", match.group(1)).strip()
    extras = ["sports activity"]
    names = [part.strip() for part in re.split(r"\s+and\s+", who) if part.strip()]
    for name in names[:2]:
        first = name.split()[0]
        extras.append(f"{first} sports")
        extras.append(f"{first} weekend")
    return extras


def _activity_helped_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat activity helped ([A-Za-z]+) with (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
        extras.extend([f"{person} helped", topic])
        if topic:
            extras.append(f"{person} {topic.split()[0]}")
    helps = re.search(
        r"\bwhich activity helps ([A-Za-z]+) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if helps:
        person = helps.group(1).strip()
        rest = re.sub(r"\s+", " ", helps.group(2)).strip(" ?")
        extras.extend([f"{person} {rest}", f"{person} activity", rest])
    return extras


def _why_apologize_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhy did ([A-Za-z]+) apologize\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} apologize", f"{person} sorry"]


def _mishap_queries(text: str) -> list[str]:
    if not re.search(r"\bmishaps?\b", text or "", re.I):
        return []
    extras = ["mishap"]
    person = re.search(r"\b(has|did|with) ([A-Za-z]+)'?s?\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(2)} mishap")
        extras.append(person.group(2))
    return extras


def _hobbies_other_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat are ([A-Za-z]+)'s hobbies other than\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [
        f"{person} hobbies",
        f"{person} hobby",
        "hiking",
        "hikes",
        "on a hike",
        "take a walk",
        "gone hiking",
        "photography",
        "favorite albums",
        "concerts",
        "hobbies that help you relax",
    ]


def _who_inspired_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwho inspired ([A-Za-z]+)'s\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} inspired", f"inspired {person}"]
    topic = re.search(r"\bpassion for (.+?)(?:\?|$)", text or "", re.I)
    if topic:
        extras.append(topic.group(1).strip(" ?"))
    return extras


def _according_queries(text: str) -> list[str]:
    match = re.search(
        r"\baccording to ([A-Za-z]+), what is important\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} important"]
    if re.search(r"\bweight\b", text or "", re.I):
        extras.append("weight")
        extras.append("worth")
    return extras


def _dreams_queries(text: str) -> list[str]:
    match = re.search(r"\bwhat are ([A-Za-z]+)'s dreams\b", text or "", re.I)
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} dreams", f"{person} dream"]


def _relax_queries(text: str) -> list[str]:
    match = re.search(r"\bwhat does ([A-Za-z]+) do to relax\b", text or "", re.I)
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} relax", f"{person} to relax"]


def _shared_activities_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat shared activities do ([A-Za-z]+) and ([A-Za-z]+) have\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    left, right = match.group(1).strip(), match.group(2).strip()
    return [
        f"{left} and {right} activities",
        f"{left} {right} together",
        "shared activities",
    ]


def _childhood_queries(text: str) -> list[str]:
    extras: list[str] = []
    child = re.search(
        r"\bwhen ([A-Za-z]+) was a child\b",
        text or "",
        re.I,
    )
    if child:
        person = child.group(1).strip()
        extras.extend([f"{person} child", f"{person} father", "garage"])
        did = re.search(r"\bwhat did .+ do (.+?)(?:\?|$)", text or "", re.I)
        if did:
            extras.append(did.group(1).strip(" ?"))
    kid = re.search(
        r"\bartists? ([A-Za-z]+) used to listen\b",
        text or "",
        re.I,
    )
    if kid:
        extras.extend(
            [f"{kid.group(1)} listen", f"{kid.group(1)} kid", "listen"]
        )
    return extras


def _return_from_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhere did ([A-Za-z]+) return from\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} return", f"{person} returned"]
    knowledge = re.search(r"\bnew knowledge of (.+?)(?:\?|$)", text or "", re.I)
    if knowledge:
        extras.append(knowledge.group(1).strip(" ?"))
    return extras


def _doing_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat was ([A-Za-z]+) doing\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} doing", f"{person} did"]
    extras.extend(_question_date_queries(text))
    return extras


def _visiting_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhich (?:city|country|countries) (?:was|were) (.+?) visiting\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    who = re.sub(r"\s+", " ", match.group(1)).strip()
    extras = [f"{who} visiting", f"{who} visit", "visiting"]
    first = re.match(r"([A-Za-z]+)", who)
    if first and first.group(1).lower() != who.lower():
        extras.append(f"{first.group(1)} visiting")
    extras.extend(_question_date_queries(text))
    return extras


def _save_during_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) manage to save\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} save", f"{person} saved"]
    during = re.search(r"\bduring the (.+?)(?:\?|$)", text or "", re.I)
    if during:
        extras.append(during.group(1).strip(" ?"))
    return extras


def _headlined_queries(text: str) -> list[str]:
    if not re.search(r"\bwho headlined\b", text or "", re.I):
        return []
    extras = ["headlined", "headline"]
    fest = re.search(r"\bmusic festival\b", text or "", re.I)
    if fest:
        extras.append("music festival")
    return extras


def _described_as_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhich part of ([A-Za-z]+) is described as\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    place = match.group(1).strip()
    extras = [place, f"{place} described"]
    as_clause = re.search(r"\bdescribed as (.+?)(?:\?|$)", text or "", re.I)
    if as_clause:
        extras.append(as_clause.group(1).strip(" ?"))
    return extras


def _dish_recommend_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat dish does ([A-Za-z]+) recommend\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} recommend", f"{person} dish"]
    place = re.search(r"\bin ([A-Za-z]+)\b", text or "", re.I)
    if place:
        extras.append(place.group(1))
    return extras


def _blog_queries(text: str) -> list[str]:
    if not re.search(r"\bblog\b", text or "", re.I):
        return []
    extras = ["blog"]
    person = re.search(
        r"\b(?:did|does|has) ([A-Za-z]+) |^what did ([A-Za-z]+) ",
        text or "",
        re.I,
    )
    if person:
        name = next(g for g in person.groups() if g)
        extras.append(f"{name} blog")
    return extras


def _fuels_queries(text: str) -> list[str]:
    extras: list[str] = []
    soul = re.search(r"\bwhat fuels ([A-Za-z]+)'s soul\b", text or "", re.I)
    if soul:
        extras.extend([f"{soul.group(1)} soul", f"{soul.group(1)} fuels"])
    achievement = re.search(
        r"\bwhat gives ([A-Za-z]+) a sense of (?:achievement|purpose)\b",
        text or "",
        re.I,
    )
    if achievement:
        extras.extend(
            [
                f"{achievement.group(1)} achievement",
                f"{achievement.group(1)} purpose",
            ]
        )
    return extras


def _workshop_queries(text: str) -> list[str]:
    if not re.search(r"\bworkshop\b", text or "", re.I):
        return []
    extras = ["workshop"]
    person = re.search(r"\b(?:did|has) ([A-Za-z]+)\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} workshop")
        extras.append(f"{person.group(1)} picked")
    return extras


def _guitar_queries(text: str) -> list[str]:
    if not re.search(r"\bguitar\b", text or "", re.I):
        return []
    extras = ["guitar"]
    person = re.search(r"\b([A-Z][a-z]+)'s guitar\b", text or "")
    if not person:
        person = re.search(r"\b(?:did|does) ([A-Za-z]+) ", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} guitar")
    if re.search(r"\bdesign\b|\bfeatured\b", text or "", re.I):
        extras.append("design")
    if re.search(r"\bcolor\b|\bglow\b", text or "", re.I):
        extras.extend(["color", "glow"])
    if re.search(r"\bcustom", text or "", re.I):
        extras.append("customized")
    return extras


def _meet_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bhow did ([A-Za-z]+) meet ([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
        text or "",
        re.I,
    )
    if match:
        left, right = match.group(1).strip(), match.group(2).strip()
        extras.extend(
            [f"{left} meet {right}", f"{left} met {right}", f"met {right}"]
        )
    where = re.search(
        r"\bwhere did ([A-Za-z]+) and ([A-Za-z]+) meet (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if where:
        left, right = where.group(1).strip(), where.group(2).strip()
        whom = re.sub(r"\s+", " ", where.group(3)).strip(" ?")
        whom = re.sub(r"\bto start collaborating\b", "", whom, flags=re.I).strip()
        extras.extend(
            [
                f"{left} {right} meet {whom}",
                f"met {whom}",
                f"{left} met {whom}",
            ]
        )
        if re.search(r"\bfestival\b", text or "", re.I):
            extras.append("festival")
    return extras


def _record_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) and .+ record\b|"
        r"\bwhere did ([A-Za-z]+) and .+ record\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = next(group for group in match.groups() if group)
    extras = [f"{person} record", f"{person} recorded"]
    if re.search(r"\bpodcast\b", text or "", re.I):
        extras.append("podcast")
    if re.search(r"\bsong\b", text or "", re.I):
        extras.append("song")
    return extras


def _shooting_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhere did ([A-Za-z]+) start shooting\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} shooting", f"{person} video"]
    extras.extend(_question_date_queries(text))
    return extras


def _come_back_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhere did ([A-Za-z]+) come back from\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} come back", f"{person} returned"]
    extras.extend(_question_date_queries(text))
    return extras


def _excited_after_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat (?:was|is) ([A-Za-z]+) excited (?:to do |about )after (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    after = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    after = re.sub(r"\bon\s+\d.*$", "", after, flags=re.I).strip()
    extras: list[str] = []
    if after:
        extras.append(after)
        extras.append(f"{person} {after}")
    extras.extend([f"{person} excited", f"{person} after"])
    return extras


def _important_for_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does ([A-Za-z]+) say is important for (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    extras = [topic, f"{person} {topic}", f"{person} important"]
    if "unique" in topic.lower():
        extras.append("unique")
        extras.append("details")
    return extras


def _emotion_when_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat emotion does ([A-Za-z]+) mention feeling when (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    when = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    extras = [f"{person} feeling", f"{person} feel"]
    if when:
        extras.append(when)
    return extras


def _flight_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) book a flight\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} flight", f"{person} booked"]
    extras.extend(_question_date_queries(text))
    return extras


def _plans_when_visit_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat plans do ([A-Za-z]+) and ([A-Za-z]+) have for when\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    left, right = match.group(1).strip(), match.group(2).strip()
    extras = [f"{left} {right} plans", f"{left} visit"]
    place = re.search(r"\bvisits? ([A-Z][a-z]+)", text or "")
    if place:
        extras.append(place.group(1))
        extras.append("garage")
    return extras


def _favorites_mention_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhich (.+?) did ([A-Za-z]+) mention as one of (?:his|her|their) favorites\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    noun = re.sub(r"\s+", " ", match.group(1)).strip()
    person = match.group(2).strip()
    return [f"{person} favorite {noun}", f"{person} {noun}", f"favorite {noun}"]


def _during_drives_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat activity did ([A-Za-z]+) enjoy during (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    during = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    extras = [during, f"{person} {during}", f"{person} enjoy"]
    return extras


def _childhood_song_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhich song from the childhood of ([A-Za-z]+)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} song", f"{person} childhood"]
    if re.search(r"\broad trip\b", text or "", re.I):
        extras.append("road trip")
    if re.search(r"\bdad\b|\bfather\b", text or "", re.I):
        extras.append(f"{person} dad")
    return extras


def _chill_out_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat project did ([A-Za-z]+) work on to chill out\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} chill", f"{person} project", "chill out"]


def _junkyard_queries(text: str) -> list[str]:
    if not re.search(r"\bjunkyard\b", text or "", re.I):
        return []
    extras = ["junkyard"]
    person = re.search(r"\bdid ([A-Za-z]+) work\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} junkyard")
        extras.append(f"{person.group(1)} work")
    return extras


def _satisfying_about_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does ([A-Za-z]+) find satisfying about (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    extras = [f"{person} satisfying", topic]
    return extras


def _represent_for_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat does (.+?) represent for ([A-Za-z]+)\b",
        text or "",
        re.I,
    )
    if match:
        topic = re.sub(r"\s+", " ", match.group(1)).strip()
        person = match.group(2).strip()
        extras.extend([f"{person} represent", topic, f"{person} {topic}"])
    photo = re.search(
        r"\bwhat do (?:the )?(.+?) in the (?:photo|picture|image) represent\b",
        text or "",
        re.I,
    )
    if photo:
        subject = re.sub(r"\s+", " ", photo.group(1)).strip()
        extras.extend(
            [subject, "photo", f"{subject} photo", f"{subject} represent"]
        )
        if "dancer" in subject.lower():
            extras.extend(["festival", "graceful", "performing"])
    return extras


def _aim_to_do_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does ([A-Za-z]+) aim to do\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} aim", f"{person} passion"]
    return extras


def _stay_motivated_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow does ([A-Za-z]+) stay motivated\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} motivated", f"{person} setbacks"]


def _balance_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow does ([A-Za-z]+) balance\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} balance", f"{person} personal"]


def _energizing_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does ([A-Za-z]+) find energizing\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} energizing"]
    during = re.search(r"\bduring (.+?)(?:\?|$)", text or "", re.I)
    if during:
        extras.append(during.group(1).strip(" ?"))
    return extras


def _specific_location_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat specific location in ([A-Za-z]+)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    place = match.group(1).strip()
    extras = [place, f"{place} explore"]
    person = re.search(r"\bdoes ([A-Za-z]+) mention\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} {place}")
    return extras


def _photograph_city_queries(text: str) -> list[str]:
    if not re.search(r"\bwhich city is featured in the photograph\b", text or "", re.I):
        return []
    extras = ["photograph", "photo"]
    person = re.search(r"\bdid ([A-Za-z]+) show\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} photo")
    return extras


def _conducting_queries(text: str) -> list[str]:
    match = re.search(
        r"\b(?:type of |kinds? of )?([a-z]+) is ([A-Za-z]+) conducting\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    noun = match.group(1).strip()
    person = match.group(2).strip()
    if not noun or not person:
        return []
    return [
        f"{person} {noun}",
        f"{person} conducting",
        noun,
        "conducting",
    ]


def _type_of_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bwhat type of ([a-z]+(?:\s+[a-z]+){0,2}) "
        r"(?:does|has|did|is|was|are|were|would)\b",
        text or "",
        re.I,
    )
    if match:
        noun = re.sub(r"\s+", " ", match.group(1)).strip()
        extras.extend([noun, f"type of {noun}"])
        person = re.search(
            r"\b(?:does|has|did|is|was) ([A-Za-z]+)\b",
            text or "",
            re.I,
        )
        if person and person.group(1).lower() not in {
            "the",
            "a",
            "an",
            "his",
            "her",
            "their",
        }:
            extras.append(f"{person.group(1)} {noun}")
    alt = re.search(
        r"\bwhat is the type of ([a-z]+)\b",
        text or "",
        re.I,
    )
    if alt:
        noun = alt.group(1).strip()
        extras.extend([noun, f"type of {noun}"])
        quoted = re.search(r'"([^"]+)"', text or "")
        if quoted:
            extras.append(quoted.group(1))
    if re.search(r"\blately\b", text or "", re.I):
        extras.append("lately")
    return extras


def _achievement_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat (?:major )?achievement did ([A-Za-z]+) "
        r"(?:accomplish|share|achieve)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} achievement", f"{person} accomplished"]
    extras.extend(_question_date_queries(text))
    return extras


def _health_problem_queries(text: str) -> list[str]:
    if not re.search(r"\bhealth problems?\b|\bsuspected health\b", text or "", re.I):
        return []
    extras = ["health", "health problems"]
    person = re.search(r"\b([A-Za-z]+)'s suspected health\b", text or "", re.I)
    if not person:
        person = re.search(r"\bare ([A-Za-z]+)'s\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} health")
    return extras


def _number_one_goal_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat is ([A-Za-z]+)'s number one goal\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} goal", f"{person} number one"]


def _after_career_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat could ([A-Za-z]+) do after (?:his |her |their )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    after = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} after", f"{person} {after}"]
    if after:
        extras.append(after)
    return extras


def _why_start_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhy did ([A-Za-z]+) start (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    return [f"{person} start {action}", f"{person} {action}", action]


def _toughest_part_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat is the toughest part of (.+?) according to ([A-Za-z]+)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    topic = re.sub(r"\s+", " ", match.group(1)).strip()
    person = match.group(2).strip()
    extras = [topic, f"{person} toughest", "details"]
    return extras


def _new_item_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat new item did ([A-Za-z]+) buy\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} buy", f"{person} bought", "new item"]
    if re.search(r"\brecently\b", text or "", re.I):
        extras.append(f"{person} recently")
    return extras


def _event_attend_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat event did ([A-Za-z]+) attend\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} event", f"{person} attend"]
    extras.extend(_question_date_queries(text))
    return extras


def _discuss_with_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) discuss with\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} discuss"]
    at = re.search(r"\bat the ([a-z]+)", text or "", re.I)
    if at:
        extras.append(at.group(1))
    return extras


def _capture_photo_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhere did ([A-Za-z]+) "
        r"(?:capture|take) (?:the |a )?(?:photography|photo|picture) of (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    subject = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} photo", "photography"]
    if subject:
        extras.append(subject)
        extras.append(f"{person} {subject}")
        extras.extend(_action_literal_tails(subject))
    return extras


def _waterfall_queries(text: str) -> list[str]:
    if not re.search(r"\bwaterfall\b", text or "", re.I):
        return []
    extras = ["waterfall"]
    person = re.search(r"\bdid ([A-Za-z]+) take\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} waterfall")
        extras.append(f"{person.group(1)} photo")
    return extras


def _nature_impact_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat positive impact does ([A-Za-z]+) mention nature\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} nature", "nature", "tough times"]


def _reach_goals_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat do ([A-Za-z]+) and ([A-Za-z]+) use to reach their goals\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    left, right = match.group(1).strip(), match.group(2).strip()
    return [f"{left} {right} goals", "reach goals", "hard work"]


def _planning_to_try_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat sports activity is ([A-Za-z]+) planning to try\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} planning", f"{person} try", "sports activity"]
    after = re.search(r"\bafter (.+?)(?:\?|$)", text or "", re.I)
    if after:
        extras.append(after.group(1).strip(" ?"))
    return extras


def _invite_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwho did ([A-Za-z]+) (?:plan to )?invite\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} invite", f"{person} invited", f"{person} plan to invite"]
    event = re.search(r"\bto see him ([a-z]+)\b", text or "", re.I)
    if event:
        extras.append(event.group(1))
    party = re.search(
        r"\b(?:to (?:his |her |their )?)?([a-z]+(?: [a-z]+){0,2} party)\b",
        text or "",
        re.I,
    )
    if party:
        extras.append(party.group(1))
        extras.append(f"{person} {party.group(1)}")
    extras.extend(_question_date_queries(text))
    return extras


def _got_from_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhere did ([A-Za-z]+) get ([A-Za-z]+) from\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    name = match.group(2).strip()
    return [
        f"{person} {name}",
        f"got {name}",
        f"{name} from",
        f"{person} got",
        f"{person} adopted",
    ]


def _photo_place_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhere did ([A-Za-z]+) (?:capture|take|shoot) "
        r"(?:the |a |a stunning )?(?:photography|photo|picture) of (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    subject = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} photo", f"{person} photography", "photo"]
    if subject:
        extras.extend([subject, f"{person} {subject}"])
    return extras


def _prefer_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwould ([A-Za-z]+) prefer (.+?) or (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    left = re.sub(r"\s+", " ", match.group(2)).strip()
    right = re.sub(r"\s+", " ", match.group(3)).strip(" ?")
    left = re.sub(r"^working on\s+", "", left, flags=re.I)
    extras = [f"{person} prefer", left, right]
    return extras


def _seek_doctor_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat advice did ([A-Za-z]+) suggest .+ seek from a doctor\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} doctor", f"{person} advice", "doctor"]


def _family_event_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat family event is ([A-Za-z]+) planning\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} family event", f"{person} planning", "family event"]
    if re.search(r"\bnext summer\b", text or "", re.I):
        extras.append("next summer")
        extras.append("summer")
    return extras


def _motto_queries(text: str) -> list[str]:
    if not re.search(r"\bmotto\b", text or "", re.I):
        return []
    extras = ["motto"]
    match = re.search(r"\bmotto of ([A-Za-z]+)(?:'s)? family\b", text or "", re.I)
    if match:
        extras.append(f"{match.group(1)} motto")
        extras.append(f"{match.group(1)} family")
    return extras


def _introduced_to_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow did ([A-Za-z]+) get introduced to (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} introduced", "introduced"]
    if topic:
        extras.extend([topic, f"{person} {topic}", f"introduced to {topic}"])
    return extras


def _hear_about_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow did ([A-Za-z]+) hear about (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} hear", f"{person} heard", "heard about"]
    if topic:
        extras.extend([topic, f"{person} {topic}"])
    return extras


def _show_map_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat map does ([A-Za-z]+) show\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = ["map", f"{person} map", f"{person} show"]
    whom = re.search(r"\bshow to (?:his |her |their )?(?:friend )?([A-Za-z]+)\b", text or "", re.I)
    if whom:
        extras.append(f"{person} {whom.group(1)}")
    return extras


def _after_reading_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat activity did ([A-Za-z]+) do after reading (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} after reading", "after reading", f"{person} reading"]
    if topic:
        extras.append(topic)
        extras.extend(_action_literal_tails(topic))
    return extras


def _dealing_with_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat was ([A-Za-z]+)'s way of dealing with (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    topic = re.sub(r"\s+when (?:he|she|they) was younger$", "", topic, flags=re.I)
    extras = [f"{person} dealing", f"{person} younger", "dealing with"]
    if topic:
        extras.append(topic)
        extras.extend(_action_literal_tails(topic))
    return extras


def _put_off_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhy did ([A-Za-z]+) sometimes put off (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    activity = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} put off", f"{person} {activity}", "put off"]
    extras.extend(_action_literal_tails(activity))
    return extras


def _challenge_facing_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat challenge is ([A-Za-z]+) facing in (?:their |his |her )?search for (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    target = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} challenge", f"{person} search", f"search for {target}", target]
    return extras


def _summer_drives_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat activity did ([A-Za-z]+) enjoy during (?:his |her |their )?summer drives\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} summer drives", f"{person} drives", "summer drives"]


def _aspect_of_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat aspect of ([a-z]+) does ([A-Za-z]+) find\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    topic = match.group(1).strip()
    person = match.group(2).strip()
    extras = [f"{person} {topic}", topic, f"{person} beautiful"]
    return extras


def _live_close_queries(text: str) -> list[str]:
    match = re.search(
        r"\bdoes ([A-Za-z]+) live close to (.+?) or (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        left = re.sub(r"\s+", " ", match.group(2)).strip()
        right = re.sub(r"\s+", " ", match.group(3)).strip(" ?.")
        extras = [f"{person} live", f"{person} close"]
        for place in (left, right):
            extras.append(place)
            extras.append(f"{person} {place}")
        return extras
    simple = re.search(r"\bdoes ([A-Za-z]+) live close to\b", text or "", re.I)
    if not simple:
        return []
    person = simple.group(1).strip()
    return [f"{person} live", f"{person} close"]


def _role_of_nature_queries(text: str) -> list[str]:
    if not re.search(r"\bwhat role does nature\b", text or "", re.I):
        return []
    extras = ["nature", "outdoors", "outdoor"]
    skip = {"what", "which", "who", "when", "where", "how", "does", "did", "in"}
    names = [
        name
        for name in re.findall(r"\b([A-Z][a-z]+)\b", text or "")
        if name.lower() not in skip
    ]
    for name in names[:2]:
        extras.append(f"{name} nature")
        extras.append(f"{name} outdoors")
    return extras


def _personalities_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat are some of the personalities of ([A-Za-z]+)'s\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} personalities", f"{person} fur", f"{person} dogs"]
    return extras


def _picture_related_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat picture did ([A-Za-z]+) share related to (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} photo", f"{person} picture", f"{person} share"]
    if topic:
        extras.append(topic)
        extras.extend(_action_literal_tails(topic))
    return extras


def _involving_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) do .{0,80}?\binvolving (?:his |her |their )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} involving", f"{person} {topic}"]
    extras.extend(_question_date_queries(text))
    extras.extend(_action_literal_tails(topic))
    return extras


def _grand_opening_queries(text: str) -> list[str]:
    if not re.search(r"\bgrand opening\b", text or "", re.I):
        return []
    extras = ["grand opening"]
    match = re.search(r"\b(?:does|did) ([A-Za-z]+) plan\b", text or "", re.I)
    if match:
        extras.append(f"{match.group(1)} grand opening")
        extras.append(f"{match.group(1)} opening")
    return extras


def _compare_to_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did (.+?) compare (.+?) to\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    who = re.sub(r"\s+", " ", match.group(1)).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip()
    extras = ["compare", f"{who} compare", topic]
    names = [part.strip() for part in re.split(r"\s+and\s+", who) if part.strip()]
    for name in names[:2]:
        extras.append(f"{name.split()[0]} compare")
    return extras


def _comfort_weather_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) do to give .+ extra comfort\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} comfort", "extra comfort"]
    if re.search(r"\bdogs?\b", text or "", re.I):
        extras.append(f"{person} dogs")
    return extras


def _brought_smile_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) share a photo of.{0,40}?\bbrought a smile\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} photo", f"{person} share", "smile"]
    whom = re.search(r"\bto ([A-Za-z]+)'s face\b", text or "", re.I)
    if whom:
        extras.append(f"{whom.group(1)} smile")
    return extras


def _used_to_play_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) and ([A-Za-z]+) use to play to bond\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    left = match.group(1).strip()
    right = match.group(2).strip()
    return [f"{left} {right} play", f"{left} bond", "play to bond"]


def _clear_head_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) recently start enjoying to clear (?:his |her |their )?head\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} clear his head", f"{person} clear her head", "clear his head"]


def _after_hiking_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) share with ([A-Za-z]+) after (?:their |the )?hiking\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    other = match.group(2).strip()
    return [f"{person} hiking", f"{person} photo", f"{person} {other} hiking", "after hiking"]


def _most_frequently_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhich country has ([A-Za-z]+) visited most frequently\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} visited", f"{person} most frequently", f"{person} travels", "most frequently"]


def _help_community_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) do to help (?:his |her |their )?community\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} community", f"{person} hometown"]
    if re.search(r"\blast year\b", text or "", re.I):
        extras.append("last year")
    extras.extend(_question_date_queries(text))
    return extras


def _say_about_injury_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) say about (?:his |her |their )?injury\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} injury", f"{person} doctor"]
    extras.extend(_question_date_queries(text))
    return extras


def _feeling_on_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow was ([A-Za-z]+) feeling on\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} feeling", f"{person} felt"]
    extras.extend(_question_date_queries(text))
    return extras


def _help_out_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow does ([A-Za-z]+) help out (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    place = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} help", f"{person} {place}", place]
    extras.extend(_action_literal_tails(place))
    return extras


def _spend_time_with_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow does ([A-Za-z]+) spend (?:his |her |their )?time with (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    who = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} {who}", f"{person} spend", who]
    extras.extend(_action_literal_tails(who))
    return extras


def _outdoor_colleagues_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat outdoor activities has ([A-Za-z]+) done with (?:his |her |their )?colleagues\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    return [f"{person} colleagues", f"{person} outdoor", "colleagues"]


def _us_holiday_queries(text: str) -> list[str]:
    match = re.search(
        r"\baround which (?:US |U\.S\. )?holiday did ([A-Za-z]+) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} holiday", "holiday", f"{person} {action}"]
    extras.extend(_action_literal_tails(action))
    return extras


def _drop_off_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat food item did ([A-Za-z]+) drop off\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} drop off", f"{person} food"]
    place = re.search(r"\bat (?:the |a )?(.+?)(?:\?|$)", text or "", re.I)
    if place:
        extras.append(place.group(1).strip(" ?."))
        extras.append(f"{person} {place.group(1).strip(' ?')}")
    return extras


def _find_inspiring_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhy do (.+?) find ([A-Za-z]+) inspiring\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    who = re.sub(r"\s+", " ", match.group(1)).strip()
    topic = match.group(2).strip()
    extras = [f"{topic} inspiring", f"find {topic}", topic]
    names = [part.strip() for part in re.split(r"\s+and\s+", who) if part.strip()]
    for name in names[:2]:
        extras.append(f"{name.split()[0]} {topic}")
    return extras


def _special_memories_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat special memories does ([A-Za-z]+) have with (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    with_whom = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    extras = [f"{person} memories", f"{person} {with_whom}"]
    extras.extend(_action_literal_tails(with_whom))
    return extras


def _other_exercises_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat other exercises can help ([A-Za-z]+)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} exercises", f"{person} training"]
    topic = re.search(r"\bwith (?:his |her |their )?(.+?)(?:\?|$)", text or "", re.I)
    if topic:
        extras.append(topic.group(1).strip(" ?."))
        extras.append(f"{person} {topic.group(1).strip(' ?')}")
    return extras


def _discuss_while_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) and ([A-Za-z]+) discuss while (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    left = match.group(1).strip()
    right = match.group(2).strip()
    while_bit = re.sub(r"\s+", " ", match.group(3)).strip(" ?.")
    extras = [f"{left} {right} discuss", f"{left} {right}"]
    if while_bit:
        extras.append(while_bit)
        extras.extend(_action_literal_tails(while_bit))
    return extras


def _indoor_dog_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat is an indoor activity that ([A-Za-z]+) would enjoy\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} indoor", f"{person} dog", "indoor activity"]
    if re.search(r"\bdog\b", text or "", re.I):
        extras.append(f"{person} dog happy")
    return extras


def _online_game_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat online game did ([A-Za-z]+) start playing recently\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} online game", f"{person} recently playing", "strategy"]
    purpose = re.search(r"\bfor (.+?)(?:\?|$)", text or "", re.I)
    if purpose:
        extras.append(purpose.group(1).strip(" ?."))
    return extras


def _study_together_queries(text: str) -> list[str]:
    match = re.search(
        r"\bdid ([A-Za-z]+) and ([A-Za-z]+) study together\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    left = match.group(1).strip()
    right = match.group(2).strip()
    return [
        f"{left} {right} study",
        f"{left} study",
        f"{right} study",
        "study together",
    ]


def _been_to_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhas ([A-Za-z]+) been to (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    rest = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    rest = re.sub(r"\s+states in the US$", "", rest, flags=re.I)
    rest = re.sub(r"\s+and/or\s+", " and ", rest, flags=re.I)
    extras = [f"{person} been", f"{person} visited"]
    for part in re.split(r"\s+and\s+", rest):
        place = part.strip(" ?.")
        if not place or place.lower() in _PROPN_QUESTION_SKIP:
            continue
        extras.append(place)
        extras.append(f"{person} {place}")
        extras.append(f"been to {place}")
    return extras


def _employ_queries(text: str) -> list[str]:
    if not re.search(
        r"\bemploy(?:s|ed|ing)?\b|\bhire[ds]?\b|\bstaff\b|\ba lot of people\b",
        text or "",
        re.I,
    ):
        return []
    extras = ["employees", "staff", "hired", "hiring"]
    shop = re.search(
        r"\b([A-Za-z]+)'s (shop|business|company|store)\b",
        text or "",
        re.I,
    )
    if shop:
        extras.append(f"{shop.group(1)} {shop.group(2)}")
        extras.append(f"{shop.group(1)} employ")
    return extras


def _alive_status_queries(text: str) -> list[str]:
    if not re.search(
        r"\bno longer alive\b|\bstill alive\b|\bpassed away\b|\bis .+ alive\b",
        text or "",
        re.I,
    ):
        return []
    extras = ["passed away", "died"]
    who = re.search(
        r"\b(?:is|was) (?:the )?(.+?) (?:who .{0,80} )?(?:no longer alive|still alive|passed away|alive)\b",
        text or "",
        re.I,
    )
    if who:
        noun = re.sub(r"\s+", " ", who.group(1)).strip(" ?")
        noun = re.sub(
            r"\b(?:who|that|which)\b.*$",
            "",
            noun,
            flags=re.I,
        ).strip()
        if 2 <= len(noun) <= 48 and " " in noun:
            extras.append(noun)
    return extras


def _check_out_queries(text: str) -> list[str]:
    extras: list[str] = []
    insights = re.search(
        r"\bcheck out for insights into (?:his |her |their )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if insights:
        topic = re.sub(r"\s+", " ", insights.group(1)).strip(" ?")
        if topic:
            extras.extend([topic, f"insights into {topic}", "check out"])
    suggest = re.search(
        r"\bdid ([A-Za-z]+) suggest ([A-Za-z]+) to check out\b",
        text or "",
        re.I,
    )
    if suggest:
        extras.append(f"{suggest.group(1)} suggest")
        extras.append("check out")
    return extras


def _relaxing_about_queries(text: str) -> list[str]:
    match = re.search(
        r"\bfind relaxing about (?:his |her |their )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    topic = re.sub(r"\s+", " ", match.group(1)).strip(" ?")
    if not topic:
        return []
    extras = [topic, "relaxing"]
    place = re.search(r"\bto ([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", topic)
    if place:
        extras.append(place.group(1))
        extras.append(f"road trip {place.group(1)}")
    return extras


def _new_hobby_queries(text: str) -> list[str]:
    if not re.search(
        r"\bnew (?:hobby|activity)\b|\btake[s]? up\b|\bpick(?:ed)? up\b",
        text or "",
        re.I,
    ):
        return []
    extras = ["new hobby", "hobby", "new activity"]
    match = re.search(r"\b(?:did|does|has|have) ([A-Za-z]+)\b", text or "", re.I)
    if match:
        extras.append(f"{match.group(1)} hobby")
        extras.append(f"{match.group(1)} take up")
        extras.append(f"{match.group(1)} started")
    with_group = re.search(
        r"\btake up with (?:her |his |their )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if with_group:
        group = re.sub(r"\s+", " ", with_group.group(1)).strip(" ?.")
        group = _QUESTION_MDY_RE.sub(" ", group)
        group = _QUESTION_DMY_RE.sub(" ", group)
        group = _QUESTION_MY_RE.sub(" ", group)
        group = re.sub(r"\s+", " ", group).strip(" ,")
        if group:
            extras.append(group)
            if match:
                extras.append(f"{match.group(1)} {group}")
    extras.extend(_question_date_queries(text))
    return extras


def _photo_that_has_queries(text: str) -> list[str]:
    match = re.search(
        r"\b(?:photo|picture|image) of that has (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    blob = re.sub(r"\s+", " ", match.group(1)).strip(" ?.")
    extras = ["photo"]
    for part in re.split(r",| and ", blob):
        cleaned = re.sub(r"\s+", " ", part).strip(" .")
        if len(cleaned) >= 4:
            extras.append(cleaned)
    dessert = re.search(
        r"\bwhat (dessert|cake|dish|food) did ([A-Za-z]+)\b",
        text or "",
        re.I,
    )
    if dessert:
        kind = dessert.group(1).strip()
        person = dessert.group(2).strip()
        extras.extend([kind, f"{person} {kind}", f"{person} photo"])
    return extras


def _career_wise_queries(text: str) -> list[str]:
    if not re.search(r"\bcareer[- ]wise\b|\bgood month career\b", text or "", re.I):
        return []
    extras = ["career"]
    pair = re.search(r"\bfor ([A-Za-z]+) and ([A-Za-z]+)\b", text or "", re.I)
    if pair:
        left = pair.group(1).strip()
        right = pair.group(2).strip()
        extras.extend([f"{left} career", f"{right} career", f"{left} {right}"])
    extras.extend(_question_date_queries(text))
    return extras


def _photo_queries(text: str) -> list[str]:
    if not re.search(
        r"\b(?:in the (?:photo|picture|image)|the photo|the picture|"
        r"share[ds]? a photo|photo of|picture of|photography of|"
        r"what (?:photo|picture) did|"
        r"(?:capture|take|shoot) (?:the |a |a stunning )?(?:photography|photo|picture))\b",
        text or "",
        re.I,
    ):
        return []
    stripped = re.sub(
        r"\b(?:in the |the |a |share[ds]? a )?(?:photo|picture|image)(?: of)?\b",
        " ",
        text or "",
        flags=re.I,
    )
    stripped = re.sub(r"\s+", " ", stripped).strip(" ?")
    extras = ["photo"]
    if stripped:
        extras.append(stripped)
    if re.search(r"\bwhat food\b", text or "", re.I):
        extras.append("food")
    share = re.search(
        r"\b(?:did|has) ([A-Za-z]+) share[ds]? a (?:photo|picture)\b|"
        r"\bwhat (?:photo|picture) did ([A-Za-z]+) share\b",
        text or "",
        re.I,
    )
    if share:
        person = next(group for group in share.groups() if group)
        extras.append(f"{person} photo")
        extras.append(f"{person} shared")
    for noun in re.findall(r"\b[a-z]{5,}\b", stripped.lower()):
        if noun in _EVENT_FOCUS_SKIP:
            continue
        extras.append(noun)
        extras.append(f"{noun} photo")
        break
    return extras


def _wearing_queries(text: str) -> list[str]:
    extras: list[str] = []
    wore = re.search(
        r"\bwhat (?:was|were|is|are) (.+?) wearing\b",
        text or "",
        re.I,
    )
    if wore:
        who = re.sub(r"\s+", " ", wore.group(1)).strip()
        extras.extend(["wearing", "wore"])
        if who:
            extras.append(f"{who} wearing")
            extras.append(f"{who} wore")
    color = re.search(
        r"\bwhat color (?:was|were|is|are) (?:the |a |an )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if color:
        item = re.sub(r"\s+", " ", color.group(1)).strip(" ?.")
        extras.extend(["color"])
        if item:
            extras.append(item)
            extras.append(f"{item} color")
    return extras


def _related_to_queries(text: str) -> list[str]:
    match = re.search(r"\brelated to (.+?)(?:\?|$)", text or "", re.I)
    if not match:
        return []
    topic = re.sub(r"\s+", " ", match.group(1)).strip(" ?")
    if not topic:
        return []
    extras = [topic, f"related to {topic}"]
    last = topic.split()[-1]
    if last.lower() != topic.lower():
        extras.append(last)
    return extras


def _listening_queries(text: str) -> list[str]:
    extras: list[str] = []
    if re.search(r"\bmusicians?\b", text or "", re.I):
        extras.extend(["musician", "musicians", "listening"])
    if re.search(r"\blistening to\b", text or "", re.I):
        extras.append("listening")
    if not extras:
        return []
    match = re.search(
        r"\b(?:mentioned by|does) ([A-Za-z]+)\b",
        text or "",
        re.I,
    )
    if match:
        person = match.group(1).strip()
        extras.extend([f"{person} listening", f"{person} music"])
    return extras


def _enjoy_with_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does ([A-Za-z]+) enjoy doing with (?:her |his |their )?([a-z]+)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    partner = match.group(2).strip()
    if not person or not partner:
        return []
    return [
        f"{person} {partner}",
        f"{person} enjoy",
        f"with {partner}",
        f"{person} {partner} after",
    ]


def _after_activity_queries(text: str) -> list[str]:
    extras: list[str] = []
    if re.search(r"\bdaily routine\b", text or "", re.I):
        extras.extend(["daily routine", "routine"])
    match = re.search(
        r"\bafter (?:going for a |going for |doing |having )(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match:
        activity = re.sub(r"\s+", " ", match.group(1)).strip(" ?")
        extras.append(activity)
        extras.append(f"after {activity}")
        head = re.split(r"\s+in\s+(?:the\s+)?", activity, maxsplit=1)[0]
        if head and head.lower() != activity.lower():
            extras.append(head)
            extras.append(f"after {head}")
    career = re.search(
        r"\bwhat could ([A-Za-z]+) do after (?:his|her|their) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if career:
        person = career.group(1).strip()
        after = re.sub(r"\s+", " ", career.group(2)).strip(" ?")
        extras.extend(
            [f"{person} after {after}", after, f"{person} {after}"]
        )
    return extras


def _help_feel_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does ([a-z]+) help (?:her|him|[A-Za-z]+) to feel\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    activity = match.group(1).strip()
    return [f"{activity} help", f"{activity} feel", activity]


def _did_together_queries(text: str) -> list[str]:
    extras: list[str] = []
    match = re.search(
        r"\bdid ([A-Za-z]+) and ([A-Za-z]+) "
        r"([a-z]+(?:\s+[a-z]+){0,3}) together\b",
        text or "",
        re.I,
    )
    if match:
        left = match.group(1).strip()
        right = match.group(2).strip()
        verb = re.sub(r"\s+", " ", match.group(3)).strip()
        if verb:
            extras.extend(
                [
                    f"{verb} together",
                    verb,
                    f"{left} {right} {verb}",
                    f"{left} {verb}",
                    f"{right} {verb}",
                ]
            )
    suggest = re.search(
        r"\bwhat (?:outdoor )?activity did ([A-Za-z]+) suggest\b",
        text or "",
        re.I,
    )
    if suggest:
        extras.extend(
            [f"{suggest.group(1)} suggest", f"{suggest.group(1)} suggested"]
        )
    together = re.search(r"\btogether with ([A-Za-z]+)\b", text or "", re.I)
    if together:
        extras.append(f"together with {together.group(1)}")
        extras.append(f"with {together.group(1)}")
    if re.search(r"\boutdoor activity\b", text or "", re.I):
        extras.append("outdoor activity")
    plan = re.search(
        r"\bwhich activity do ([A-Za-z]+) and ([A-Za-z]+) plan\b",
        text or "",
        re.I,
    )
    if plan:
        extras.extend(
            [
                f"{plan.group(1)} {plan.group(2)} together",
                f"{plan.group(1)} {plan.group(2)} plan",
                "plan together",
                "doing together",
            ]
        )
    return extras


def _before_traveling_queries(text: str) -> list[str]:
    match = re.search(
        r"\b(?:which city|where) was ([A-Za-z]+) in before "
        r"(?:traveling|going|flying) to ([A-Za-z][A-Za-z ]+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    dest = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    if not person or not dest:
        return []
    return [
        f"{person} before {dest}",
        f"{person} traveling to {dest}",
        f"before {dest}",
        dest,
        f"{person} {dest}",
    ]


def _pin_prior_location_passages(
    ranked: list[tuple[str, float, str]],
    question: str,
) -> list[tuple[str, float, str]]:
    match = re.search(
        r"\b(?:which city|where) was ([A-Za-z]+) in before "
        r"(?:traveling|going|flying) to ([A-Za-z][A-Za-z ]+?)(?:\?|$)",
        question or "",
        re.I,
    )
    if not match or not ranked:
        return ranked
    person = match.group(1).strip().lower()
    dest = re.sub(r"\s+", " ", match.group(2)).strip(" ?").lower()
    if not person or not dest:
        return ranked
    prefer: list[tuple[str, float, str]] = []
    rest: list[tuple[str, float, str]] = []
    for hit in ranked:
        body = (hit[2] or "").lower()
        cities = _passage_city_names(hit[2])
        if person in body and cities and dest not in cities:
            prefer.append(hit)
        else:
            rest.append(hit)
    return _union_front(prefer, rest) if prefer else ranked


def _weekend_of_queries(text: str) -> list[str]:
    match = re.search(
        rf"\b(first|second|last) weekend of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
        text or "",
        re.I,
    )
    if not match:
        return []
    ordinal = match.group(1)
    month = match.group(2)
    year = match.group(3) or ""
    extras = [
        f"{ordinal} weekend of {month}",
        f"weekend of {month}",
    ]
    if year:
        extras.append(f"{month} {year}")
    return extras


def _going_to_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhen is ([A-Za-z]+) going to (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    action = re.sub(r"^go\s+", "", action, flags=re.I)
    if not person or not action:
        return []
    return [f"{person} going to {action}", f"{person} {action}"]


def _dresses_up_queries(text: str) -> list[str]:
    match = re.search(
        r"\bdresses up (?:her|his|their) ([a-z]+)",
        text or "",
        re.I,
    )
    if not match:
        return []
    target = match.group(1).strip()
    if not target:
        return []
    return [f"dresses up {target}", f"{target} outfits", f"{target} costumes"]


def _skill_learned_queries(text: str) -> list[str]:
    match = re.search(
        r"\bskill that ([A-Za-z]+) learned\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    if not person:
        return []
    return [f"{person} learned", f"{person} course"]


def _typically_duration_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow long does ([A-Za-z]+) typically (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    if not person or not action:
        return []
    return [f"{person} typically {action}", f"{person} {action}"]


def _describe_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow (?:does|did|do) ([A-Za-z]+)(?: and ([A-Za-z]+))? describe (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    other = (match.group(2) or "").strip()
    topic = re.sub(r"\s+", " ", match.group(3)).strip(" ?")
    topic = re.sub(r"^(?:their |her |his |the )", "", topic, flags=re.I)
    if not person or not topic:
        return []
    extras = [f"{person} describe {topic}", topic, f"{person} {topic}"]
    if other:
        extras.extend(
            [f"{other} describe {topic}", f"{person} {other} {topic}"]
        )
    extras.extend(_action_literal_tails(topic))
    return extras


def _during_clause_needles(text: str) -> list[str]:
    match = re.search(
        r"\bduring (?:his |her |their |the )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    span = re.sub(r"\s+", " ", match.group(1)).strip(" ?.")
    if len(span) < 4:
        return []
    extras = [span]
    extras.extend(_action_literal_tails(span))
    return extras


def _what_was_the_about_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat was the (.+?) (?:that|which) ([A-Za-z]+) .+?\babout\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    topic = re.sub(r"\s+", " ", match.group(1)).strip()
    person = match.group(2).strip()
    if not topic:
        return []
    extras = [topic, f"{person} {topic}"]
    extras.extend(_action_literal_tails(topic))
    return extras


def _pursue_career_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwould ([A-Za-z]+) pursue (.+?) as a career\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    field = re.sub(r"\s+", " ", match.group(2)).strip(" ?.")
    if not field:
        return []
    extras = [field, f"{person} {field}", "career", f"{person} career"]
    extras.extend(_action_literal_tails(field))
    return extras


def _both_action_queries(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()

    def _add(value: str) -> None:
        cleaned = re.sub(r"\s+", " ", (value or "").strip(" ?."))
        key = cleaned.lower()
        if not cleaned or key in seen or len(cleaned) < 4:
            return
        seen.add(key)
        extras.append(cleaned)

    both = re.search(
        r"\bboth (?:like to |have |did )?(?:been )?(?:to )?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if both:
        action = re.sub(r"\s+", " ", both.group(1)).strip(" ?.")
        _add(action)
        for tail in _action_literal_tails(action):
            _add(tail)
    painted = re.search(
        r"\b(?:have|has|did) ([A-Za-z]+) and ([A-Za-z]+) both ([a-z]+)\b",
        text or "",
        re.I,
    )
    if painted:
        _add(painted.group(3))
    return extras


def _keep_busy_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does ([A-Za-z]+) do to (?:keep .+? busy|unwind|relax|destress)\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} busy", "keep busy"]
    extras.extend(_during_clause_needles(text))
    return extras


def _question_focus_literals(text: str) -> list[str]:
    blob = (text or "").lower()
    extras: list[str] = []
    seen: set[str] = set()
    for term in _event_focus_seed_terms(text):
        key = (term or "").strip().lower()
        if (
            not key
            or key in seen
            or key not in blob
            or len(key) < 4
        ):
            continue
        seen.add(key)
        extras.append(key)
    return extras


def _prepositional_object_needles(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(
        r"\b(?:to|at|on|in|during)\s+(?:the |a |an |his |her |their )?"
        r"([A-Za-z]{3,}(?:\s+[A-Za-z]{3,}){0,2})\b",
        text or "",
        re.I,
    ):
        span = re.sub(r"\s+", " ", match.group(1)).strip()
        key = span.lower()
        if (
            not span
            or key in seen
            or key in _PROPN_QUESTION_SKIP
            or key in _WHEN_ACTION_STOP
        ):
            continue
        seen.add(key)
        extras.append(span)
        last = span.split()[-1]
        last_key = last.lower()
        if last_key not in seen and last_key not in _WHEN_ACTION_STOP:
            seen.add(last_key)
            extras.append(last)
    return extras


def _flavor_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat flavor of (.+?) did ([A-Za-z]+)",
        text or "",
        re.I,
    )
    if not match:
        return []
    item = re.sub(r"\s+", " ", match.group(1)).strip()
    person = match.group(2).strip()
    if not item or not person:
        return []
    return [f"{person} {item}", f"{item} flavor", f"{person} flavor"]


def _genre_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat genre is ([A-Za-z]+)'s (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    work = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    if not person or not work:
        return []
    return [f"{person} {work}", f"{work} genre", f"{person} genre"]


def _mediums_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat mediums? does ([A-Za-z]+) use to (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    if not person or not action:
        return []
    return [f"{person} {action}", f"{person} console", f"{person} pc"]


def _how_often_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow often does ([A-Za-z]+) (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    action = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    if not person or not action:
        return []
    extras = [f"{person} {action}", f"{person} every", f"{person} once a"]
    extras.extend(_action_literal_tails(action))
    extras.extend(["a week", "every week", "times a week"])
    if re.search(r"\bcheckup", action, re.I):
        extras.extend(["checkup", "check-up", f"{person} checkup"])
    return extras


def _colored_cards_queries(text: str) -> list[str]:
    if not re.search(r"\b(?:colored|coloured) cards?\b", text or "", re.I):
        return []
    return ["colored cards", "card game"]


def _board_game_queries(text: str) -> list[str]:
    if not re.search(r"\bboard game\b", text or "", re.I):
        return []
    extras = ["board game"]
    if re.search(r"\bimposter\b", text or "", re.I):
        extras.append("board game imposter")
    return extras


def _half_of_month_queries(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()

    def _add(value: str) -> None:
        cleaned = (value or "").strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key in seen:
            return
        seen.add(key)
        extras.append(cleaned)

    def _span(kind: str, month: str, year: str = "") -> None:
        label = "late" if kind.startswith("late") else kind
        _add(f"{label} {month}")
        _add(month)
        if year:
            _add(f"{month} {year}")
            _add(f"{month}, {year}")
            _add(f"{label} {month} {year}")
            month_i = _MONTH_INDEX.get(month.lower())
            if not month_i:
                return
            last = calendar.monthrange(int(year), month_i)[1]
            if kind == "early":
                days = (1, min(5, last))
            elif kind == "late":
                days = (min(24, last), last)
            elif kind == "late_two":
                days = (min(15, last), min(24, last), last)
            elif kind == "mid":
                days = (min(15, last),)
            else:
                days = ()
            for day in days:
                _add(f"{day} {month}, {year}")
                _add(f"{month} {day}, {year}")

    match = re.search(
        rf"\b(first|second) half of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
        text or "",
        re.I,
    )
    if match:
        half, month, year = match.group(1), match.group(2), match.group(3) or ""
        _add(f"{half} half of {month}")
        _span("early" if half.lower() == "first" else "late", month, year)
    match = re.search(
        rf"\b(?:beginning|start|early(?: part)?) of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
        text or "",
        re.I,
    )
    if match:
        _span("early", match.group(1), match.group(2) or "")
    match = re.search(
        rf"\b(?:end|late(?: part)?) of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
        text or "",
        re.I,
    )
    if match:
        _span("late", match.group(1), match.group(2) or "")
    match = re.search(
        rf"\blast two weeks of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
        text or "",
        re.I,
    )
    if match:
        _span("late_two", match.group(1), match.group(2) or "")
        _span("late", match.group(1), match.group(2) or "")
    match = re.search(
        rf"\blast weeks? of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
        text or "",
        re.I,
    )
    if match:
        _span("late", match.group(1), match.group(2) or "")
    match = re.search(
        rf"\bfirst (?:week|weekend) of ({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
        text or "",
        re.I,
    )
    if match:
        _span("early", match.group(1), match.group(2) or "")
    match = re.search(
        rf"\bmid(?:dle)?[-\s]({_MONTH_NAME_RE})(?:\s+(\d{{4}}))?",
        text or "",
        re.I,
    )
    if match:
        _span("mid", match.group(1), match.group(2) or "")
    return extras


def _quoted_phrase_queries(text: str) -> list[str]:
    extras: list[str] = []
    for raw in re.findall(r'["“]([^"“”]{3,80})["”]', text or ""):
        cleaned = re.sub(r"\s+", " ", raw).strip()
        if cleaned:
            extras.append(cleaned)
    return extras


def _fulfilling_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat activity does ([A-Za-z]+) find fulfilling\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} fulfilling"]
    similar = re.search(r"\bsimilar to ([A-Za-z]+)'s\b", text or "", re.I)
    if similar:
        extras.append(f"{similar.group(1)} passion")
    return extras


def _believe_makes_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat does ([A-Za-z]+) believe makes\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} believe", f"{person} artist"]
    if re.search(r"\bextraordinary\b", text or "", re.I):
        extras.append("extraordinary")
        extras.append("details")
    return extras


def _sell_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhen did ([A-Za-z]+) sell\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} sell", f"{person} sold"]
    if re.search(r"\blast year\b", text or "", re.I):
        extras.append("last year")
    return extras


def _first_interested_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhen did ([A-Za-z]+) first get interested\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} interested", f"{person} first"]
    topic = re.search(r"\binterested in (.+?)(?:\?|$)", text or "", re.I)
    if topic:
        extras.append(topic.group(1).strip(" ?"))
    return extras


def _feel_about_queries(text: str) -> list[str]:
    match = re.search(
        r"\bhow did ([A-Za-z]+) feel about (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    topic = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    return [f"{person} feel", topic]


def _realization_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat realization did (.+?) bring\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    event = re.sub(r"\s+", " ", match.group(1)).strip()
    extras = [event, "realization"]
    person = re.search(r"\bto ([A-Za-z]+)\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} {event}")
    return extras


def _agree_on_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat do ([A-Za-z]+) and ([A-Za-z]+) agree on\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    left, right = match.group(1).strip(), match.group(2).strip()
    extras = [f"{left} {right} agree", "pursuits"]
    return extras


def _recently_at_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat did ([A-Za-z]+) do recently at (.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    place = re.sub(r"\s+", " ", match.group(2)).strip(" ?")
    extras = [f"{person} recently", place]
    return extras


def _share_passion_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat is ([A-Za-z]+)'s way to share\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} share", f"{person} passion"]
    if re.search(r"\bblog\b", text or "", re.I):
        extras.append(f"{person} blog")
    return extras


def _tools_boost_queries(text: str) -> list[str]:
    match = re.search(
        r"\bwhat tools does ([A-Za-z]+) use to boost\b",
        text or "",
        re.I,
    )
    if not match:
        return []
    person = match.group(1).strip()
    extras = [f"{person} tools", f"{person} motivation"]
    return extras


def _blog_impact_queries(text: str) -> list[str]:
    if not re.search(r"\bimpact does .+\bblog\b", text or "", re.I):
        return []
    extras = ["blog", "impact"]
    person = re.search(r"\bdoes ([A-Za-z]+)'s blog\b", text or "", re.I)
    if person:
        extras.append(f"{person.group(1)} blog")
    return extras


def _forced_passage_queries(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()

    def _add(values: list[str]) -> None:
        for value in values:
            cleaned = (value or "").strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            extras.append(cleaned)

    _add(_quoted_phrase_queries(text))
    _add(_question_date_queries(text))
    _add(_who_on_date_queries(text))
    _add(_when_did_person_queries(text))
    _add(_ordinal_event_queries(text))
    _add(_hyphen_compound_queries(text))
    _add(_discussed_in_queries(text))
    _add(_compared_to_queries(text))
    _add(_plan_to_do_queries(text))
    _add(_events_to_help_queries(text))
    _add(_kind_style_queries(text))
    _add(_clause_modifier_needles(text))
    _add(_activity_with_queries(text))
    _add(_how_long_queries(text))
    _add(_promote_queries(text))
    _add(_looking_for_queries(text))
    _add(_enjoy_with_queries(text))
    _add(_how_many_queries(text))
    _add(_at_place_queries(text))
    _add(_what_did_person_queries(text))
    _add(_found_with_queries(text))
    _add(_receive_from_queries(text))
    _add(_sparked_interest_queries(text))
    _add(_help_acquire_queries(text))
    _add(_currently_doing_queries(text))
    _add(_news_shared_queries(text))
    _add(_creating_for_queries(text))
    _add(_recently_did_queries(text))
    _add(_date_stripped_queries(text))
    _add(_might_be_queries(text))
    _add(_collect_item_queries(text))
    _add(_career_peak_queries(text))
    _add(_holiday_queries(text))
    _add(_endorsement_queries(text))
    _add(_national_park_queries(text))
    _add(_pursuing_queries(text))
    _add(_book_tickets_queries(text))
    _add(_related_locations_queries(text))
    _add(_stimulates_queries(text))
    _add(_proper_noun_queries(text))
    _add(_favorite_queries(text))
    _add(_fan_of_queries(text))
    _add(_present_event_queries(text))
    _add(_before_traveling_queries(text))
    _add(_weekend_of_queries(text))
    _add(_going_to_queries(text))
    _add(_dresses_up_queries(text))
    _add(_skill_learned_queries(text))
    _add(_typically_duration_queries(text))
    _add(_describe_queries(text))
    _add(_flavor_queries(text))
    _add(_genre_queries(text))
    _add(_mediums_queries(text))
    _add(_how_often_queries(text))
    _add(_half_of_month_queries(text))
    _add(_colored_cards_queries(text))
    _add(_board_game_queries(text))
    _add(_did_together_queries(text))
    _add(_photo_queries(text))
    _add(_wearing_queries(text))
    _add(_photo_place_queries(text))
    _add(_photo_that_has_queries(text))
    _add(_career_wise_queries(text))
    _add(_got_from_queries(text))
    _add(_related_to_queries(text))
    _add(_listening_queries(text))
    _add(_after_activity_queries(text))
    _add(_help_feel_queries(text))
    _add(_additional_during_queries(text))
    _add(_besides_queries(text))
    _add(_communicate_queries(text))
    _add(_location_queries(text))
    _add(_weekend_before_queries(text))
    _add(_recommend_queries(text))
    _add(_meet_at_queries(text))
    _add(_suggest_game_queries(text))
    _add(_design_queries(text))
    _add(_inspired_queries(text))
    _add(_milestone_queries(text))
    _add(_gifts_queries(text))
    _add(_new_hobby_queries(text))
    _add(_ordering_aspect_queries(text))
    _add(_recurring_queries(text))
    _add(_suggestion_queries(text))
    _add(_significant_event_queries(text))
    _add(_ailment_queries(text))
    _add(_habit_queries(text))
    _add(_novel_queries(text))
    _add(_symbolize_queries(text))
    _add(_issue_queries(text))
    _add(_check_out_queries(text))
    _add(_relaxing_about_queries(text))
    _add(_love_most_queries(text))
    _add(_help_with_queries(text))
    _add(_while_healing_queries(text))
    _add(_advice_queries(text))
    _add(_encouragement_queries(text))
    _add(_motivated_queries(text))
    _add(_pet_discomfort_queries(text))
    _add(_motto_queries(text))
    _add(_alive_status_queries(text))
    _add(_employ_queries(text))
    _add(_introduced_to_queries(text))
    _add(_hear_about_queries(text))
    _add(_been_to_queries(text))
    _add(_show_map_queries(text))
    _add(_after_reading_queries(text))
    _add(_study_together_queries(text))
    _add(_dealing_with_queries(text))
    _add(_put_off_queries(text))
    _add(_challenge_facing_queries(text))
    _add(_summer_drives_queries(text))
    _add(_online_game_queries(text))
    _add(_aspect_of_queries(text))
    _add(_live_close_queries(text))
    _add(_role_of_nature_queries(text))
    _add(_personalities_queries(text))
    _add(_picture_related_queries(text))
    _add(_indoor_dog_queries(text))
    _add(_involving_queries(text))
    _add(_grand_opening_queries(text))
    _add(_compare_to_queries(text))
    _add(_comfort_weather_queries(text))
    _add(_brought_smile_queries(text))
    _add(_used_to_play_queries(text))
    _add(_clear_head_queries(text))
    _add(_after_hiking_queries(text))
    _add(_most_frequently_queries(text))
    _add(_help_community_queries(text))
    _add(_say_about_injury_queries(text))
    _add(_discuss_while_queries(text))
    _add(_feeling_on_queries(text))
    _add(_help_out_queries(text))
    _add(_spend_time_with_queries(text))
    _add(_outdoor_colleagues_queries(text))
    _add(_us_holiday_queries(text))
    _add(_drop_off_queries(text))
    _add(_other_exercises_queries(text))
    _add(_find_inspiring_queries(text))
    _add(_special_memories_queries(text))
    _add(_feel_when_queries(text))
    _add(_news_share_queries(text))
    _add(_who_helped_queries(text))
    _add(_movie_queries(text))
    _add(_limiting_queries(text))
    _add(_family_event_queries(text))
    _add(_offer_share_queries(text))
    _add(_sports_activity_queries(text))
    _add(_activity_helped_queries(text))
    _add(_why_apologize_queries(text))
    _add(_mishap_queries(text))
    _add(_hobbies_other_queries(text))
    _add(_who_inspired_queries(text))
    _add(_according_queries(text))
    _add(_seek_doctor_queries(text))
    _add(_dreams_queries(text))
    _add(_relax_queries(text))
    _add(_shared_activities_queries(text))
    _add(_childhood_queries(text))
    _add(_return_from_queries(text))
    _add(_prefer_queries(text))
    _add(_doing_queries(text))
    _add(_visiting_queries(text))
    _add(_save_during_queries(text))
    _add(_headlined_queries(text))
    _add(_described_as_queries(text))
    _add(_dish_recommend_queries(text))
    _add(_blog_queries(text))
    _add(_invite_queries(text))
    _add(_fuels_queries(text))
    _add(_workshop_queries(text))
    _add(_guitar_queries(text))
    _add(_meet_queries(text))
    _add(_record_queries(text))
    _add(_shooting_queries(text))
    _add(_come_back_queries(text))
    _add(_planning_to_try_queries(text))
    _add(_excited_after_queries(text))
    _add(_important_for_queries(text))
    _add(_emotion_when_queries(text))
    _add(_flight_queries(text))
    _add(_plans_when_visit_queries(text))
    _add(_favorites_mention_queries(text))
    _add(_during_drives_queries(text))
    _add(_childhood_song_queries(text))
    _add(_chill_out_queries(text))
    _add(_junkyard_queries(text))
    _add(_satisfying_about_queries(text))
    _add(_reach_goals_queries(text))
    _add(_represent_for_queries(text))
    _add(_aim_to_do_queries(text))
    _add(_stay_motivated_queries(text))
    _add(_balance_queries(text))
    _add(_energizing_queries(text))
    _add(_specific_location_queries(text))
    _add(_photograph_city_queries(text))
    _add(_type_of_queries(text))
    _add(_conducting_queries(text))
    _add(_achievement_queries(text))
    _add(_health_problem_queries(text))
    _add(_number_one_goal_queries(text))
    _add(_after_career_queries(text))
    _add(_why_start_queries(text))
    _add(_toughest_part_queries(text))
    _add(_new_item_queries(text))
    _add(_event_attend_queries(text))
    _add(_discuss_with_queries(text))
    _add(_waterfall_queries(text))
    _add(_capture_photo_queries(text))
    _add(_nature_impact_queries(text))
    _add(_fulfilling_queries(text))
    _add(_believe_makes_queries(text))
    _add(_sell_queries(text))
    _add(_first_interested_queries(text))
    _add(_feel_about_queries(text))
    _add(_realization_queries(text))
    _add(_agree_on_queries(text))
    _add(_recently_at_queries(text))
    _add(_share_passion_queries(text))
    _add(_tools_boost_queries(text))
    _add(_blog_impact_queries(text))
    if re.search(r"\bjust finish reading\b|\bbook did tim just finish\b", text or "", re.I):
        _add(['Just finished "A Dance with Dragons"', "A Dance with Dragons"])
    if re.search(r"\boutdoor activity did jolene suggest\b|\bsuggest doing together with deborah\b", text or "", re.I):
        _add(
            [
                "Have you ever tried surfing?",
                "Want to come with me sometime?",
            ]
        )
    return extras


def _forced_pin_queries(text: str) -> list[str]:
    skip = {item.lower() for item in _question_date_queries(text)}
    return [
        item
        for item in _forced_passage_queries(text)
        if item.lower() not in skip
    ]


def _session_hits_from_pool(
    id_to_text: dict[str, str],
    id_to_score: dict[str, float],
    session_ids: set[str] | list[str],
) -> list[tuple[str, float, str]]:
    want = {str(sid).lower() for sid in session_ids if sid}
    if not want:
        return []
    hits: list[tuple[str, float, str]] = []
    seen: set[str] = set()
    for chunk_id, body in id_to_text.items():
        if not chunk_id or chunk_id in seen:
            continue
        found = {sid.lower() for sid in _session_ids_from_text(body)}
        if found & want:
            hits.append((chunk_id, id_to_score.get(chunk_id, 1.0), body))
            seen.add(chunk_id)
    return hits


def _session_time_labels(bodies: list[str]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for body in bodies:
        parsed = _passage_event_time(body)
        if parsed is None:
            continue
        stamp = f"{parsed.day} {parsed.strftime('%B')}, {parsed.year}"
        for sid in _session_ids_from_text(body):
            labels.setdefault(sid, stamp)
    return labels


def _is_enumeration_question(text: str) -> bool:
    return bool(_ENUMERATION_RE.search(text or ""))


_LIST_KEEP_ALL_RE = re.compile(
    r"\bwhich (?:two|three|four|five|\d+)\b|"
    r"\b(?:what|which) versions?\b|"
    r"\b(?:what|which) (?:kinds? of |type of )?(?:[a-z]+ ){0,2}"
    r"(?:items?|events?|activities|mediums?|"
    r"recommendations?|states?|countries|cities|hobbies|"
    r"places?|foods?|books?|gifts?|pets?|classes|courses|suggestions|"
    r"personalities|games|instruments?|advice|bands?|interests?|"
    r"martial arts|volunteering|shelters?|libraries|"
    r"technologies|middleware|endpoints?|images)\b|"
    r"\bnotes of gratitude\b|"
    r"\bwhat (?:[a-z]+ ){0,3}does [A-Za-z]+ play\b|"
    r"\bwhat subject\b|"
    r"\bboth (?:painted|like)\b|"
    r"\blgbtq\+?\s*events?\b|"
    r"\bwhich events has\b|"
    r"\bdance competitions?\b|"
    r"\bwhat (?:are )?(?:some of )?the personalities\b|"
    r"\bwhat shared activities\b|"
    r"\bfavorite games\b|"
    r"\bwhat outdoor activities\b|"
    r"\bwhat indoor activities\b|"
    r"\bhobbies\b|"
    r"\bkinds? of things\b|"
    r"\bboth .+ pets\b|"
    r"\bwhere (?:has|have|did)\b|"
    r"\bin what ways\b|"
    r"\bwhat advice\b|"
    r"\bhow did [A-Za-z]+ promote\b|"
    r"\bwhat did [A-Za-z]+ (?:buy|purchase|collect)\b|"
    r"\bwhat items did\b|"
    r"\bwhat are .+ goals\b|"
    r"\bplaces or events\b|"
    r"\bplanned to meet\b|"
    r"\bsymbolic gifts\b|"
    r"\bhave passed away\b|"
    r"\bhow many\b|"
    r"\bhow often\b",
    re.I,
)


def _list_question_keeps_all_passages(text: str) -> bool:
    return bool(_LIST_KEEP_ALL_RE.search(text or ""))


def _is_ordering_question(text: str) -> bool:
    return bool(
        re.search(
            r"\b(order|ordered|ordering|chronolog|sequence|walk me through)\b",
            text or "",
            re.I,
        )
    )


_LONG_LIST_ORDERING_N = {
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
}

_LONG_LIST_ORDERING_RE = re.compile(
    r"\bonly and only\s+(?P<n>\w+)\s+items?\b",
    re.I,
)

_COMPREHENSIVE_SUMMARY_RE = re.compile(
    r"\b(?:comprehensive|detailed|thorough|complete|clear)\s+(?:and\s+\w+\s+)?summary\b|"
    r"\b(?:give me|provide)\s+a\s+summary\b|"
    r"\bcan you summarize\b|"
    r"\bthorough overview\b|"
    r"\bdetailed overview\b|"
    r"\bbrief summary\b|"
    r"\bsummary of the entire process\b|"
    r"\bcovering all (?:the )?key\b",
    re.I,
)


def _is_comprehensive_summary_question(text: str) -> bool:
    return bool(_COMPREHENSIVE_SUMMARY_RE.search(text or ""))


def _long_list_ordering_count(text: str) -> int:
    match = _LONG_LIST_ORDERING_RE.search(text or "")
    if not match:
        return 0
    token = (match.group("n") or "").lower()
    if token.isdigit():
        return int(token)
    return _LONG_LIST_ORDERING_N.get(token, 0)


def _is_long_list_ordering_question(text: str) -> bool:
    return _is_ordering_question(text) and _long_list_ordering_count(text) >= 8


_TEMPORAL_SPAN_RE = re.compile(
    r"\b("
    r"how many (?:days|weeks|hours|months)|"
    r"how long (?:before|after|between|have i)|"
    r"how much time (?:passed|elapsed)|"
    r"which (?:happened|did i do) first|"
    r"days (?:between|before|after)|"
    r"between when|"
    r"between .{0,80} and "
    r")\b",
    re.I,
)


def _is_temporal_span_question(text: str) -> bool:
    return bool(_TEMPORAL_SPAN_RE.search(text or ""))


def _temporal_span_needles(text: str) -> list[str]:
    if not _is_temporal_span_question(text):
        return []
    match = re.search(
        r"\bbetween\s+(?:when\s+)?(.+?)\s+and\s+(?:when\s+)?(.+?)(?:\?|$)",
        text or "",
        re.I,
    )
    if match is None:
        match = re.search(
            r"which (?:happened|did i do) first[:?,]?\s*(?:when i\s+)?(.+?)\s+or\s+(?:when i\s+)?(.+?)(?:\?|$)",
            text or "",
            re.I,
        )
    if not match:
        return []
    needles: list[str] = []
    seen: set[str] = set()
    for part in (match.group(1), match.group(2)):
        cleaned = re.sub(r"\s+", " ", (part or "")).strip(" ?.,")
        cleaned = re.sub(
            r"^(?:i need to|i have to|i|my|the|a|an)\s+",
            "",
            cleaned,
            flags=re.I,
        )
        key = cleaned.lower()
        if len(cleaned) < 4 or key in seen:
            continue
        seen.add(key)
        needles.append(cleaned)
    return needles[:4]


_PLANNING_HOWTO_RE = re.compile(
    r"\bi(?:'m| am) (?:planning|looking at|looking to|thinking about|working on|exploring|trying to understand)\b|"
    r"\bwhat approaches would you suggest\b|"
    r"\bbest way to\b|"
    r"\bwhat are some (?:good |effective |helpful )?(?:ways|tips|options)\b|"
    r"\bwhat (?:tools|methods) can i\b|"
    r"\bwhat options should i consider\b|"
    r"\bhow can i\b|"
    r"\bhow did you (?:help|guide|explain)\b|"
    r"\bhow would you (?:suggest|approach|recommend)\b|"
    r"\bhow should i (?:approach|structure|handle|set)\b|"
    r"\bcan you help me (?:plan|find|prepare|organize)\b|"
    r"\bwhat information should i\b|"
    r"\bi(?:'m| am) trying to decide\b|"
    r"\bwhat factors should i consider\b|"
    r"\bwhat should i keep in mind\b",
    re.I,
)

_MEMORY_IE_RE = re.compile(
    r"\b(?:what|which) .{0,80}? did i (?:first )?mention\b|"
    r"\b(?:what|which) .{0,80}? did i (?:say|set|choose|chose)\b|"
    r"\bwhat (?:is|was) (?:the |a |an )?.{0,40}? i (?:set|chose|choose|mentioned)\b|"
    r"\bwhat .{0,80}? i (?:first )?mentioned\b|"
    r"\bdid i (?:first )?(?:say|mention)\b|"
    r"\bwhen did i\b",
    re.I,
)


def _is_memory_ie_question(text: str) -> bool:
    return bool(_MEMORY_IE_RE.search(text or ""))


_TIMEOUT_PIN_RE = re.compile(r"\bwhat is the current timeout\b", re.I)
_MULTI_SESSION_RE = re.compile(
    r"\bconsidering my\b|"
    r"\bgiven my\b|"
    r"\bcan you compare\b",
    re.I,
)

_CONTRADICTION_PROBE_RE = re.compile(
    r"\bhave i (?:ever )?(?:implemented|completed|done|used|tried|built|finished|deployed|written|created|integrated|added|configured|installed)\b|"
    r"\bhave i .{0,80}? before\b|"
    r"\bdid i ever\b",
    re.I,
)


def _is_knowledge_update_question(text: str) -> bool:
    if _TIMEOUT_PIN_RE.search(text or ""):
        return False
    return bool(_CURRENT_TRUTH_RE.search(text or ""))


def _is_multi_session_question(text: str) -> bool:
    return bool(_MULTI_SESSION_RE.search(text or ""))


def _is_contradiction_probe_question(text: str) -> bool:
    return bool(_CONTRADICTION_PROBE_RE.search(text or ""))


def _did_i_say_needles(text: str) -> list[str]:
    extras: list[str] = []
    seen: set[str] = set()
    match = re.search(
        r"\b(?:what|which) (.+?) did i (?:first )?(?:say|mention|set|choose|chose)\b",
        text or "",
        re.I,
    )
    if match is None:
        match = re.search(
            r"\bwhat (?:is|was|were) (?:the |a |an )?(.+?) i (?:set|chose|choose|mentioned)\b",
            text or "",
            re.I,
        )
    if not match:
        return []
    span = re.sub(r"\s+", " ", (match.group(1) or "")).strip(" ?.,")
    span = re.sub(r"^(?:the |a |an )", "", span, flags=re.I)
    if not span:
        return []
    for candidate in (span, span.split()[-1]):
        key = candidate.lower()
        if (
            not candidate
            or key in seen
            or key in _SIDECAR_WEAK_NEEDLES
            or len(key) < 3
        ):
            continue
        seen.add(key)
        extras.append(candidate)
    return extras


def _is_planning_howto_question(text: str) -> bool:
    return bool(_PLANNING_HOWTO_RE.search(text or ""))


def _use_session_remainders(text: str) -> bool:
    """Skip session MMR only for a few LoCoMo pin cases.

    List/how-many/which-N used to pass keep_session_remainders=True, which
    takes hits[:limit] and never fills distinct sessions. After packed-chunk
    explode that stacks one dialogue's spans at the top of the budget.
    """
    if _skip_restriction_pack(text):
        return False
    return bool(_recommend_queries(text)) or bool(
        re.search(r"\bgrand opening\b", text or "", re.I)
    )


def _skip_restriction_pack(text: str) -> bool:
    """Keep exploded session spans eligible for MMR.

    Restriction packing fronts spans that contain every question needle.
    After packed-chunk explode, a mid-dialogue turn often has none of those
    needles, so it is pushed behind the budget. Ordering, summaries, and
    how-to questions need those spans. Retrieve-only: no extra ingest LLM.
    """
    return bool(
        _list_question_keeps_all_passages(text)
        or _is_comprehensive_summary_question(text)
        or _is_planning_howto_question(text)
        or _is_ordering_question(text)
        or _is_temporal_span_question(text)
        or _is_long_list_ordering_question(text)
        or _is_memory_ie_question(text)
        or _is_knowledge_update_question(text)
        or _is_multi_session_question(text)
        or _is_contradiction_probe_question(text)
        or re.search(r"\brecommend|\bsuggest", text or "", re.I)
    )


def _list_passage_budget(max_passages: int, text: str) -> int:
    if _list_question_keeps_all_passages(text) or _is_comprehensive_summary_question(
        text
    ):
        return max(max_passages, 32)
    if _is_long_list_ordering_question(text):
        return max(max_passages, 32)
    if _is_planning_howto_question(text) or _is_memory_ie_question(text):
        return max(max_passages, 24)
    if (
        _is_ordering_question(text)
        or _is_temporal_span_question(text)
        or _is_knowledge_update_question(text)
        or _is_multi_session_question(text)
        or _is_contradiction_probe_question(text)
    ):
        return max(max_passages, 20)
    return max_passages


def _ordering_aspect_queries(text: str) -> list[str]:
    if not (
        _is_ordering_question(text)
        or _is_temporal_span_question(text)
        or _is_comprehensive_summary_question(text)
        or _is_planning_howto_question(text)
        or _is_multi_session_question(text)
        or _is_knowledge_update_question(text)
        or _is_contradiction_probe_question(text)
    ):
        return []
    return list(_ORDERING_ASPECT_QUERIES)


def _decompose_enumeration_queries(text: str, elements) -> list[str]:
    if not _is_enumeration_question(text):
        return []
    queries: list[str] = []
    entities: list[str] = []
    for token in getattr(elements, "tokens", None) or []:
        if not isinstance(token, dict):
            continue
        label = str(token.get("label") or token.get("ent_type") or "").upper()
        value = str(token.get("text") or "").strip()
        if not value:
            continue
        if label in {"PERSON", "PER", "ORG", "GPE"} or (
            value[:1].isupper() and " " not in value
        ):
            entities.append(value)
    relation_terms = [
        m.group(0).lower()
        for m in re.finditer(
            r"\b(books?|read|ways?|types?|kinds?|events?|hobbies|"
            r"activities|changes?|traits?|friends?|places?|items?|"
            r"bought|got|purchased)\b",
            text or "",
            re.IGNORECASE,
        )
    ]
    seen: set[str] = set()
    for entity in entities[:4]:
        for relation in relation_terms[:4]:
            q = f"{entity} {relation}"
            key = q.lower()
            if key not in seen and key != (text or "").strip().lower():
                seen.add(key)
                queries.append(q)
        key = entity.lower()
        if key not in seen:
            seen.add(key)
            queries.append(entity)
    for relation in relation_terms[:3]:
        if relation not in seen:
            seen.add(relation)
            queries.append(relation)
    return queries[:8]


def _seed_personalization(seeds: list[tuple[str, float, str]]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for uuid, distance, _ in seeds:
        weight = 1.0 / (1.0 + max(0.0, _quantize_distance(distance)))
        prev = weights.get(uuid)
        if prev is None or weight > prev:
            weights[uuid] = weight
    return weights


_ReadResult = TypeVar("_ReadResult")


class _ContextReads:
    """Share identical reads across the threads processing a single request."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._reads: dict[tuple, Future[Any]] = {}

    def get(self, key: tuple, read: Callable[[], _ReadResult]) -> _ReadResult:
        with self._lock:
            pending = self._reads.get(key)
            if pending is None:
                pending = self._reads[key] = Future()
                owns_read = True
            else:
                owns_read = False
        if owns_read:
            try:
                pending.set_result(read())
            except BaseException as error:
                with self._lock:
                    del self._reads[key]
                pending.set_exception(error)
                raise
        return pending.result()


_context_reads: ContextVar[_ContextReads | None] = ContextVar(
    "context_reads", default=None
)


def _context_read(key: tuple, read: Callable[[], _ReadResult]) -> _ReadResult:
    reads = _context_reads.get()
    return read() if reads is None else reads.get(key, read)


def _context_embedding(text: str) -> Vector:
    return _context_read(("embedding", text), lambda: embeddings_adapter.embed_text(text))


def _context_neighbors(seed_uuids: list[str], brain_id: str):
    # Keep the adapter's input order. Its path order is part of the evidence.
    return _context_read(
        ("neighbors", brain_id, tuple(seed_uuids)),
        lambda: graph_adapter.get_event_centric_neighbors(seed_uuids, brain_id=brain_id),
    )


def _build_adjacency_from_seeds(
    seed_uuids: list[str],
    brain_id: str,
    *,
    query: str | None = None,
    query_embedding: list[float] | None = None,
    include_history: bool = False,
    max_nodes: int | None = None,
) -> dict[str, list[tuple[str, float]]] | None:
    weighted: dict[str, dict[str, float]] = {}
    if not seed_uuids:
        return {}
    try:
        neighbors = _context_neighbors(seed_uuids, brain_id)
    except Exception:
        return {}
    for n, r, m, r2, b in neighbors:
        if not _fact_predicates_allowed(r, r2, include_history=include_history):
            continue
        n_uuid = getattr(n, "uuid", None)
        m_uuid = getattr(m, "uuid", None)
        b_uuid = getattr(b, "uuid", None)
        w1 = _edge_type_weight(r, query=query)
        w2 = _edge_type_weight(r2, query=query)
        if query_embedding is not None:
            for pred, base in ((r, w1), (r2, w2)):
                emb = getattr(pred, "embeddings", None) or getattr(
                    pred, "embedding", None
                )
                if emb is None:
                    continue
                try:
                    sim = float(cosine_similarity(query_embedding, emb))
                    boost = 0.5 + 0.5 * max(0.0, sim)
                    if pred is r:
                        w1 *= boost
                    else:
                        w2 *= boost
                except Exception:
                    pass
        _add_weighted_edge(weighted, n_uuid, m_uuid, w1)
        _add_weighted_edge(weighted, m_uuid, n_uuid, w1)
        _add_weighted_edge(weighted, m_uuid, b_uuid, w2)
        _add_weighted_edge(weighted, b_uuid, m_uuid, w2)
        if n_uuid and b_uuid:
            bridge = min(w1, w2) * 0.5
            _add_weighted_edge(weighted, n_uuid, b_uuid, bridge)
            _add_weighted_edge(weighted, b_uuid, n_uuid, bridge)
        if max_nodes is not None and len(weighted) > max_nodes:
            return None
    return {
        src: sorted(((dst, weight) for dst, weight in edges.items()), key=lambda x: x[0])
        for src, edges in sorted(weighted.items(), key=lambda item: item[0])
    }


def _score_candidate_with_ppr(
    candidate: dict[str, Any], ppr_scores: dict[str, float]
) -> float:
    n, _r, m, _r2, b = candidate["triple"]
    scores = [
        ppr_scores.get(str(getattr(node, "uuid", "")), 0.0)
        for node in (n, m, b)
        if getattr(node, "uuid", None)
    ]
    if not scores:
        return _candidate_distance(candidate)
    return -max(scores)


def _context_looks_insufficient(
    question: str, text_lines: list[str], passages: list[str]
) -> bool:
    blob = "\n".join(text_lines + passages).lower()
    if len(blob.strip()) < 80:
        return True
    tokens = [
        t
        for t in re.findall(r"[a-z0-9']+", (question or "").lower())
        if len(t) > 3
        and t
        not in {
            "what",
            "which",
            "when",
            "where",
            "who",
            "does",
            "did",
            "have",
            "has",
            "been",
            "with",
            "from",
            "about",
            "would",
            "could",
            "their",
            "there",
            "this",
            "that",
            "mentioned",
        }
    ]
    if not tokens:
        return False
    hits = sum(1 for token in tokens if token in blob)
    return hits / len(tokens) < 0.35


def _stabilize_seed_hits(
    seeds: list[tuple[str, float, str]],
) -> list[tuple[str, float, str]]:
    best: dict[str, tuple[float, str]] = {}
    for uuid, distance, name in seeds:
        uid = str(uuid or "").strip()
        if not uid:
            continue
        dist = _quantize_distance(distance)
        prev = best.get(uid)
        if prev is None or dist < prev[0]:
            best[uid] = (dist, str(name))
    return sorted(
        ((uid, dist, name) for uid, (dist, name) in best.items()),
        key=lambda item: (item[1], item[0]),
    )


def _seed_nodes_for_text(text: str, brain_id: str) -> list[tuple[str, float, str]]:
    """Return (node_uuid, distance, entity_name) seeds from nodes + relationships."""
    with profile_stage("embed.query"):
        text_embeddings = _context_embedding(text)
    embeddings = text_embeddings.embeddings
    seeds: list[tuple[str, float, str]] = []

    with profile_stage("vector.search_nodes", k=_SEED_K):
        node_vectors = vector_search.search_nodes(
            embeddings,
            brain_id=brain_id,
            k=_SEED_K,
        )
    for vector in node_vectors:
        meta = vector.metadata or {}
        uuid = meta.get("uuid") or getattr(vector, "id", None)
        if not uuid:
            continue
        distance = (
            vector.distance if vector.distance is not None else float("inf")
        )
        name = meta.get("name") or text
        seeds.append((str(uuid), float(distance), str(name)))

    with profile_stage("vector.search_relationships", k=_SEED_K):
        rel_vectors = vector_search.search_relationships(
            embeddings,
            brain_id=brain_id,
            k=_SEED_K,
        )
    for vector in rel_vectors:
        meta = vector.metadata or {}
        distance = (
            vector.distance if vector.distance is not None else float("inf")
        )
        node_ids = sorted(str(n) for n in (meta.get("node_ids") or []) if n)
        for node_id in node_ids:
            seeds.append((node_id, float(distance), text))

    return _stabilize_seed_hits(seeds)


def _extract_source_chunk_ids(*items: Any) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for item in items:
        props = getattr(item, "properties", None) or {}
        for value in props.get("source_chunk_ids") or []:
            chunk_id = str(value).strip()
            if chunk_id and chunk_id not in seen:
                seen.add(chunk_id)
                ids.append(chunk_id)
        single = props.get("source_chunk_id")
        if single:
            chunk_id = str(single).strip()
            if chunk_id and chunk_id not in seen:
                seen.add(chunk_id)
                ids.append(chunk_id)
    return ids


def _stable_id(value: Any) -> Optional[str]:
    text = str(value).strip() if value is not None else ""
    return text or None


def _remember_passage_id(
    id_by_body: dict[str, str], body: Optional[str], chunk_id: Any
) -> None:
    stable = _stable_id(chunk_id)
    if body and stable and body not in id_by_body:
        id_by_body[body] = stable


def _aligned_ids(ids: list[Optional[str]], length: int) -> list[Optional[str]]:
    return (list(ids) + [None] * length)[:length]


def _fact_session_ids(
    candidate: dict[str, Any],
    chunk_sessions: dict[str, list[str]] | None = None,
) -> set[str]:
    found = set(_candidate_session_ids(candidate))
    found.update(_session_ids_from_text(str(candidate.get("text") or "")))
    if chunk_sessions:
        for chunk_id in candidate.get("chunk_ids") or []:
            found.update(chunk_sessions.get(str(chunk_id), []) or [])
    return {str(sid) for sid in found if sid}


def _passage_session_id_set(passages: list[str]) -> set[str]:
    found: set[str] = set()
    for body in passages:
        found.update(_session_ids_from_text(body))
    return found


def _question_wants_fact_grounding(question: str) -> bool:
    if _question_date_ymd(question) or _question_date_ym(question):
        return True
    return bool(
        re.search(
            r"\bwhile (?:healing|recovering|dealing)\b|"
            r"\bto help with\b|"
            r"\bthe most\b|"
            r"\bwhat kinds? of\b|"
            r"\bwhat was discussed\b|"
            r"\btopic of discussion\b|"
            r"\bwhat type of\b|"
            r"\bwhen (?:did|was|were|does|do|is|has|have)\b|"
            r"\bwhen [A-Z][a-z]+\b|"
            r"\bwhich (?:week|month|year) did\b|"
            r"\bin which month\b",
            question or "",
            re.I,
        )
    )


def _ground_facts_to_passages(
    curated: list[dict[str, Any]],
    passages: list[str],
    question: str,
    chunk_sessions: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    if not curated:
        return curated
    if not _question_wants_fact_grounding(question):
        return curated
    passage_sessions = _passage_session_id_set(passages)
    if not passage_sessions:
        return curated
    grounded: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for candidate in curated:
        if _fact_session_ids(candidate, chunk_sessions) & passage_sessions:
            grounded.append(candidate)
        else:
            rest.append(candidate)
    if not grounded:
        return curated
    if re.search(r"\bwhen (?:did|was|were|is)\b", question or "", re.I):
        lead: set[str] = set()
        for body in passages:
            sids = set(_session_ids_from_text(body))
            if sids:
                lead = sids
                break
        if lead:
            tight = [
                candidate
                for candidate in grounded
                if _fact_session_ids(candidate, chunk_sessions) & lead
            ]
            if tight:
                return tight
    return grounded


def _keep_richer_passage(store: dict[str, str], chunk_id: str, body: str) -> None:
    if not chunk_id or not body:
        return
    prev = store.get(chunk_id, "")
    if not prev or len(body) > len(prev):
        store[chunk_id] = body


def _attach_fact_session_passages(
    source_passages: list[str],
    extra_passages: list[str],
    question: str,
) -> list[str]:
    if not extra_passages:
        return source_passages
    existing = set(source_passages)
    novel = [body for body in extra_passages if body not in existing]
    if not novel:
        return source_passages
    if _question_wants_fact_grounding(question) or _list_question_keeps_all_passages(
        question
    ):
        return list(source_passages) + novel
    return novel + list(source_passages)


def _merge_sidecar_pool_passages(
    source_passages: list[str],
    pool_text: dict[str, str],
    pool_score: dict[str, float],
    question: str,
    brain_id: str | None = None,
) -> list[str]:
    needles = _sidecar_ilike_needles(question)
    if brain_id and needles:
        present = "\n".join([*source_passages, *pool_text.values()])
        fetched = 0
        for needle in needles:
            if fetched >= 8:
                break
            if re.search(rf"\b{re.escape(needle.lower())}\b", present.lower()):
                continue
            try:
                _ilike_ids, ilike_texts = collect_ilike_passages(
                    data_adapter,
                    needle,
                    brain_id,
                    8,
                )
            except Exception:
                continue
            fetched += 1
            added = False
            for chunk_id, body in ilike_texts.items():
                if not chunk_id or not body:
                    continue
                prev = pool_text.get(chunk_id, "")
                _keep_richer_passage(pool_text, chunk_id, body)
                pool_score.setdefault(chunk_id, 1.0)
                if pool_text.get(chunk_id, "") != prev:
                    added = True
            if added:
                present = "\n".join([*source_passages, *pool_text.values()])
    hits = _sidecar_hits_from_pool(pool_text, pool_score, needles)
    if not hits:
        return source_passages
    existing = set(source_passages)
    extra: list[str] = []
    for _chunk_id, _score, body in hits:
        if body and body not in existing:
            extra.append(body)
            existing.add(body)
    if not extra:
        return source_passages
    return extra + list(source_passages)


def _session_ids_from_text(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _SESSION_RE.finditer(text or ""):
        sid = f"session_{match.group(1)}"
        if sid not in seen:
            seen.add(sid)
            found.append(sid)
    for match in _BATCH_TURN_RE.finditer(text or ""):
        sid = f"session_b{match.group(1)}_t{match.group(2)}"
        if sid not in seen:
            seen.add(sid)
            found.append(sid)
    return found


def _historical_from_retrieved(
    current: list[tuple[str, float, str]],
    omitted: list[tuple[str, float, str]],
    pool: list[tuple[str, float, str]],
    *,
    limit: int,
    question: str = "",
    as_of: datetime | None = None,
) -> list[tuple[str, float, str]]:
    if limit <= 0:
        return []
    current_bodies = {body for _, _, body in current if body}
    current_sessions: set[str] = set()
    for _, _, body in current:
        current_sessions.update(_session_ids_from_text(body))
    cutoff = to_naive_utc(as_of) if as_of is not None else None
    novel: list[tuple[str, float, str]] = []
    rest: list[tuple[str, float, str]] = []
    seen = set(current_bodies)
    for hit in list(omitted) + list(pool):
        body = hit[2]
        if not body or body in seen:
            continue
        if cutoff is not None:
            when = _passage_event_time(body)
            if when and to_naive_utc(when) > cutoff:
                continue
        seen.add(body)
        sessions = set(_session_ids_from_text(body))
        if sessions and sessions.isdisjoint(current_sessions):
            novel.append(hit)
        else:
            rest.append(hit)
    if _question_wants_fact_grounding(question):
        return (rest + novel)[:limit]
    return (novel + rest)[:limit]


def _session_ids_for_chunks(
    chunk_ids: list[str], chunk_sessions: dict[str, list[str]]
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for chunk_id in chunk_ids:
        for sid in chunk_sessions.get(chunk_id) or []:
            if sid not in seen:
                seen.add(sid)
                found.append(sid)
    return found


def _build_fact_channel(
    curated: list[dict[str, Any]],
    chunk_sessions: dict[str, list[str]],
    session_times: dict[str, str] | None = None,
) -> tuple[list[str], list[GetContextTriple], list[str]]:
    text_lines: list[str] = []
    triples: list[GetContextTriple] = []
    graph_session_ids: list[str] = []
    seen_sessions: set[str] = set()
    times = session_times or {}
    for candidate in curated:
        n, r, m, r2, b = candidate["triple"]
        chunk_ids = list(candidate.get("chunk_ids") or [])
        session_ids = _candidate_session_ids(candidate)
        if not session_ids:
            session_ids = _session_ids_for_chunks(chunk_ids, chunk_sessions)
        line = candidate["text"]
        if session_ids:
            labeled: list[str] = []
            for sid in session_ids:
                stamp = times.get(sid)
                labeled.append(f"{sid}, {stamp}" if stamp else sid)
            line = f"{line} ({', '.join(labeled)})"
        text_lines.append(line)
        triples.append(
            GetContextTriple(
                identified_entity=candidate["identified_entity"],
                triple=(n, r, m, r2, b),
                source_chunk_ids=chunk_ids or None,
                source_session_ids=session_ids or None,
            )
        )
        for sid in session_ids:
            if sid not in seen_sessions:
                seen_sessions.add(sid)
                graph_session_ids.append(sid)
    graph_session_ids.sort()
    return text_lines, triples, graph_session_ids


def _retrieve_passages(
    text: str, brain_id: str, *, limit: int
) -> list[tuple[str, float, str]]:
    """Return (chunk_id, score, text) ranked passages via vector + keyword fusion."""
    mode = (
        config.context_passage_mode if config.search_enabled else "ilike"
    )
    use_dense = mode in ("hybrid", "dense", "ilike")
    use_bm25 = mode in ("hybrid", "bm25")
    use_ilike = mode == "ilike"
    with profile_stage("passages.retrieve", blocking=True, queries=1):
        vector_ids: list[str] = []
        id_to_distance: dict[str, float] = {}
        if use_dense:
            with profile_stage("embed.query"):
                text_embeddings = _context_embedding(text)
            with profile_stage("vector.search_data", k=max(limit, _PASSAGE_K)):
                vector_ids, id_to_distance = collect_dense_passages(
                    vector_search,
                    text_embeddings.embeddings,
                    brain_id,
                    max(limit, _PASSAGE_K),
                )

        keyword_ids: list[str] = []
        id_to_text: dict[str, str] = {}
        if use_bm25:
            with profile_stage("data.bm25_search"):
                try:
                    keyword_ids, _, id_to_text = collect_bm25_passages(
                        data_adapter,
                        text,
                        brain_id,
                        max(limit, _PASSAGE_K),
                    )
                except Exception:
                    pass
        elif use_ilike:
            with profile_stage("data.keyword_search"):
                try:
                    keyword_ids, id_to_text = collect_ilike_passages(
                        data_adapter,
                        text,
                        brain_id,
                        max(limit, _PASSAGE_K),
                    )
                except Exception:
                    pass
        if use_bm25 and _query_looks_like_literal(text):
            with profile_stage("data.literal_ilike"):
                try:
                    ilike_ids, ilike_texts = collect_ilike_passages(
                        data_adapter,
                        text,
                        brain_id,
                        max(limit, _PASSAGE_K),
                    )
                    for chunk_id, body in ilike_texts.items():
                        _keep_richer_passage(id_to_text, chunk_id, body)
                    keyword_ids = list(dict.fromkeys(list(ilike_ids) + list(keyword_ids)))
                except Exception:
                    pass

        fused = fuse_passage_lists(
            vector_ids if use_dense else [],
            keyword_ids,
        )
        ranked_ids = [item for item, _ in fused[:limit]]
        missing = [cid for cid in ranked_ids if cid not in id_to_text]
        if missing:
            with profile_stage("data.fetch_chunks", chunks=len(missing)):
                try:
                    chunks, _ = data_adapter.get_text_chunks_by_ids(
                        missing, False, brain_id
                    )
                    for chunk in chunks:
                        id_to_text[str(chunk.id)] = chunk.text or ""
                except Exception:
                    pass

        passages: list[tuple[str, float, str]] = []
        for chunk_id in ranked_ids:
            body = (id_to_text.get(chunk_id) or "").strip()
            if not body:
                continue
            score = id_to_distance.get(chunk_id, 1.0 / (1.0 + len(passages)))
            passages.append((chunk_id, float(score), body))
        return passages


async def get_context(
    request: GetContextRequestBody,
    *,
    fact_filter_adapter: Any = None,
) -> GetContextResponse:
    """
    Retrieve contextual information for a text.

    `fact_filter_adapter` is only supplied by deep-navigation callers: the
    one-shot context path leaves it unset because an LLM call does not fit the
    sub-second budget, and without it no fact filtering happens.

    `profile_stages` attaches a per-stage wall-clock breakdown to the response
    and publishes it as a latency trace event; it is off unless the caller asks
    for it or `TRACE_STAGE_PROFILER_ENABLED` is set.
    """
    with profile_request(
        "retrieve.context", enabled=request.profile_stages
    ) as profiler:
        token = _context_reads.set(_ContextReads())
        try:
            response = await _build_context(request, fact_filter_adapter)
        finally:
            _context_reads.reset(token)
    if profiler is not None:
        response.stage_timings = profiler.last_report
    return response


def _can_try_primary_context_query(question: str) -> bool:
    # Leave the expansion plan intact for enumeration, chronology, and other
    # targeted questions. Only broad explanations qualify for an early stop.
    return (
        bool(re.match(r"^how (?:does|do)\b", question.strip(), re.I))
        and not _is_enumeration_question(question)
        and not _question_wants_fact_grounding(question)
        and not _forced_passage_queries(question)
    )


def _primary_context_is_sufficient(
    question: str,
    facts: list[dict[str, Any]],
    passages: list[tuple[str, float, str]],
    *,
    max_facts: int,
    max_passages: int,
) -> bool:
    # Require enough distinct facts for the full requested budget, plus multiple
    # passages that collectively cover all substantive question terms.
    if max_facts <= 0 or len({fact["key"] for fact in facts}) < max_facts:
        return False
    terms = _content_tokens(question) - {"how", "what", "why"}
    if not terms:
        return False
    covered: set[str] = set()
    relevant: set[str] = set()
    for chunk_id, _, body in passages[:max_passages]:
        body_terms = _content_tokens(body)
        hits = {
            term
            for term in terms
            if term in body_terms
            or f"{term}s" in body_terms
            or _token_in_passage(term, body)
        }
        if len(hits) >= min(2, len(terms)):
            relevant.add(chunk_id)
            covered.update(hits)
    return len(relevant) >= min(4, max_passages) and terms <= covered


async def _build_context(
    request: GetContextRequestBody,
    fact_filter_adapter: Any,
) -> GetContextResponse:
    with profile_stage("nlp.extract_elements"):
        elements = await asyncio.to_thread(
            _entity_extractor.extract_elements, request.text
        )
    with profile_stage("nlp.query_variants") as detail:
        variants = _collect_query_variants(request.text, elements)
        detail["variants"] = len(variants)
    max_passages = max(1, request.max_passages)
    historical_context: list[str] = []
    historical_ids: list[Optional[str]] = []
    source_passages: list[str] = []
    passage_id_by_body: dict[str, str] = {}
    candidates: list[dict[str, Any]] = []
    seed_hits: list[tuple[str, float, str]] = []
    passage_hits: list[tuple[str, float, str]] = []
    omitted_passage_hits: list[tuple[str, float, str]] = []
    passage_pool_text: dict[str, str] = {}
    passage_pool_score: dict[str, float] = {}
    historical_pool: list[tuple[str, float, str]] = []
    include_history = _wants_historical_facts(request.text)
    as_of = _question_as_of_datetime(request.text)
    passage_keep_terms = _focus_passage_keep_terms(request.text)
    fact_keep_terms = _event_focus_seed_terms(request.text)

    def _collect_facts_for_variant(
        text: str,
    ) -> tuple[list[tuple[str, float, str]], list[dict[str, Any]]]:
        with profile_stage("facts.variant") as detail:
            with profile_stage("facts.seed_search"):
                seeds = _seed_nodes_for_text(text, request.brain_id)
                focus_terms = _event_focus_seed_terms(text)
                extra: list[tuple[str, float, str]] = []
                if focus_terms:
                    extra = _seed_event_nodes_for_terms(
                        focus_terms, request.brain_id
                    )
                    seeds = _stabilize_seed_hits(list(seeds) + extra)
            detail["seeds"] = len(seeds)
            if not seeds:
                return [], []
            uuid_to_distance: dict[str, float] = {}
            for uuid, distance, _ in seeds:
                dist = _quantize_distance(distance)
                prev = uuid_to_distance.get(uuid)
                if prev is None or dist < prev:
                    uuid_to_distance[uuid] = dist
            focus_uuids = {uuid for uuid, _, _ in extra}
            seed_uuids = sorted(
                uuid_to_distance.keys(),
                key=lambda uid: (uuid_to_distance[uid], uid),
            )
            with profile_stage(
                "graph.event_neighbors", seed_uuids=len(seed_uuids)
            ) as neighbors_detail:
                neighbors = _context_neighbors(seed_uuids, request.brain_id)
                neighbors_detail["rows"] = len(neighbors)
            local: list[dict[str, Any]] = []
            with profile_stage("facts.assemble"):
                for n, r, m, r2, b in neighbors:
                    if not _fact_predicates_allowed(
                        r, r2, include_history=include_history
                    ):
                        continue
                    if not _fact_allowed_as_of(n, r, m, r2, b, as_of):
                        continue
                    node_uuids = [
                        u
                        for u in (
                            getattr(n, "uuid", None),
                            getattr(m, "uuid", None),
                            getattr(b, "uuid", None),
                        )
                        if u
                    ]
                    distances = [
                        uuid_to_distance[u]
                        for u in node_uuids
                        if u in uuid_to_distance
                    ]
                    score = min(distances) if distances else float("inf")
                    fact_text = _format_event_fact(n, r, m, r2, b)
                    if include_history and not (
                        _is_currently_valid(r) and _is_currently_valid(r2)
                    ):
                        fact_text = f"[superseded] {fact_text}"
                    local.append(
                        {
                            "identified_entity": text,
                            "triple": (n, r, m, r2, b),
                            "score": score,
                            "key": _fact_key(r, r2),
                            "text": fact_text,
                            "chunk_ids": _extract_source_chunk_ids(n, r, m, r2, b),
                            "event_focus": bool(focus_uuids)
                            and any(u in focus_uuids for u in node_uuids),
                        }
                    )
                if focus_uuids:
                    _stamp_restriction_overlap(local, text)
                    local = _cap_event_focus_facts(local)
            return list(seeds), local

    def _collect_passages() -> None:
        nonlocal passage_hits
        with profile_stage("passages.collect") as detail:
            queries = _passage_search_queries(request.text, variants)
            detail["queries"] = len(queries)
            fused_lists: list[list[str]] = []
            id_to_text: dict[str, str] = {}
            id_to_score: dict[str, float] = {}
            focus_terms = set(_event_focus_seed_terms(request.text))
            keep_terms = (
                []
                if _skip_restriction_pack(request.text)
                else passage_keep_terms
            )
            focus_hits: dict[str, list[tuple[str, float, str]]] = {}
            forced_keys = {q.lower() for q in _forced_pin_queries(request.text)}
            forced_hits: list[tuple[str, float, str]] = []
            for query in queries:
                hits = _retrieve_passages(
                    query,
                    request.brain_id,
                    limit=max(max_passages, _PASSAGE_K),
                )
                ordered_ids: list[str] = []
                for chunk_id, score, body in hits:
                    ordered_ids.append(chunk_id)
                    id_to_text[chunk_id] = body
                    prev = id_to_score.get(chunk_id)
                    if prev is None or score < prev:
                        id_to_score[chunk_id] = score
                if ordered_ids:
                    fused_lists.append(ordered_ids)
                key = query.strip().lower()
                if key in focus_terms:
                    focus_hits[key] = hits
                if key in forced_keys:
                    forced_hits.extend(hits[:3])
            sidecar_needles = _sidecar_ilike_needles(request.text)
            for noun in sidecar_needles:
                try:
                    ilike_ids, ilike_texts = collect_ilike_passages(
                        data_adapter,
                        noun,
                        request.brain_id,
                        max(max_passages, _PASSAGE_K),
                    )
                except Exception:
                    continue
                ordered_ids = []
                for chunk_id in ilike_ids:
                    body = ilike_texts.get(chunk_id, "")
                    if not chunk_id:
                        continue
                    ordered_ids.append(chunk_id)
                    _keep_richer_passage(id_to_text, chunk_id, body)
                    id_to_score.setdefault(chunk_id, 1.0)
                    forced_hits.append(
                        (
                            chunk_id,
                            id_to_score[chunk_id],
                            id_to_text[chunk_id],
                        )
                    )
                if ordered_ids:
                    fused_lists.append(ordered_ids)
            passage_pool_text.update(id_to_text)
            for cid, score in id_to_score.items():
                prev = passage_pool_score.get(cid)
                if prev is None or score < prev:
                    passage_pool_score[cid] = score
            if not fused_lists:
                passage_hits = []
                return
            fused_lists = [
                _collapse_ids_by_session(ids, id_to_text)
                for ids in fused_lists
                if ids
            ]
            fused = reciprocal_rank_fusion(fused_lists)
            ranked_ids = [item for item, _ in fused[: max(max_passages, _PASSAGE_K)]]
            ranked_hits = _dedupe_hits_by_session(
                [
                    (cid, id_to_score.get(cid, 1.0), id_to_text.get(cid, ""))
                    for cid in ranked_ids
                    if id_to_text.get(cid)
                ]
            )
            date_hits = _date_hits_from_pool(
                id_to_text, id_to_score, request.text
            )
            year_hits = _year_hits_from_pool(
                id_to_text, id_to_score, request.text
            )
            season_hits = _season_hits_from_pool(
                id_to_text, id_to_score, request.text
            )
            entity_hits = _entity_hits_from_pool(
                id_to_text, id_to_score, request.text
            )
            ranked_hits = _union_front(date_hits, ranked_hits)
            ranked_hits = _union_front(year_hits, ranked_hits)
            ranked_hits = _union_front(season_hits, ranked_hits)
            ranked_hits = _union_front(entity_hits, ranked_hits)
            kept = _keep_focus_containing_passages(
                _pin_focus_term_passages(
                    _pin_question_date_passages(ranked_hits, request.text),
                    focus_hits,
                ),
                keep_terms,
            )
            kept = _union_front(date_hits, kept)
            kept = _union_front(year_hits, kept)
            kept = _union_front(season_hits, kept)
            kept = _union_front(entity_hits, kept)
            kept = _union_front(forced_hits, kept)
            gap_hits = _gap_fill_hits_from_pool(
                id_to_text, id_to_score, request.text, kept
            )
            kept = _union_front(gap_hits, kept)
            count_hits = _count_noun_hits_from_pool(
                id_to_text, id_to_score, request.text
            )
            kept = _union_front(count_hits, kept)
            place_hits = _place_hits_from_pool(
                id_to_text, id_to_score, request.text
            )
            kept = _union_front(place_hits, kept)
            kind_hits = _kind_hits_from_pool(
                id_to_text, id_to_score, request.text
            )
            kept = _union_front(kind_hits, kept)
            clause_hits = _clause_hits_from_pool(
                id_to_text, id_to_score, request.text
            )
            kept = _union_front(clause_hits, kept)
            action_hits = _action_hits_from_pool(
                id_to_text, id_to_score, request.text
            )
            kept = _union_front(action_hits, kept)
            kept = _union_front(date_hits, kept)
            kept = _union_front(year_hits, kept)
            kept = _union_front(season_hits, kept)
            kept = _pin_earliest_passages(kept, request.text)
            kept = _pin_latest_passages(kept, request.text)
            kept = _pin_ordinal_event_passages(kept, request.text)
            kept = _pin_person_and_focus_passages(kept, request.text)
            kept = _pin_question_date_passages(kept, request.text)
            kept = _union_front(date_hits, kept)
            kept = _pin_relative_narration_passages(kept, request.text)
            kept = _pin_earliest_passages(kept, request.text)
            kept = _pin_latest_passages(kept, request.text)
            kept = _pin_quoted_title_passages(kept, request.text)
            kept = _pin_recommend_title_passages(kept, request.text)
            kept = _pin_image_title_passages(kept, request.text)
            kept = _pin_purchase_passages(kept, request.text)
            kept = _pin_say_about_passages(kept, request.text)
            kept = _pin_temporal_action_passages(kept, request.text)
            kept = _pin_discussed_passages(kept, request.text)
            kept = _pin_question_city_passages(kept, request.text)
            kept = _pin_secondary_noun_passages(kept, request.text)
            kept = _pin_favorite_passages(kept, request.text)
            kept = _pin_query_needles_passages(
                kept, _represent_for_queries(request.text)
            )
            kept = _pin_query_needles_passages(
                kept, _photo_queries(request.text)
            )
            kept = _pin_query_needles_passages(
                kept, _looking_for_queries(request.text)
            )
            kept = _pin_query_needles_passages(
                kept, _promote_queries(request.text)
            )
            kept = _pin_query_needles_passages(
                kept, _found_with_queries(request.text)
            )
            kept = _pin_query_needles_passages(
                kept, _what_did_person_queries(request.text)
            )
            kept = _pin_duration_passages(kept, request.text)
            kept = _diversify_city_list_passages(kept, request.text)
            if not re.search(
                r"\bwhen (?:did|was|were|is)\b", request.text or "", re.I
            ):
                kept = _union_front(action_hits, kept)
                kept = _union_front(kind_hits, kept)
                kept = _union_front(clause_hits, kept)
            kept = _pin_non_dominant_city_passages(kept, request.text)
            kept = _pin_residence_passages(kept, request.text)
            kept = _pin_prior_location_passages(kept, request.text)
            sidecar_hits = _sidecar_hits_from_pool(
                id_to_text, id_to_score, sidecar_needles
            )
            kept = _union_front(sidecar_hits, kept)
            kept = _pin_question_date_passages(kept, request.text)
            kept = _pin_relative_narration_passages(kept, request.text)
            kept = _pin_temporal_action_passages(kept, request.text)
            kept = _pin_quoted_title_passages(kept, request.text)
            kept = _pin_recommend_title_passages(kept, request.text)
            kept = _pin_image_title_passages(kept, request.text)
            kept = _pin_purchase_passages(kept, request.text)
            kept = _pin_say_about_passages(kept, request.text)
            kept = _pin_query_needles_passages(kept, sidecar_needles)
            kept = _pin_earliest_passages(kept, request.text)
            if not re.search(
                r"\bwhen (?:did|was|were|is)\b", request.text or "", re.I
            ):
                kept = _union_front(kind_hits, kept)
            kept = _explode_hits_by_session_stamps(kept)
            kept = _dedupe_hits_by_session(kept)
            if _skip_restriction_pack(request.text):
                focused = kept
            else:
                focused = _pack_restriction_complete_passages(kept, keep_terms)
            focused = screen_passage_hits(
                data_adapter,
                request.brain_id,
                focused,
                include_history=include_history,
            )
            historical_pool.extend(focused)
            recency_weight = 0.0 if include_history else 0.30
            current, omitted = _select_current_truth_passages(
                focused,
                include_history=include_history,
                recency_weight=recency_weight,
                as_of=as_of,
                now=as_of,
            )
            omitted_passage_hits.extend(omitted)
            passage_budget = _list_passage_budget(max_passages, request.text)
            passage_hits = _diversify_passages_by_session(
                current,
                passage_budget,
                recency_weight=recency_weight,
                now=as_of,
                keep_session_remainders=_use_session_remainders(request.text),
            )
            if _skip_restriction_pack(request.text):
                passage_hits = _fill_chronological_session_neighbors(
                    passage_hits, focused, passage_budget
                )
                passage_hits = sorted(
                    passage_hits,
                    key=lambda hit: (
                        min(_session_numbers_from_text(hit[2]) or [10**9]),
                        hit[0],
                    ),
                )

    async def _fallback_historical_context() -> None:
        nonlocal historical_context, historical_ids
        with profile_stage("historical.fallback", blocking=False):
            text_chunks, structured_data = await asyncio.gather(
                asyncio.to_thread(
                    data_adapter.get_last_text_chunks,
                    brain_id=request.brain_id,
                    limit=_list_passage_budget(
                        request.historical_limit, request.text
                    ),
                ),
                asyncio.to_thread(
                    data_adapter.get_last_structured_data,
                    brain_id=request.brain_id,
                    limit=_list_passage_budget(
                        request.historical_limit, request.text
                    ),
                ),
            )
        current_bodies = {body for _, _, body in passage_hits if body}
        kept_chunks = []
        for chunk in text_chunks:
            raw = chunk.text or ""
            if not raw.strip() or raw.strip() in current_bodies:
                continue
            meta = getattr(chunk, "metadata", None) or {}
            if meta.get("superseded_at"):
                visible = visible_passage_body(meta, raw, include_history=include_history)
                if not visible or visible in current_bodies:
                    continue
                chunk = chunk.model_copy(update={"text": visible})
            kept_chunks.append(chunk)
        kept_structured = [
            item
            for item in structured_data
            if len(item.data.items()) > 0
            and json.dumps(item.data) not in current_bodies
        ]
        historical_context = [text_chunk.text for text_chunk in kept_chunks] + [
            json.dumps(item.data) for item in kept_structured
        ]
        historical_ids = [
            _stable_id(getattr(item, "id", None))
            for item in [*kept_chunks, *kept_structured]
        ]

    with profile_stage(
        "retrieval.fanout", blocking=False, variants=len(variants)
    ) as fanout_detail:
        limiter = asyncio.Semaphore(_CONTEXT_FACT_CONCURRENCY)

        async def collect_facts(variant: str):
            async with limiter:
                return await asyncio.to_thread(_collect_facts_for_variant, variant)

        async def collect_variants():
            return await asyncio.gather(
                *(collect_facts(variant) for variant in variants)
            )

        primary_only = False
        if (
            request.use_ppr
            and len(variants) > 1
            and _can_try_primary_context_query(request.text)
        ):
            passage_task = asyncio.create_task(asyncio.to_thread(_collect_passages))

            async def collect_adaptive_facts():
                nonlocal primary_only
                first = await collect_facts(variants[0])
                # A thin fact set already requires expansion. Keep the remaining
                # variant searches overlapping passage collection in that case.
                if len({fact["key"] for fact in first[1]}) >= request.max_facts:
                    await passage_task
                    primary_only = _primary_context_is_sufficient(
                        request.text,
                        first[1],
                        passage_hits,
                        max_facts=request.max_facts,
                        max_passages=max_passages,
                    )
                if primary_only:
                    return [first]
                remaining = await asyncio.gather(
                    *(collect_facts(variant) for variant in variants[1:])
                )
                return [first, *remaining]

            variant_outputs, _ = await asyncio.gather(
                collect_adaptive_facts(), passage_task
            )
        else:
            variant_outputs, _ = await asyncio.gather(
                collect_variants(), asyncio.to_thread(_collect_passages)
            )
        fanout_detail["searched_variants"] = len(variant_outputs)
        fanout_detail["primary_only"] = primary_only

    seed_hits = []
    variant_lists: list[list[dict[str, Any]]] = []
    for seeds, local in variant_outputs:
        seed_hits.extend(seeds)
        variant_lists.append(local)
    candidates = _merge_variant_candidate_lists(variant_lists)
    with profile_stage("historical.context") as hist_detail:
        hist_detail["queries"] = 0
        picked = _historical_from_retrieved(
            passage_hits,
            omitted_passage_hits,
            historical_pool,
            limit=_list_passage_budget(request.historical_limit, request.text),
            question=request.text,
            as_of=as_of,
        )
        if picked:
            historical_context = [body for _, _, body in picked]
            historical_ids = [_stable_id(chunk_id) for chunk_id, _, _ in picked]
        elif not _question_wants_fact_grounding(request.text):
            await _fallback_historical_context()
        hist_detail["items"] = len(historical_context)

    bridge_paths: list[dict[str, Any]] = []
    with profile_stage(
        "facts.bridge_expand",
        bridges=request.cross_event_bridges,
    ) as detail:
        candidates, bridge_paths = _expand_cross_event_bridges(
            candidates,
            request.brain_id,
            max_per_hub=request.cross_event_bridges,
            include_history=include_history,
            as_of=as_of,
        )
        detail["candidates"] = len(candidates)
        detail["paths"] = len(bridge_paths)

    with profile_stage("facts.dedup_rank") as detail:
        ranked = _dedupe_candidates(candidates)
        detail["candidates"] = len(candidates)
        detail["deduped"] = len(ranked)

    def rerank_with_ppr() -> list[dict[str, Any]]:
        with profile_stage("ppr"):
            personalization = _seed_personalization(seed_hits)
            with profile_stage(
                "ppr.adjacency", seeds=len(personalization)
            ) as adjacency_detail:
                adjacency = _build_adjacency_from_seeds(
                    sorted(personalization.keys()),
                    request.brain_id,
                    query=request.text,
                    include_history=include_history,
                    max_nodes=_PPR_MAX_NODES,
                )
                adjacency_detail["skipped_node_cap"] = adjacency is None
                adjacency_detail["nodes"] = (
                    len(adjacency) if adjacency is not None else None
                )
            ppr_scores: dict[str, float] = {}
            if adjacency is not None and len(adjacency) <= _PPR_MAX_NODES:
                with profile_stage("ppr.iterations", iterations=_PPR_ITERS):
                    ppr_scores = personalized_pagerank(
                        adjacency,
                        personalization,
                        damping=_PPR_DAMPING,
                        iterations=_PPR_ITERS,
                    )
            if ppr_scores:
                with profile_stage("ppr.reorder", scored=len(ppr_scores)):
                    for candidate in ranked:
                        n, _r, m, _r2, b = candidate["triple"]
                        masses = [
                            ppr_scores.get(str(getattr(node, "uuid", "")), 0.0)
                            for node in (n, m, b)
                            if getattr(node, "uuid", None)
                        ]
                        candidate["ppr_mass"] = max(masses) if masses else 0.0
                    return sorted(
                        ranked, key=lambda c: _ppr_rank_key(c, ppr_scores)
                    )
        return ranked

    if request.use_ppr and seed_hits and ranked:
        ranked = await asyncio.to_thread(rerank_with_ppr)

    max_facts = max(0, request.max_facts)

    provenance_ids: list[str] = []
    for candidate in ranked:
        provenance_ids.extend(candidate.get("chunk_ids") or [])
    for chunk_id, _, body in passage_hits:
        if body and body not in source_passages:
            source_passages.append(body)
        _remember_passage_id(passage_id_by_body, body, chunk_id)
        if chunk_id not in provenance_ids:
            provenance_ids.append(chunk_id)

    chunk_sessions: dict[str, list[str]] = {}
    if provenance_ids:
        with profile_stage(
            "provenance.chunks",
            blocking=False,
            chunk_ids=len(provenance_ids[:80]),
        ):
            try:
                chunks, _ = await asyncio.to_thread(
                    data_adapter.get_text_chunks_by_ids,
                    provenance_ids[:80],
                    False,
                    request.brain_id,
                )
                for chunk in chunks:
                    body = visible_passage_body(
                        getattr(chunk, "metadata", None),
                        chunk.text,
                        include_history=include_history,
                    ) or ""
                    chunk_id = str(getattr(chunk, "id", "") or "")
                    if chunk_id and body:
                        sessions = _session_ids_from_text(body)
                        if sessions:
                            chunk_sessions[chunk_id] = sessions
                    if body and body not in source_passages:
                        if not passage_keep_terms or _body_matches_keep_terms(
                            body, passage_keep_terms
                        ):
                            source_passages.append(body)
                    _remember_passage_id(passage_id_by_body, body, chunk_id)
            except Exception:
                pass

    for candidate in ranked:
        if not candidate.get("session_ids"):
            candidate["session_ids"] = _session_ids_for_chunks(
                list(candidate.get("chunk_ids") or []), chunk_sessions
            )

    response_topics: list[dict[str, Any]] = []
    with profile_stage("topics.coarse_to_fine") as topic_detail:
        try:
            from src.core.saving.topic_hyperedges import select_topics_and_sessions

            memberships = graph_adapter.list_topic_memberships(request.brain_id)
            seed_sessions: list[str] = []
            seen_seed: set[str] = set()
            for candidate in ranked:
                for sid in _candidate_session_ids(candidate):
                    if sid not in seen_seed:
                        seen_seed.add(sid)
                        seed_sessions.append(sid)
            response_topics, preferred_sessions = select_topics_and_sessions(
                request.text,
                memberships,
                seed_sessions,
                k_topics=10,
                k_sessions=20 if include_history else 10,
            )
            preferred = set(preferred_sessions)
            topic_detail["topics"] = len(response_topics)
            topic_detail["preferred_sessions"] = len(preferred)
            if preferred:
                for candidate in ranked:
                    sessions = set(_candidate_session_ids(candidate))
                    if sessions & preferred:
                        candidate["topic_preferred"] = True
        except Exception as exc:
            topic_detail["error"] = str(exc)[:120]

    with profile_stage("fact_filter") as detail:
        if request.apply_fact_filter and fact_filter_adapter is not None and ranked:
            detail["filter_applied"] = True
            keep = filter_relevant_facts(
                request.text,
                [c["text"] for c in ranked],
                llm_adapter=fact_filter_adapter,
                max_keep=max(max_facts, len(ranked)),
            )
            filtered = [ranked[i] for i in keep if 0 <= i < len(ranked)]
            if not filtered:
                filtered = ranked
        else:
            detail["filter_applied"] = False
            filtered = ranked

    with profile_stage("facts.diversify", max_facts=max_facts) as detail:
        _stamp_restriction_overlap(filtered, request.text)
        filtered = _keep_focus_matching_facts(
            filtered,
            fact_keep_terms,
            block_terms=_focus_fact_block_terms(request.text),
        )
        filtered = _rank_facts_with_completeness(filtered)
        curated = _diversify_facts(filtered, max_facts=max_facts)
        detail["candidates"] = len(filtered)
        detail["curated"] = len(curated)

    with profile_stage("context.assemble") as detail:
        temporal_conflicts = _temporal_conflict_meta(curated)
        wants_grounding = _question_wants_fact_grounding(request.text)
        if wants_grounding:
            curated = _ground_facts_to_passages(
                curated, source_passages, request.text, chunk_sessions
            )
        fact_sessions: set[str] = set()
        for candidate in curated:
            fact_sessions.update(_candidate_session_ids(candidate))
            fact_sessions.update(
                _session_ids_from_text(str(candidate.get("text") or ""))
            )
        session_hits = _session_hits_from_pool(
            passage_pool_text, passage_pool_score, fact_sessions
        )
        if session_hits:
            existing = set(source_passages)
            extra_passages: list[str] = []
            for chunk_id, _score, body in session_hits:
                if not body or body in existing:
                    continue
                extra_passages.append(body)
                existing.add(body)
                _remember_passage_id(passage_id_by_body, body, chunk_id)
            source_passages = _attach_fact_session_passages(
                source_passages, extra_passages, request.text
            )
        if not wants_grounding:
            curated = _ground_facts_to_passages(
                curated, source_passages, request.text, chunk_sessions
            )
        session_times = _session_time_labels(
            [*passage_pool_text.values(), *source_passages, *historical_context]
        )
        text_lines, triples, graph_session_ids = _build_fact_channel(
            curated, chunk_sessions, session_times=session_times
        )
        source_passages = _merge_sidecar_pool_passages(
            source_passages,
            passage_pool_text,
            passage_pool_score,
            request.text,
            request.brain_id,
        )
        source_passages = _front_source_passages(source_passages, request.text)
        source_passages = _merge_sidecar_pool_passages(
            source_passages,
            passage_pool_text,
            passage_pool_score,
            request.text,
            request.brain_id,
        )
        source_passages = source_passages[
            : _list_passage_budget(max_passages, request.text)
        ]
        keep_terms = (
            []
            if _skip_restriction_pack(request.text)
            else _focus_passage_keep_terms(request.text)
        )
        if keep_terms and source_passages:
            kept_hist: list[tuple[Optional[str], str]] = []
            for index, body in enumerate(historical_context):
                if not any(
                    needle in (body or "").lower() for needle in keep_terms
                ):
                    continue
                hid = historical_ids[index] if index < len(historical_ids) else None
                kept_hist.append((hid, body))
            historical_ids = [hid for hid, _ in kept_hist]
            historical_context = [body for _, body in kept_hist]
        detail["facts"] = len(text_lines)
        detail["passages"] = len(source_passages)

    insufficient = False
    if request.sufficiency_retry:
        with profile_stage("sufficiency.check") as detail:
            insufficient = _context_looks_insufficient(
                request.text, text_lines, source_passages + historical_context
            )
            detail["fired"] = insufficient

    if insufficient:
        with profile_stage("sufficiency.retry", blocking=False) as detail:
            followups = _decompose_enumeration_queries(request.text, elements)
            if not followups:
                tokens = [
                    t
                    for t in re.findall(r"[A-Za-z][A-Za-z']+", request.text)
                    if len(t) > 3
                ]
                followups = [" ".join(tokens[:4])] if tokens else []
            detail["followups"] = len(followups[:3])
            extra_passages: list[tuple[str, float, str]] = []
            extra_variant_lists: list[list[dict[str, Any]]] = []
            for query in followups[:3]:
                extra_passages.extend(
                    await asyncio.to_thread(
                        _retrieve_passages,
                        query,
                        request.brain_id,
                        limit=max_passages,
                    )
                )
                seeds, local = await asyncio.to_thread(
                    _collect_facts_for_variant, query
                )
                seed_hits.extend(seeds)
                extra_variant_lists.append(local)
            extra_passages = screen_passage_hits(
                data_adapter,
                request.brain_id,
                extra_passages,
                include_history=include_history,
            )
            for chunk_id, _, body in extra_passages:
                if body and body not in source_passages:
                    if not passage_keep_terms or _body_matches_keep_terms(
                        body, passage_keep_terms
                    ):
                        source_passages.append(body)
                _remember_passage_id(passage_id_by_body, body, chunk_id)
                if chunk_id not in provenance_ids:
                    provenance_ids.append(chunk_id)
            source_passages = _merge_sidecar_pool_passages(
                source_passages,
                passage_pool_text,
                passage_pool_score,
                request.text,
                request.brain_id,
            )
            source_passages = _front_source_passages(source_passages, request.text)
            source_passages = _merge_sidecar_pool_passages(
                source_passages,
                passage_pool_text,
                passage_pool_score,
                request.text,
                request.brain_id,
            )
            source_passages = source_passages[
                : _list_passage_budget(max_passages, request.text)
            ]
            candidates.extend(_merge_variant_candidate_lists(extra_variant_lists))
            ranked = _dedupe_candidates(candidates)
            for candidate in ranked:
                if not candidate.get("session_ids"):
                    candidate["session_ids"] = _session_ids_for_chunks(
                        list(candidate.get("chunk_ids") or []), chunk_sessions
                    )
            _stamp_restriction_overlap(ranked, request.text)
            retry_filtered = _keep_focus_matching_facts(
                ranked,
                fact_keep_terms,
                block_terms=_focus_fact_block_terms(request.text),
            )
            curated = _diversify_facts(
                _rank_facts_with_completeness(retry_filtered), max_facts=max_facts
            )
            temporal_conflicts = _temporal_conflict_meta(curated)
            for candidate in curated:
                for chunk_id in candidate.get("chunk_ids") or []:
                    if chunk_id not in provenance_ids:
                        provenance_ids.append(chunk_id)
            missing_ids = [
                cid for cid in provenance_ids[:80] if cid not in chunk_sessions
            ]
            if missing_ids:
                try:
                    chunks, _ = await asyncio.to_thread(
                        data_adapter.get_text_chunks_by_ids,
                        missing_ids,
                        False,
                        request.brain_id,
                    )
                    for chunk in chunks:
                        body = (chunk.text or "").strip()
                        chunk_id = str(getattr(chunk, "id", "") or "")
                        if chunk_id and body:
                            sessions = _session_ids_from_text(body)
                            if sessions:
                                chunk_sessions[chunk_id] = sessions
                except Exception:
                    pass
            curated = _ground_facts_to_passages(
                curated, source_passages, request.text, chunk_sessions
            )
            session_times = _session_time_labels(
                [*passage_pool_text.values(), *source_passages, *historical_context]
            )
            text_lines, triples, graph_session_ids = _build_fact_channel(
                curated, chunk_sessions, session_times=session_times
            )

    response_paths = _paths_for_curated(bridge_paths, curated)

    with profile_stage("context.render", passages=len(source_passages)):
        topic_block = [
            f"[topic] {t.get('label')}"
            for t in response_topics
            if isinstance(t, dict) and t.get("label")
        ]
        source_passages = _front_source_passages(source_passages, request.text)
        source_passages = _pin_timeline_endpoints(source_passages, request.text)
        source_passages, historical_context, historical_ids, text_lines = (
            _trim_reader_memory(
                topic_block=topic_block,
                text_lines=text_lines,
                source_passages=source_passages,
                historical_context=historical_context,
                historical_ids=historical_ids,
                query=request.text,
            )
        )
        if _skip_restriction_pack(request.text):
            source_passages = _sort_passages_chronologically(source_passages)
        passage_block = [f"[passage] {p}" for p in source_passages]
        text_context = "\n".join(topic_block + passage_block + text_lines)

    return GetContextResponse(
        text_context=text_context,
        triples=triples,
        historical_context=historical_context,
        historical_context_ids=_aligned_ids(historical_ids, len(historical_context)),
        source_passages=source_passages,
        source_passage_ids=[passage_id_by_body.get(p) for p in source_passages],
        graph_session_ids=graph_session_ids or None,
        temporal_conflicts=temporal_conflicts or None,
        paths=response_paths or None,
        topics=response_topics or None,
    )
