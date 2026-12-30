from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from src.core.plugins.capability import (
    CapabilityClaims,
    CapabilityError,
    get_capability_service,
)
from src.core.plugins.gate import PluginNotEnabledError, plugin_gate
from src.core.plugins.sandbox import sandbox_registry
from src.core.plugins.storage import (
    PluginStorage,
    RateLimiter,
    RateLimitedError,
    StorageError,
    StorageLimitError,
)

plugin_broker_router = APIRouter(prefix="/plugin-broker", tags=["plugin-broker"])


def _detail(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def require_capability(scope: Optional[str]) -> Callable[..., CapabilityClaims]:
    def dependency(request: Request) -> CapabilityClaims:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(
                status_code=401,
                detail=_detail("CAPABILITY_MISSING", "A capability token is required."),
            )
        try:
            claims = get_capability_service().verify(token.strip())
        except CapabilityError as exc:
            raise HTTPException(status_code=401, detail=_detail(exc.code, str(exc)))
        except Exception:
            raise HTTPException(
                status_code=401,
                detail=_detail("CAPABILITY_INVALID", "Invalid capability token."),
            )
        if not claims.brain or not claims.plugin:
            raise HTTPException(
                status_code=401,
                detail=_detail("CAPABILITY_INVALID", "Capability token is missing brain or plugin."),
            )
        allowed = sandbox_registry.permissions_of(claims.plugin, claims.instance or None)
        if claims.instance and sandbox_registry.resolve(claims.plugin, claims.instance) is None:
            raise HTTPException(
                status_code=403,
                detail=_detail("SCOPE_NOT_GRANTED", "Capability token does not match a live plugin instance."),
            )
        if scope is not None and (scope not in claims.scopes or scope not in allowed):
            raise HTTPException(
                status_code=403,
                detail=_detail("SCOPE_NOT_GRANTED", f"Scope '{scope}' is not granted."),
            )
        try:
            plugin_gate.require(claims.brain, claims.plugin)
        except PluginNotEnabledError as exc:
            raise HTTPException(status_code=403, detail=exc.detail())
        request.state.capability = claims
        return claims

    return dependency


@plugin_broker_router.post("/data/brain")
def broker_get_brain(
    claims: CapabilityClaims = Depends(require_capability("data:read")),
) -> dict[str, Any]:
    from src.core.instances import data_adapter

    brain = data_adapter.get_brain(name_key=claims.brain)
    if brain is None:
        raise HTTPException(status_code=404, detail=_detail("BRAIN_NOT_FOUND", "Brain not found."))
    return {
        "id": str(brain.id),
        "name_key": brain.name_key,
        "ingest_node_policy": brain.ingest_node_policy,
    }


LLM_CALLS_PER_MINUTE = 20
SEARCH_CALLS_PER_MINUTE = 60
MAX_PROMPT_CHARS = 8000
MAX_LLM_TOKENS = 512
MAX_QUERY_CHARS = 1000
MAX_RESULTS = 20
MAX_SNIPPET_CHARS = 2000


class StoragePutBody(BaseModel):
    value: str = Field(max_length=65536)


class LlmBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    max_tokens: int = Field(default=256, ge=1, le=MAX_LLM_TOKENS)


class SearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    k: int = Field(default=10, ge=1, le=MAX_RESULTS)


_storage: Optional[PluginStorage] = None
_limiter: Optional[RateLimiter] = None


def _cache() -> Any:
    from src.core.instances import cache_adapter

    return cache_adapter


def get_storage() -> PluginStorage:
    global _storage
    if _storage is None:
        _storage = PluginStorage(_cache())
    return _storage


def get_limiter() -> RateLimiter:
    global _limiter
    if _limiter is None:
        _limiter = RateLimiter(_cache())
    return _limiter


def set_broker_backends(storage: Optional[PluginStorage], limiter: Optional[RateLimiter]) -> None:
    global _storage, _limiter
    _storage = storage
    _limiter = limiter


def _storage_error(exc: StorageError) -> HTTPException:
    status = 413 if isinstance(exc, StorageLimitError) else 422
    return HTTPException(status_code=status, detail=_detail(exc.code, str(exc)))


def _limit(claims: CapabilityClaims, bucket: str, limit: int) -> None:
    try:
        get_limiter().hit(claims.brain, claims.plugin, bucket, limit)
    except RateLimitedError as exc:
        raise HTTPException(status_code=429, detail=_detail(exc.code, str(exc)))


@plugin_broker_router.get("/storage")
def broker_storage_keys(
    claims: CapabilityClaims = Depends(require_capability("storage:own")),
) -> dict[str, Any]:
    return {"keys": get_storage().keys(claims.brain, claims.plugin)}


@plugin_broker_router.get("/storage/{key}")
def broker_storage_get(
    key: str,
    claims: CapabilityClaims = Depends(require_capability("storage:own")),
) -> dict[str, Any]:
    try:
        return {"value": get_storage().get(claims.brain, claims.plugin, key)}
    except StorageError as exc:
        raise _storage_error(exc)


@plugin_broker_router.put("/storage/{key}")
def broker_storage_put(
    key: str,
    body: StoragePutBody,
    claims: CapabilityClaims = Depends(require_capability("storage:own")),
) -> dict[str, Any]:
    try:
        get_storage().put(claims.brain, claims.plugin, key, body.value)
    except StorageError as exc:
        raise _storage_error(exc)
    return {"ok": True}


@plugin_broker_router.delete("/storage/{key}")
def broker_storage_delete(
    key: str,
    claims: CapabilityClaims = Depends(require_capability("storage:own")),
) -> dict[str, Any]:
    try:
        return {"deleted": get_storage().delete(claims.brain, claims.plugin, key)}
    except StorageError as exc:
        raise _storage_error(exc)


@plugin_broker_router.post("/llm/small")
def broker_llm_small(
    body: LlmBody,
    claims: CapabilityClaims = Depends(require_capability("llm:small")),
) -> dict[str, Any]:
    _limit(claims, "llm", LLM_CALLS_PER_MINUTE)
    from src.core.instances import llm_small_adapter

    try:
        text = llm_small_adapter.generate_text(body.prompt, body.max_tokens)
    except Exception:
        raise HTTPException(status_code=502, detail=_detail("LLM_FAILED", "The model call failed."))
    return {"text": str(text or "")[: MAX_LLM_TOKENS * 8]}


def _embed(query: str) -> list[float]:
    from src.core.instances import embeddings_adapter

    return list(embeddings_adapter.embed_text(query))


def _vector_search() -> Any:
    from src.core.instances import vector_store_adapter
    from src.utils.vector_search import VectorSearchFacade

    return VectorSearchFacade(vector_store_adapter)


@plugin_broker_router.post("/vector/passages")
def broker_vector_passages(
    body: SearchBody,
    claims: CapabilityClaims = Depends(require_capability("vector:read")),
) -> dict[str, Any]:
    _limit(claims, "search", SEARCH_CALLS_PER_MINUTE)
    from src.core.instances import data_adapter
    from src.core.search.hybrid import collect_dense_passages

    ids, distances = collect_dense_passages(_vector_search(), _embed(body.query), claims.brain, body.k)
    texts: dict[str, str] = {}
    if ids:
        chunks, _ = data_adapter.get_text_chunks_by_ids(ids, False, claims.brain)
        for chunk in chunks or []:
            texts[str(getattr(chunk, "id", ""))] = (getattr(chunk, "text", "") or "")[:MAX_SNIPPET_CHARS]
    return {
        "passages": [
            {"id": item, "distance": distances.get(item), "text": texts.get(item, "")} for item in ids
        ]
    }


@plugin_broker_router.post("/graph/entities")
def broker_graph_entities(
    body: SearchBody,
    claims: CapabilityClaims = Depends(require_capability("graph:read")),
) -> dict[str, Any]:
    _limit(claims, "search", SEARCH_CALLS_PER_MINUTE)
    from src.core.instances import graph_adapter
    from src.core.search.graph_channels import collect_entity_hits

    hits = collect_entity_hits(
        query=body.query,
        brain_id=claims.brain,
        k=body.k,
        graph=graph_adapter,
        vector_search=_vector_search(),
        query_vector=_embed(body.query),
    )
    return {
        "entities": [
            {
                "id": hit.id,
                "score": hit.score,
                "snippet": (hit.snippet or "")[:MAX_SNIPPET_CHARS],
                "labels": list(hit.labels or []),
            }
            for hit in hits
        ]
    }
