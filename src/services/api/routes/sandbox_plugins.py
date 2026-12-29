from fastapi import APIRouter, HTTPException, Request, Response

from src.core.plugins.gate import PluginNotEnabledError, plugin_gate
from src.core.plugins.sandbox import (
    SandboxError,
    get_dispatcher,
    is_safe_route_path,
    sandbox_registry,
)

sandbox_plugins_router = APIRouter(prefix="/plugins", tags=["plugins"])

MAX_BODY_BYTES = 1_048_576
PASSTHROUGH_RESPONSE_HEADERS = ("content-type",)


@sandbox_plugins_router.api_route(
    "/{plugin}/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
async def sandbox_plugin_route(plugin: str, path: str, request: Request) -> Response:
    import asyncio

    entry = sandbox_registry.get(plugin)
    if entry is None or not entry.has_routes or not is_safe_route_path(path):
        raise HTTPException(status_code=404, detail="Not found.")
    brain_id = getattr(request.state, "brain_id", None)
    if not brain_id:
        raise HTTPException(status_code=400, detail="Brain ID is required.")
    try:
        plugin_gate.require(brain_id, plugin)
    except PluginNotEnabledError as exc:
        raise HTTPException(status_code=403, detail=exc.detail())
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Request too large.")
    try:
        upstream = await asyncio.to_thread(
            get_dispatcher().forward_route,
            plugin,
            brain_id,
            request.method,
            path,
            dict(request.query_params),
            body,
            request.headers.get("content-type"),
        )
    except SandboxError:
        raise HTTPException(status_code=503, detail="Plugin temporarily unavailable.")
    headers = {
        key: value
        for key, value in upstream.headers.items()
        if key.lower() in PASSTHROUGH_RESPONSE_HEADERS
    }
    return Response(content=upstream.content, status_code=upstream.status_code, headers=headers)
