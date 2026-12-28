"""Separate stateless MCP surface for managed keys. Never registers plugin tools."""

import asyncio
from contextvars import ContextVar
from typing import Any

import httpx
from mcp.server import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from src.services.managed_keys import (
    BRAIN,
    TASK,
    AccessError,
    authorize,
    host_origin,
    scoped_token,
)

_session: ContextVar[tuple[str, frozenset[str]]] = ContextVar("managed_mcp_session")
TOOLS = {
    "list_brains": None,
    "search_semantically": "retrieve",
    "traverse_graph": "retrieve",
    "retrieve_context": "retrieve",
    "ingest_text": "ingest",
    "ingest_json": "ingest",
    "get_task_status": "tasks:read",
}


class ManagedMCP(FastMCP):
    def allowed(self, name: str) -> bool:
        return name in TOOLS and (
            TOOLS[name] is None or TOOLS[name] in _session.get()[1]
        )

    async def list_tools(self):
        return [tool for tool in await super().list_tools() if self.allowed(tool.name)]

    async def call_tool(self, name: str, arguments: dict[str, Any]):
        if not self.allowed(name):
            raise ToolError("Key does not permit this tool.")
        try:
            return await super().call_tool(name, arguments)
        except AccessError as exc:
            raise ToolError(str(exc)) from None
        except Exception:  # noqa: BLE001 - keep upstream failures out of MCP results
            # No upstream error bodies, request headers or database errors.
            raise ToolError(
                "Unable to run this tool. Check its arguments and key access."
            ) from None


server = ManagedMCP(
    "brainapi-scoped", stateless_http=True, json_response=True, host="0.0.0.0"
)


async def _rest(brain_id: str, path: str, body: dict | None = None) -> Any:
    if not BRAIN.fullmatch(brain_id) or brain_id == "system":
        raise AccessError(400)
    async with httpx.AsyncClient(
        trust_env=False, timeout=120, follow_redirects=False
    ) as client:
        response = await client.request(
            "GET" if body is None else "POST",
            host_origin() + path,
            headers={
                "Authorization": "Bearer " + _session.get()[0],
                "X-Brain-ID": brain_id,
            },
            json=body,
        )
    if response.status_code not in (200, 202):
        raise AccessError(response.status_code)
    return response.json()


@server.tool()
async def list_brains() -> list[str]:
    """List ready brains on this server that your key can access."""
    return (await authorize(_session.get()[0], "list"))["brains"]


@server.tool()
async def retrieve_context(brain_id: str, text: str) -> Any:
    """Retrieve context from an authorized brain."""
    return await _rest(brain_id, "/retrieve/context", {"text": text})


@server.tool()
async def ingest_text(brain_id: str, text: str) -> Any:
    """Queue text for ingestion and return the task identifier."""
    return await _rest(
        brain_id, "/ingest/", {"data": {"data_type": "text", "text_data": text}}
    )


@server.tool()
async def ingest_json(brain_id: str, data: dict[str, Any]) -> Any:
    """Queue a JSON object for ingestion and return the task identifier."""
    return await _rest(
        brain_id, "/ingest/", {"data": {"data_type": "json", "json_data": data}}
    )


@server.tool()
async def get_task_status(brain_id: str, task_id: str) -> Any:
    """Read the status of an ingestion task in this brain."""
    if not TASK.fullmatch(task_id):
        raise AccessError(400)
    return await _rest(brain_id, "/tasks/" + task_id)


@server.tool()
async def search_semantically(query: str, brain_id: str) -> Any:
    """Find memories related to a question."""
    from src.services.mcp.main import _semantic_data

    if not 1 <= len(query) <= 64000:
        raise AccessError(422)
    await authorize(_session.get()[0], "retrieve", brain_id)
    return await asyncio.to_thread(_semantic_data, query, brain_id)


@server.tool()
async def traverse_graph(
    brain_id: str,
    start_uuid: str = "",
    start_name: str = "",
    start_labels: list[str] | None = None,
    depth: int = 2,
    rel_types: list[str] | None = None,
    node_labels: list[str] | None = None,
    direction: str = "both",
    limit: int = 50,
) -> Any:
    """Traverse neighbors of a named node or UUID in one brain."""
    from src.services.mcp.main import _traversal_data

    if (
        not 1 <= depth <= 3
        or not 1 <= limit <= 100
        or direction not in {"in", "out", "both"}
    ):
        raise AccessError(422)
    await authorize(_session.get()[0], "retrieve", brain_id)
    return await asyncio.to_thread(
        _traversal_data,
        brain_id,
        start_uuid,
        start_name,
        start_labels,
        depth,
        rel_types,
        node_labels,
        direction,
        limit,
    )


scoped_app = server.streamable_http_app()


class ScopedTransport:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        try:
            token = scoped_token(headers)
            if token:
                if scope["path"] not in ("/mcp", "/mcp/") or scope["method"] != "POST":
                    raise AccessError(403)
                if (
                    scope.get("query_string")
                    or "x-brain-id" in headers
                    or "x-usage-context" in headers
                ):
                    raise AccessError(400)
                access = await authorize(token, "inspect")
        except AccessError as exc:
            response = JSONResponse(
                {"error": str(exc)},
                status_code=exc.status,
                headers={"Cache-Control": "private, no-store"},
            )
            return await response(scope, receive, send)
        if not token:
            return await self.app(scope, receive, send)

        marker = _session.set((token, frozenset(access["scopes"])))
        try:
            # Exclude the raw key from MCP request metadata and tool contexts.
            clean = [
                (name, value)
                for name, value in scope["headers"]
                if name.lower() not in (b"authorization", b"brainpat", b"cookie")
            ]
            await scoped_app({**scope, "path": "/mcp", "headers": clean}, receive, send)
        finally:
            _session.reset(marker)
