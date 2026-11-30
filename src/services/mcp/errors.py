from __future__ import annotations

from starlette.responses import JSONResponse

try:
    import psycopg2
except ImportError:
    psycopg2 = None

from src.lib.postgresql._provisioning import PoolTimeout

DATABASE_BUSY_DETAIL = "Database is busy. Retry shortly."
DATABASE_UNAVAILABLE_DETAIL = "Database unavailable"
DATABASE_OUTAGE_RETRY_AFTER = {"Retry-After": "1"}
_database_outage_types: tuple[type[BaseException], ...] = (PoolTimeout,)
if psycopg2 is not None:
    _database_outage_types += (psycopg2.OperationalError, psycopg2.InterfaceError)


class McpToolError(Exception):
    """Raised from MCP tools so FastMCP returns isError=true."""


def raise_tool_error(message: str) -> None:
    raise McpToolError(message)


def raise_if_tool_error_result(result):
    if isinstance(result, str) and (
        result in {"Unauthorized", "Fact not found"} or result.startswith("Error")
    ):
        raise McpToolError(result)
    return result


def database_outage_response(exc: BaseException) -> JSONResponse:
    detail = (
        DATABASE_BUSY_DETAIL
        if isinstance(exc, PoolTimeout)
        else DATABASE_UNAVAILABLE_DETAIL
    )
    return JSONResponse(
        {"detail": detail},
        status_code=503,
        headers=dict(DATABASE_OUTAGE_RETRY_AFTER),
    )


class DatabaseOutageMiddleware:
    """Map Postgres outages on the MCP ASGI stack to HTTP 503."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        except _database_outage_types as exc:
            await database_outage_response(exc)(scope, receive, send)
