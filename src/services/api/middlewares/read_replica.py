"""Reject writes and select the Postgres pool for read-only replicas."""

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from src.core.read_replica.mode import (
    READ_ONLY_ERROR_CODE,
    is_mutating_http_request,
    is_read_http_request,
    is_read_only_replica,
    postgres_access,
)
from src.services.api.errors import error_response


class ReadReplicaMiddleware(BaseHTTPMiddleware):
    """Serve reads on replicas and reject mutating HTTP requests."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        method = request.method
        if is_read_only_replica() and is_mutating_http_request(method, path):
            return error_response(
                request,
                status_code=405,
                detail="This engine is a read-only replica.",
                code=READ_ONLY_ERROR_CODE,
                message="Write and ingestion endpoints are disabled on read-only replicas.",
                resolution="Send writes to the home-region primary engine.",
                headers={"Allow": "GET, HEAD, OPTIONS"},
            )
        mode = "read" if is_read_http_request(method, path) else "write"
        with postgres_access(mode):
            return await call_next(request)
