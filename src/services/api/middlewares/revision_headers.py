"""Attach published-revision cache headers to brain-scoped reads."""

import asyncio
import logging

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from src.core.read_replica.mode import is_read_http_request
from src.core.read_replica.revision import (
    format_etag,
    get_published_revision,
    revision_headers,
)

logger = logging.getLogger(__name__)
_REVISION_TIMEOUT_SECONDS = 0.25


class RevisionHeaderMiddleware(BaseHTTPMiddleware):
    """Add X-Brain-Revision and ETag headers to successful reads."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        brain_id = getattr(request.state, "brain_id", None)
        if not brain_id or not is_read_http_request(request.method, request.url.path):
            return response
        if response.status_code >= 400:
            return response
        try:
            # A slow pool checkout for optional cache metadata must not
            # block the event loop or hold up a completed search.
            revision = await asyncio.wait_for(
                asyncio.to_thread(get_published_revision, str(brain_id)),
                timeout=_REVISION_TIMEOUT_SECONDS,
            )
        except Exception:
            logger.debug("Skipping unavailable revision headers", exc_info=True)
            return response
        headers = revision_headers(str(brain_id), revision)
        for key, value in headers.items():
            response.headers[key] = value
        inm = request.headers.get("if-none-match")
        if (
            request.method.upper() in {"GET", "HEAD"}
            and inm
            and inm.strip() == format_etag(revision)
        ):
            not_modified = Response(status_code=304)
            for key, value in headers.items():
                not_modified.headers[key] = value
            return not_modified
        return response
