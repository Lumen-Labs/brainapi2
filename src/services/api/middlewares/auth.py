"""
File: /auth.py
Created Date: Thursday November 27th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Thursday February 19th 2026 7:45:12 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import os
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette import status

from src.services.api.concurrency import run_sync
from src.services.api.console_static import is_console_path
from src.services.api.errors import error_response
from src.services.api.middlewares.routing import request_matches_registered_route
from src.services.api.middlewares.scoped import authorize_rest
from src.services.managed_keys import AccessError, scoped_token
from src.services.data.main import data_adapter
from src.utils.tokens import pat_matches


def _resolve_brain_auth(brain_id: str, brainpat: str):
    from src.core.auth.scopes import effective_pat_scopes, principal_for_brain

    stored_brain = data_adapter.get_brain(name_key=brain_id)
    if not stored_brain or not pat_matches(brainpat, stored_brain.pat):
        return None
    return principal_for_brain(brain_id), effective_pat_scopes(stored_brain)


class BrainPATMiddleware(BaseHTTPMiddleware):
    excluded_prefixes: set[str] = {"/console", "/docs", "/redoc", "/demo", "/plugin-broker"}
    auth_exempt_paths: set[str] = {
        "/health",
        "/ready",
        "/openapi.json",
        "/meta/login-info",
    }

    async def dispatch(self, request: Request, call_next):
        try:
            token = scoped_token(request.headers)
            if token:
                await authorize_rest(request, token)
        except AccessError as exc:
            return error_response(request, status_code=exc.status, detail=str(exc))
        if token:
            return await call_next(request)

        if request.method == "OPTIONS":
            return await call_next(request)

        if is_console_path(request.url.path):
            return await call_next(request)

        if any(request.url.path.startswith(p) for p in self.excluded_prefixes):
            return await call_next(request)

        if request.url.path in self.auth_exempt_paths:
            return await call_next(request)

        if not request_matches_registered_route(request):
            return await call_next(request)

        brainpat = request.headers.get("BrainPAT") or getattr(
            request.state, "pat", None
        )
        if not brainpat:
            brainpat = request.headers.get("Authorization")
            if brainpat:
                scheme, _, token = brainpat.partition(" ")
                brainpat = token.rstrip() if scheme.lower() == "bearer" else None
        if not brainpat:
            return error_response(
                request,
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing BrainPAT header",
            )
        system_pat = os.getenv("BRAINPAT_TOKEN")
        if request.url.path.startswith("/system") or request.url.path == "/":
            if pat_matches(brainpat, system_pat):
                return await call_next(request)
            return error_response(
                request,
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing BrainPAT header",
            )

        brain_id = getattr(request.state, "brain_id", None)
        if not brain_id:
            return error_response(
                request,
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Brain ID is required.",
                code="BRAIN_ID_REQUIRED",
                message="A brain identifier is required.",
                resolution="Send X-Brain-ID with the intended alphanumeric brain name.",
            )
        if pat_matches(brainpat, system_pat):
            from src.core.auth.scopes import env_system_pat_scopes, principal_for_system

            request.state.principal = principal_for_system()
            request.state.scopes = env_system_pat_scopes()
            return await call_next(request)

        try:
            resolved = await run_sync(_resolve_brain_auth, brain_id, brainpat)
        except Exception:
            return error_response(
                request,
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication store unavailable",
            )
        if resolved is None:
            return error_response(
                request,
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing BrainPAT header",
            )
        principal, scopes = resolved
        request.state.principal = principal
        request.state.scopes = scopes

        response = await call_next(request)

        return response
