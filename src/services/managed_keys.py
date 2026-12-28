"""Direct scoped access for the engine and MCP, without a dashboard request."""

import asyncio
import hashlib
import os
import re
from typing import Any
from urllib.parse import urlsplit

import httpx
from starlette.datastructures import Headers

TOKEN = re.compile(r"bapi_[A-Za-z0-9_-]{43}")
BRAIN = re.compile(r"[A-Za-z0-9]{1,128}")
TASK = re.compile(r"[A-Za-z0-9_-]{1,128}")
AUTH_PATH = "/internal/managed-keys/authorize"
SCOPES = frozenset({"retrieve", "ingest", "tasks:read"})


class AccessError(Exception):
    def __init__(self, status: int):
        self.status = status
        super().__init__(
            {
                400: "Use one credential and one brain selector.",
                401: "Invalid or expired API key.",
                403: "Key does not permit this operation.",
                413: "Request too large.",
                415: "Send application/json.",
                422: "Invalid scoped request.",
                429: "API key rate limit reached.",
            }.get(status, "Scoped access is temporarily unavailable.")
        )


def scoped_token(headers: Headers) -> str | None:
    native = headers.getlist("brainpat")
    authorization = headers.getlist("authorization")
    # Older Console clients mirror their native PAT in both headers.
    if len(native) == len(authorization) == 1:
        scheme, _, value = authorization[0].partition(" ")
        if (
            scheme.lower() == "bearer"
            and value == native[0]
            and value
            and not value.strip().startswith("bapi_")
            and not re.search(r"[\s,]", value)
            and "x-api-key" not in headers
        ):
            return None
    credentials = native + authorization
    if len(credentials) > 1:
        raise AccessError(400)
    if not credentials:
        return None
    raw = credentials[0]
    if "authorization" in headers:
        scheme, _, raw = raw.partition(" ")
        if scheme.lower() not in ("bearer", "bearer:"):
            return None
    if not raw.strip().startswith("bapi_"):
        return None
    if not TOKEN.fullmatch(raw) or "x-api-key" in headers:
        raise AccessError(401)
    return raw


def host_origin() -> str:
    url = urlsplit(os.getenv("BRAINAPI_KEY_AUTH_URL", ""))
    if (
        not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
        or url.path != AUTH_PATH
        or not (
            url.scheme == "https"
            or (
                url.scheme == "http"
                and url.hostname
                in {
                    "localhost",
                    "127.0.0.1",
                    "::1",
                    "brainapi-billing-proxy",
                    "billing-proxy",
                }
            )
        )
    ):
        raise AccessError(503)
    return f"{url.scheme}://{url.netloc}"


def brain_hash(name: str) -> str:
    from src.services.data.main import data_adapter

    local = data_adapter.get_brain(name_key=name)
    if not local or local.name_key != name or not local.pat:
        raise AccessError(401)
    return hashlib.sha256(local.pat.encode()).hexdigest()


async def authorize(
    key: str, operation: str, brain: str | None = None
) -> dict[str, Any]:
    if not TOKEN.fullmatch(key):
        raise AccessError(401)
    secret = os.getenv("BRAINAPI_KEY_AUTH_SECRET", "")
    if len(secret) < 32:
        raise AccessError(503)
    if operation not in SCOPES | {"inspect", "list"}:
        raise AccessError(403)
    body = {"digest": hashlib.sha256(key.encode()).hexdigest(), "operation": operation}
    if operation in SCOPES:
        if not brain or not BRAIN.fullmatch(brain) or brain == "system":
            raise AccessError(400)
        body["brain"] = brain
        try:
            body["brain_hash"] = await asyncio.to_thread(brain_hash, brain)
        except AccessError:
            raise
        except Exception:  # noqa: BLE001 - all registry backends must fail closed
            raise AccessError(503) from None
    try:
        async with httpx.AsyncClient(
            trust_env=False, timeout=5, follow_redirects=False
        ) as client:
            response = await client.post(
                host_origin() + AUTH_PATH,
                json=body,
                headers={"X-BrainAPI-Key-Auth": secret},
            )
        if response.status_code != 200:
            raise AccessError(
                response.status_code if response.status_code in {401, 403, 429} else 503
            )
        result = response.json()
        if not isinstance(result, dict) or not isinstance(result.get("scopes"), list):
            raise AccessError(503)
        scopes = result["scopes"]
        if not scopes or any(s not in SCOPES for s in scopes):
            raise AccessError(503)
        if operation in SCOPES and operation not in scopes:
            raise AccessError(403)
        if operation == "list" and (
            not isinstance(result.get("brains"), list)
            or any(
                not isinstance(b, str) or not BRAIN.fullmatch(b) or b == "system"
                for b in result["brains"]
            )
        ):
            raise AccessError(503)
        return result
    except (httpx.HTTPError, ValueError, TypeError):
        raise AccessError(503) from None
