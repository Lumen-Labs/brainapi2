"""Public Hub catalog client for search_public_brains."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

import httpx

from src.services.mcp.errors import McpToolError

HUB_SEARCH_PATH = "/api/hub/search"
HUB_SEARCH_TIMEOUT = 5.0
HUB_SEARCH_LIMIT_DEFAULT = 20
HUB_SEARCH_LIMIT_MAX = 50


def dashboard_origin() -> str:
    return (os.getenv("DASHBOARD_URL") or "").strip().rstrip("/")


def normalize_limit(limit: Any) -> int:
    if limit is None or limit == "":
        return HUB_SEARCH_LIMIT_DEFAULT
    try:
        value = int(limit)
    except (TypeError, ValueError) as exc:
        raise McpToolError("Error: limit must be an integer") from exc
    if value < 1:
        return 1
    if value > HUB_SEARCH_LIMIT_MAX:
        return HUB_SEARCH_LIMIT_MAX
    return value


def hub_search_params(
    q: str = "",
    tag: str = "",
    cursor: str = "",
    limit: Any = HUB_SEARCH_LIMIT_DEFAULT,
) -> dict[str, str]:
    params = {"limit": str(normalize_limit(limit))}
    query = (q or "").strip()
    tag_value = (tag or "").strip()
    cursor_value = (cursor or "").strip()
    if query:
        params["q"] = query
    if tag_value:
        params["tag"] = tag_value
    if cursor_value:
        params["cursor"] = cursor_value
    return params


def require_dashboard_origin() -> str:
    origin = dashboard_origin()
    if not origin:
        raise McpToolError("Error: DASHBOARD_URL is not configured")
    parsed = urlsplit(origin)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise McpToolError("Error: DASHBOARD_URL is invalid")
    if parsed.username or parsed.password:
        raise McpToolError("Error: DASHBOARD_URL must not include credentials")
    return origin


def _raise_http_error(status_code: int) -> None:
    raise McpToolError(f"Error: public brain search failed ({status_code})")


def fetch_public_brains(
    params: dict[str, str],
    *,
    client: httpx.Client | None = None,
) -> Any:
    url = require_dashboard_origin() + HUB_SEARCH_PATH
    headers = {"Accept": "application/json"}
    try:
        if client is None:
            with httpx.Client(
                timeout=HUB_SEARCH_TIMEOUT,
                follow_redirects=False,
                trust_env=False,
            ) as http:
                response = http.get(url, params=params, headers=headers)
        else:
            response = client.get(url, params=params, headers=headers)
    except httpx.TimeoutException as exc:
        raise McpToolError("Error: public brain search timed out") from exc
    except httpx.HTTPError as exc:
        raise McpToolError("Error: public brain search failed") from exc
    if response.status_code < 200 or response.status_code >= 300:
        _raise_http_error(response.status_code)
    try:
        return response.json()
    except ValueError as exc:
        raise McpToolError("Error: public brain search returned invalid JSON") from exc


def search_public_brains_sync(
    q: str = "",
    tag: str = "",
    cursor: str = "",
    limit: Any = HUB_SEARCH_LIMIT_DEFAULT,
    *,
    client: httpx.Client | None = None,
) -> Any:
    return fetch_public_brains(
        hub_search_params(q=q, tag=tag, cursor=cursor, limit=limit),
        client=client,
    )
