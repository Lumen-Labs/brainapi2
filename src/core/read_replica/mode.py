"""Read-only replica flags and request classification."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator
from urllib.parse import unquote, urlparse

READ_ONLY_ERROR_CODE = "read_only_replica"
_TRUE = {"1", "true", "yes", "on"}
_access_mode: ContextVar[str] = ContextVar("brainapi_pg_access", default="write")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in _TRUE


def is_read_only_replica() -> bool:
    return _env_flag("READ_ONLY_REPLICA", False)


def engine_role() -> str:
    return "read_only" if is_read_only_replica() else "read_write"


def postgres_read_url() -> str:
    return (os.getenv("POSTGRES_READ_URL") or "").strip()


def read_pool_enabled() -> bool:
    return bool(postgres_read_url())


def parse_postgres_read_url(url: str | None = None) -> dict[str, object]:
    raw = postgres_read_url() if url is None else str(url).strip()
    if not raw:
        raise ValueError("POSTGRES_READ_URL is not set")
    parsed = urlparse(raw)
    if parsed.scheme not in {"postgres", "postgresql"}:
        raise ValueError("POSTGRES_READ_URL must be a postgres:// or postgresql:// URL")
    if not parsed.hostname:
        raise ValueError("POSTGRES_READ_URL must include a hostname")
    username = unquote(parsed.username) if parsed.username else None
    password = unquote(parsed.password) if parsed.password else None
    return {
        "host": parsed.hostname,
        "port": parsed.port or 5432,
        "username": username,
        "password": password,
    }


def current_access_mode() -> str:
    if is_read_only_replica():
        return "read"
    return _access_mode.get()


def using_read_connection() -> bool:
    return read_pool_enabled() and current_access_mode() == "read"


@contextmanager
def postgres_access(mode: str) -> Iterator[None]:
    if mode not in {"read", "write"}:
        raise ValueError("postgres access mode must be 'read' or 'write'")
    token = _access_mode.set(mode)
    try:
        yield
    finally:
        _access_mode.reset(token)


READ_ONLY_POST_PATHS = frozenset(
    {
        "/retrieve",
        "/retrieve/",
        "/retrieve/context",
        "/retrieve/search",
        "/retrieve/entities/neighbors",
        "/retrieve/entities/neighbors/ai-mode",
        "/retrieve/spreadsheets/query",
        "/retrieve/recommend",
        "/memory/find",
        "/demo/search",
    }
)

READ_ONLY_MCP_WRITE_TOOLS = frozenset(
    {
        "brainapi_remember",
        "brainapi_correct",
        "verify_fact",
        "reject_fact",
        "reset_fact_verification",
        "resolve_conflict",
        "dismiss_conflict",
        "reopen_conflict",
        "update_brain_settings",
        "source_sync_approve_deletes",
    }
)


def is_read_http_request(method: str, path: str) -> bool:
    verb = (method or "GET").upper()
    if verb in {"GET", "HEAD", "OPTIONS"}:
        return True
    normalized = path.rstrip("/") or "/"
    if path in READ_ONLY_POST_PATHS or normalized in READ_ONLY_POST_PATHS:
        return verb == "POST"
    return False


def is_mutating_http_request(method: str, path: str) -> bool:
    return not is_read_http_request(method, path)


def is_mcp_write_tool(tool_name: str) -> bool:
    return tool_name in READ_ONLY_MCP_WRITE_TOOLS
