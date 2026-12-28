"""Optional Sentry capture shared by the API and workers.

The SDK import stays inside the capture function so a process without
sentry-sdk installed still boots.
"""

from __future__ import annotations

import contextvars
import re

KNOWN_LIMIT_CODES = frozenset({
    "rate_limited",
    "usage_limit",
    "free_usage_exceeded",
    "busy",
    "RATE_LIMITED",
})

response_owned = contextvars.ContextVar("brainapi_response_owned", default=False)


def own_response() -> None:
    response_owned.set(True)


def should_report_http(status: int | None, code: str | None) -> bool:
    if status is None:
        return True
    if status >= 500:
        return True
    if status == 429:
        return not code or code not in KNOWN_LIMIT_CODES
    return False


def capture_exception(error: BaseException, *, status: int | None = None, code: str | None = None) -> bool:
    try:
        import sentry_sdk
    except ImportError:
        return False
    if not getattr(sentry_sdk, "is_initialized", lambda: False)():
        return False
    try:
        with sentry_sdk.new_scope() as scope:
            if status is not None:
                scope.set_tag("status", str(status))
            if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_]+", code):
                scope.set_tag("code", code)
            scope.capture_exception(error)
        response_owned.set(True)
        return True
    except Exception:
        return False


def capture_swallowed(error: BaseException) -> bool:
    return capture_exception(error)
