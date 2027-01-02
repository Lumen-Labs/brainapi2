"""Sanitize, log, and persist ingestion task failures."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Optional

log = logging.getLogger(__name__)

MAX_TASK_ERROR_LENGTH = 500
_REDACTED = "[redacted]"
_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|_)(?:KEY|APIKEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PAT|"
    r"CREDENTIALS?|AUTH|URI|URL|DSN|CONNECTION_STRING)(?:$|_)",
    re.IGNORECASE,
)
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(?:bearer|token|api[_-]?key|secret|password|passwd|"
    r"authorization|credential)s?\b\s*[:=]\s*\S+"
)
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+=/]+")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV6_RE = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}\b")
_FENCED_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_LONG_JSON_RE = re.compile(r"(\{|\[)[^\n]{240,}")


def sanitize_task_error_text(
    text: object,
    environ: Optional[dict] = None,
    max_length: int = MAX_TASK_ERROR_LENGTH,
) -> str:
    value = str(text or "")
    env = os.environ if environ is None else environ
    secrets: set[str] = set()
    for key, secret in env.items():
        if not secret or len(secret) < 4:
            continue
        if _SENSITIVE_KEY_RE.search(key) or (len(secret) >= 24 and not secret.startswith("/")):
            secrets.add(secret)
    for secret in sorted(secrets, key=len, reverse=True):
        value = value.replace(secret, _REDACTED)
    value = _FENCED_BLOCK_RE.sub("[document omitted]", value)
    value = _LONG_JSON_RE.sub(r"\1[document omitted]", value)
    value = _SECRET_ASSIGN_RE.sub(_REDACTED, value)
    value = _BEARER_RE.sub(_REDACTED, value)
    value = _IPV4_RE.sub(_REDACTED, value)
    value = _IPV6_RE.sub(_REDACTED, value)
    value = " ".join(value.split())
    if len(value) > max_length:
        value = value[: max_length - 3] + "..."
    return value


def format_task_error(exc: Any) -> str:
    if isinstance(exc, BaseException):
        name = type(exc).__name__
        message = sanitize_task_error_text(str(exc).strip())
        if not message or message == name:
            return name
        return sanitize_task_error_text(f"{name}: {message}")
    message = sanitize_task_error_text(exc)
    return message or "Ingestion failed"


def log_task_failure(task_id: str, stage: str, exc: BaseException) -> None:
    log.error(
        "Ingestion task %s failed at stage %s",
        task_id,
        stage,
        exc_info=exc,
    )


def record_task_failure(
    task_id: str,
    brain_id: str,
    exc: BaseException,
    *,
    stage: str = "save",
) -> str:
    log_task_failure(task_id, stage, exc)
    error = format_task_error(exc)
    try:
        from src.workers.tasks.ingestion import set_ingestion_task_status

        set_ingestion_task_status(
            task_id,
            brain_id,
            "failed",
            stage=stage,
            error=error,
        )
    except Exception:
        log.exception(
            "Could not record failed ingest status for %s in brain %s",
            task_id,
            brain_id,
        )
    return error
