from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Callable

logger = logging.getLogger("brainapi.intent.replay")

_RESULT_TTL_SECONDS = 24 * 60 * 60
_PENDING_TTL_SECONDS = 180


class RequestInProgress(RuntimeError):
    """The same request_id is still being processed."""


class RequestIdReused(ValueError):
    """The request_id was already used with different content."""


def _fingerprint(body: Any) -> str:
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def run_once(
    cache: Any,
    *,
    brain_id: str,
    operation: str,
    request_id: str,
    body: Any,
    run: Callable[[], dict[str, Any]],
    keep: Callable[[dict[str, Any]], bool] = lambda _result: True,
) -> dict[str, Any]:
    """Return the first result again when a request_id is retried.

    Without a cache the save still runs: repeated facts are recognised by
    comparison, so a retry cannot create duplicates.
    """
    key = f"memory:{operation}:{hashlib.sha256(request_id.encode('utf-8')).hexdigest()}"
    fingerprint = _fingerprint(body)
    try:
        claimed = cache.set_nx(
            key, json.dumps({"body": fingerprint}), brain_id, _PENDING_TTL_SECONDS
        )
        stored = None if claimed else cache.get(key, brain_id)
    except Exception as exc:
        logger.warning("Request replay unavailable: %s", type(exc).__name__)
        return run()
    if stored:
        record = json.loads(stored)
        if record.get("body") != fingerprint:
            raise RequestIdReused("request_id was already used for a different request")
        if "result" not in record:
            raise RequestInProgress("this request is still running")
        return {**record["result"], "replayed": True}

    result: dict[str, Any] | None = None
    try:
        result = run()
        return result
    finally:
        try:
            if result is not None and keep(result):
                cache.set(
                    key,
                    json.dumps({"body": fingerprint, "result": result}),
                    brain_id,
                    _RESULT_TTL_SECONDS,
                )
            else:
                cache.delete(key, brain_id)
        except Exception as exc:
            logger.warning("Request replay not recorded: %s", type(exc).__name__)
