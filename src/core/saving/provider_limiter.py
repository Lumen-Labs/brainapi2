from __future__ import annotations

import os
import random
import threading
import time
from typing import Callable, TypeVar

T = TypeVar("T")

_local = threading.RLock()
_local_windows: dict[str, list[float]] = {}
_concurrency: dict[str, int] = {}
_inflight: dict[str, int] = {}


def _limit_for(kind: str) -> int:
    if kind == "embedding":
        return int(os.getenv("EMBEDDING_REQUESTS_PER_MINUTE", "600"))
    return int(os.getenv("LLM_REQUESTS_PER_MINUTE", "120"))


def _token_limit_for(kind: str) -> int:
    if kind == "embedding":
        return int(os.getenv("EMBEDDING_TOKENS_PER_MINUTE", "1000000"))
    return int(os.getenv("LLM_TOKENS_PER_MINUTE", "180000"))


def _concurrency_for(kind: str) -> int:
    key = f"{kind}:concurrency"
    with _local:
        if key not in _concurrency:
            default = 8 if kind == "embedding" else 4
            env = "EMBEDDING_MAX_CONCURRENCY" if kind == "embedding" else "LLM_MAX_CONCURRENCY"
            _concurrency[key] = int(os.getenv(env, str(default)))
        return max(1, _concurrency[key])


def _redis():
    try:
        import redis

        client = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            db=int(os.getenv("PROVIDER_LIMITER_REDIS_DB", "2")),
            socket_connect_timeout=0.2,
            socket_timeout=0.2,
        )
        client.ping()
        return client
    except Exception:
        return None


def _is_throttle(error: BaseException) -> bool:
    text = str(error).lower()
    return any(token in text for token in ("429", "rate limit", "throttl", "too many requests"))


def _acquire(kind: str, provider: str, model: str, tokens: int) -> None:
    key = f"{kind}:{provider}:{model}"
    limit = _limit_for(kind)
    token_limit = _token_limit_for(kind)
    while True:
        concurrency = _concurrency_for(kind)
        with _local:
            inflight = _inflight.get(key, 0)
            if inflight < concurrency:
                _inflight[key] = inflight + 1
                break
        time.sleep(0.01)
    client = _redis()
    window = int(time.time() // 60)
    request_key = f"limit:{key}:{window}:req"
    token_key = f"limit:{key}:{window}:tok"
    while True:
        if client is not None:
            requests = int(client.incr(request_key))
            if requests == 1:
                client.expire(request_key, 120)
            used = int(client.incrby(token_key, max(1, tokens)))
            if used == max(1, tokens):
                client.expire(token_key, 120)
            if requests <= limit and used <= token_limit:
                return
            client.decr(request_key)
            client.decrby(token_key, max(1, tokens))
        else:
            now = time.time()
            with _local:
                stamps = [stamp for stamp in _local_windows.get(request_key, []) if now - stamp < 60]
                token_stamps = _local_windows.get(token_key, [])
                token_stamps = [stamp for stamp in token_stamps if now - stamp[0] < 60]
                used_tokens = sum(item[1] for item in token_stamps)
                if len(stamps) < limit and used_tokens + max(1, tokens) <= token_limit:
                    stamps.append(now)
                    token_stamps.append((now, max(1, tokens)))
                    _local_windows[request_key] = stamps
                    _local_windows[token_key] = token_stamps
                    return
                _local_windows[request_key] = stamps
                _local_windows[token_key] = token_stamps
        time.sleep(0.05 + random.random() * 0.05)


def _release(kind: str, provider: str, model: str) -> None:
    key = f"{kind}:{provider}:{model}"
    with _local:
        _inflight[key] = max(0, _inflight.get(key, 1) - 1)


def _note_throttle(kind: str) -> None:
    key = f"{kind}:concurrency"
    with _local:
        current = _concurrency_for(kind)
        _concurrency[key] = max(1, current // 2)


def call_with_limit(
    kind: str,
    provider: str,
    model: str,
    tokens: int,
    fn: Callable[[], T],
    *,
    retries: int = 6,
) -> T:
    attempt = 0
    while True:
        _acquire(kind, provider, model, tokens)
        try:
            return fn()
        except Exception as error:
            if not _is_throttle(error) or attempt >= retries:
                raise
            _note_throttle(kind)
            delay = min(8.0, (2 ** attempt) * 0.05) + random.random() * 0.05
            time.sleep(delay)
            attempt += 1
        finally:
            _release(kind, provider, model)


def estimate_prompt_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)
