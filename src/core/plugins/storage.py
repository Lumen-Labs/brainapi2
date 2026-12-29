from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Callable, Optional

KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
MAX_KEYS = 100
MAX_VALUE_BYTES = 32 * 1024
MAX_DOCUMENT_BYTES = 256 * 1024


class StorageError(Exception):
    code = "STORAGE_ERROR"

    def __init__(self, message: str, code: Optional[str] = None):
        super().__init__(message)
        if code:
            self.code = code


class StorageLimitError(StorageError):
    code = "STORAGE_LIMIT"


class RateLimitedError(Exception):
    code = "RATE_LIMITED"


def _document_key(plugin: str) -> str:
    return f"plugin-storage:{plugin}"


class PluginStorage:
    def __init__(self, cache: Any):
        self._cache = cache
        self._lock = threading.Lock()

    def _load(self, brain: str, plugin: str) -> dict[str, str]:
        raw = self._cache.get(_document_key(plugin), brain)
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except ValueError:
            return {}
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}

    def _save(self, brain: str, plugin: str, data: dict[str, str]) -> None:
        encoded = json.dumps(data, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > MAX_DOCUMENT_BYTES:
            raise StorageLimitError("Plugin storage is full.")
        self._cache.set(_document_key(plugin), encoded, brain)

    @staticmethod
    def check_key(key: str) -> str:
        if not KEY_PATTERN.match(key or ""):
            raise StorageError("Invalid storage key.", "STORAGE_INVALID_KEY")
        return key

    def get(self, brain: str, plugin: str, key: str) -> Optional[str]:
        return self._load(brain, plugin).get(self.check_key(key))

    def keys(self, brain: str, plugin: str) -> list[str]:
        return sorted(self._load(brain, plugin))

    def put(self, brain: str, plugin: str, key: str, value: str) -> None:
        self.check_key(key)
        if not isinstance(value, str):
            raise StorageError("Storage values must be strings.", "STORAGE_INVALID_VALUE")
        if len(value.encode("utf-8")) > MAX_VALUE_BYTES:
            raise StorageLimitError("Value is too large.")
        with self._lock:
            data = self._load(brain, plugin)
            if key not in data and len(data) >= MAX_KEYS:
                raise StorageLimitError("Too many keys.")
            data[key] = value
            self._save(brain, plugin, data)

    def delete(self, brain: str, plugin: str, key: str) -> bool:
        self.check_key(key)
        with self._lock:
            data = self._load(brain, plugin)
            if key not in data:
                return False
            del data[key]
            if data:
                self._save(brain, plugin, data)
            else:
                self._cache.delete(_document_key(plugin), brain)
            return True

    def purge(self, brain: str, plugin: str) -> None:
        self._cache.delete(_document_key(plugin), brain)


class RateLimiter:
    def __init__(self, cache: Any, clock: Callable[[], float] = time.time):
        self._cache = cache
        self._clock = clock
        self._lock = threading.Lock()

    def hit(self, brain: str, plugin: str, bucket: str, limit: int, window_seconds: int = 60) -> None:
        window = int(self._clock() // window_seconds)
        key = f"plugin-rate:{plugin}:{bucket}:{window}"
        with self._lock:
            raw = self._cache.get(key, brain)
            count = int(raw) if raw and str(raw).isdigit() else 0
            if count >= limit:
                raise RateLimitedError(f"Limit of {limit} calls per {window_seconds}s reached.")
            self._cache.set(key, str(count + 1), brain, window_seconds * 2)
