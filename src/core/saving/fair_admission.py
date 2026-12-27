from __future__ import annotations

import os
import threading
import time


class FairAdmission:
    def __init__(self, capacity_tokens: int | None = None, slots: int | None = None):
        self.capacity = capacity_tokens or int(os.getenv("INGEST_TOKEN_CAPACITY", "100000"))
        self.slots = slots or int(os.getenv("INGEST_ADMISSION_SLOTS", "4"))
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}

    def used_tokens(self) -> int:
        with self._lock:
            return sum(self._used.values())

    def admit(self, brain_id: str, tokens: int, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        tokens = max(1, int(tokens))
        while True:
            with self._lock:
                active = len(self._used)
                used = sum(self._used.values())
                others = used - self._used.get(brain_id, 0)
                room = self.capacity - used
                reserved = 1 if others > self.capacity * 0.5 and active < self.slots else 0
                if tokens <= room and active + (0 if brain_id in self._used else 1) <= self.slots + reserved:
                    if active < self.slots or brain_id in self._used or tokens <= max(1, self.capacity // 20):
                        self._used[brain_id] = self._used.get(brain_id, 0) + tokens
                        return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def release(self, brain_id: str, tokens: int) -> None:
        with self._lock:
            remaining = self._used.get(brain_id, 0) - max(1, int(tokens))
            if remaining > 0:
                self._used[brain_id] = remaining
            else:
                self._used.pop(brain_id, None)


def extraction_queue() -> str:
    return os.getenv("INGEST_EXTRACT_QUEUE", "ingest_extract")


def publish_queue() -> str:
    return os.getenv("INGEST_PUBLISH_QUEUE", "ingest_publish")
