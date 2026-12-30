from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

TOKEN_VERSION = "v1"
DEFAULT_TTL_SECONDS = 60
DEFAULT_MAX_USES = 64
MIN_SECRET_LENGTH = 32
CLOCK_SKEW_SECONDS = 5

SUPPORTED_SCOPES = frozenset(
    {"data:read", "graph:read", "vector:read", "llm:small", "storage:own"}
)


class CapabilityError(Exception):
    code = "CAPABILITY_INVALID"

    def __init__(self, message: str, code: Optional[str] = None):
        super().__init__(message)
        if code:
            self.code = code


class CapabilityExpiredError(CapabilityError):
    code = "CAPABILITY_EXPIRED"


class CapabilityReplayError(CapabilityError):
    code = "CAPABILITY_REPLAYED"


@dataclass(frozen=True)
class CapabilityClaims:
    brain: str
    plugin: str
    request_id: str
    scopes: tuple[str, ...]
    issued_at: int
    expires_at: int
    token_id: str
    instance: str = ""


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


class ReplayGuard:
    def __init__(self, max_uses: int = DEFAULT_MAX_USES, clock: Callable[[], float] = time.time):
        self.max_uses = max_uses
        self._clock = clock
        self._uses: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def consume(self, token_id: str, expires_at: int) -> None:
        now = self._clock()
        with self._lock:
            if len(self._uses) > 4096:
                self._uses = {k: v for k, v in self._uses.items() if v[1] > now}
            count, _ = self._uses.get(token_id, (0, expires_at))
            if count >= self.max_uses:
                raise CapabilityReplayError("Capability token has been used too many times.")
            self._uses[token_id] = (count + 1, expires_at)

    def reset(self) -> None:
        with self._lock:
            self._uses.clear()


class CapabilityService:
    def __init__(
        self,
        secret: bytes,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
        replay: Optional[ReplayGuard] = None,
    ):
        if len(secret) < MIN_SECRET_LENGTH:
            raise ValueError(
                f"PLUGIN_CAPABILITY_SECRET must be at least {MIN_SECRET_LENGTH} bytes."
            )
        self._secret = secret
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self.replay = replay or ReplayGuard(clock=clock)

    @classmethod
    def from_env(cls) -> "CapabilityService":
        raw = os.getenv("PLUGIN_CAPABILITY_SECRET", "")
        return cls(raw.encode("utf-8"), ttl_seconds=int(os.getenv("PLUGIN_CAPABILITY_TTL", DEFAULT_TTL_SECONDS)))

    def _sign(self, body: str) -> str:
        digest = hmac.new(self._secret, body.encode("ascii"), hashlib.sha256).digest()
        return _b64encode(digest)

    def issue(
        self,
        *,
        brain: str,
        plugin: str,
        scopes: Iterable[str],
        request_id: Optional[str] = None,
        instance: Optional[str] = None,
    ) -> str:
        granted = sorted({scope for scope in scopes if scope in SUPPORTED_SCOPES})
        now = int(self._clock())
        claims = {
            "brain": brain,
            "plugin": plugin,
            "rid": request_id or secrets.token_hex(8),
            "scopes": granted,
            "iat": now,
            "exp": now + self.ttl_seconds,
            "jti": secrets.token_hex(12),
        }
        if instance:
            claims["instance"] = instance
        body = _b64encode(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        payload = f"{TOKEN_VERSION}.{body}"
        return f"{payload}.{self._sign(payload)}"

    def verify(self, token: str, consume: bool = True) -> CapabilityClaims:
        parts = (token or "").split(".")
        if len(parts) != 3 or parts[0] != TOKEN_VERSION:
            raise CapabilityError("Malformed capability token.")
        payload = f"{parts[0]}.{parts[1]}"
        expected = self._sign(payload)
        try:
            signature_ok = hmac.compare_digest(expected, parts[2])
        except (TypeError, ValueError):
            signature_ok = False
        if not signature_ok:
            raise CapabilityError("Invalid capability token signature.")
        try:
            data = json.loads(_b64decode(parts[1]))
            claims = CapabilityClaims(
                brain=str(data["brain"]),
                plugin=str(data["plugin"]),
                request_id=str(data["rid"]),
                scopes=tuple(str(item) for item in data["scopes"]),
                issued_at=int(data["iat"]),
                expires_at=int(data["exp"]),
                token_id=str(data["jti"]),
                instance=str(data.get("instance") or ""),
            )
        except (KeyError, TypeError, ValueError):
            raise CapabilityError("Malformed capability claims.")
        now = self._clock()
        if claims.expires_at <= now:
            raise CapabilityExpiredError("Capability token expired.")
        if claims.issued_at > now + CLOCK_SKEW_SECONDS:
            raise CapabilityError("Capability token issued in the future.")
        if consume:
            self.replay.consume(claims.token_id, claims.expires_at)
        return claims


_service: Optional[CapabilityService] = None
_service_lock = threading.Lock()


def get_capability_service() -> CapabilityService:
    global _service
    with _service_lock:
        if _service is None:
            _service = CapabilityService.from_env()
        return _service


def set_capability_service(service: Optional[CapabilityService]) -> None:
    global _service
    with _service_lock:
        _service = service
