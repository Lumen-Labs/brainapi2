from __future__ import annotations

import contextvars
from typing import Any, Optional

import httpx

current_token: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "brainapi_plugin_token", default=None
)


class BrokerError(RuntimeError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class BrokerClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 5.0,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def request(self, method: str, path: str, json: Any = None) -> Any:
        token = current_token.get()
        if not token:
            raise BrokerError(401, "CAPABILITY_MISSING", "No capability token for this request.")
        try:
            response = self._client.request(
                method,
                f"{self.base_url}{path}",
                json=json,
                headers={"Authorization": f"Bearer {token}"},
            )
        except httpx.HTTPError as exc:
            raise BrokerError(503, "BROKER_UNREACHABLE", str(exc)) from exc
        if response.status_code >= 400:
            code = "BROKER_ERROR"
            message = response.text[:200]
            try:
                detail = response.json().get("detail")
                if isinstance(detail, dict):
                    code = str(detail.get("code") or code)
                    message = str(detail.get("message") or message)
            except ValueError:
                pass
            raise BrokerError(response.status_code, code, message)
        return response.json()

    def close(self) -> None:
        self._client.close()
