"""Voyage AI embeddings client using httpx."""

import logging
import math
import os
import threading
from typing import Any

import httpx
from tenacity import (
    RetryError,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.adapters.interfaces.embeddings import EmbeddingsClient
from src.config import config
from src.lib.embeddings.client import EmbeddingError

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.voyageai.com/v1"
_EMBED_TIMEOUT_SECONDS = 60.0
_MAX_BATCH_SIZE = 128
_TRANSIENT_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def _is_transient_error(exc: BaseException) -> bool:
    """Return True for network/timeout/rate-limit/5xx errors that should be retried."""
    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            ConnectionError,
            TimeoutError,
        ),
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _TRANSIENT_HTTP_STATUS_CODES
    return False


def _validate_positive_int(name: str, value: Any) -> int:
    """Validate that a numeric parameter is a strictly positive int (not bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_positive_float(name: str, value: Any) -> float:
    """Validate that a numeric parameter is a finite positive float (not bool)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a positive number")
    return float(value)


def _validate_text(text: Any) -> str:
    """Validate that a single input text is a non-empty string."""
    if not isinstance(text, str) or not text.strip():
        raise EmbeddingError("Voyage embedding input text must be a non-empty string")
    return text


def _sanitize_error_message(message: str, api_key: str | None) -> str:
    """Redact configured API key if an upstream exception string echoes it."""
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


def _order_response_items(
    payload: Any,
    expected_count: int,
) -> list[dict[str, Any]]:
    """Validate response envelope and return items sorted by their index."""
    if not isinstance(payload, dict):
        raise EmbeddingError("Voyage embedding response must be a JSON object")

    raw_data = payload.get("data")
    if not isinstance(raw_data, list) or len(raw_data) != expected_count:
        actual = len(raw_data) if isinstance(raw_data, list) else None
        raise EmbeddingError(
            f"Voyage embedding response count mismatch: expected {expected_count}, got {actual}"
        )

    ordered: list[dict[str, Any] | None] = [None] * expected_count
    for pos, item in enumerate(raw_data):
        if not isinstance(item, dict):
            raise EmbeddingError(f"Voyage embedding item at position {pos} is not an object")
        idx = item.get("index", pos)
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < expected_count:
            raise EmbeddingError(f"Voyage embedding item has invalid index: {idx!r}")
        if ordered[idx] is not None:
            raise EmbeddingError(f"Voyage embedding response has duplicate index: {idx}")
        ordered[idx] = item

    return [item for item in ordered if item is not None]


def _parse_vector(values: Any, index: int) -> list[float]:
    """Validate and convert one embedding vector to finite Python floats."""
    if not isinstance(values, list) or not values:
        raise EmbeddingError(
            f"Voyage embedding item at index {index} is missing vector values"
        )
    vector: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingError(
                f"Voyage embedding item at index {index} contains non-numeric value"
            )
        float_val = float(value)
        if not math.isfinite(float_val):
            raise EmbeddingError(
                f"Voyage embedding item at index {index} contains non-finite value"
            )
        vector.append(float_val)
    return vector


def _extract_vectors(
    payload: Any,
    expected_count: int,
    expected_dimension: int | None = None,
) -> list[list[float]]:
    """Validate, index-sort, and extract finite uniform-dimension vectors."""
    ordered_items = _order_response_items(payload, expected_count)
    vectors: list[list[float]] = []
    resolved_dim = expected_dimension
    for idx, item in enumerate(ordered_items):
        vector = _parse_vector(item.get("embedding"), idx)
        if resolved_dim is None:
            resolved_dim = len(vector)
        elif len(vector) != resolved_dim:
            raise EmbeddingError(
                f"Voyage embedding dimension mismatch at index {idx}: "
                f"expected {resolved_dim}, got {len(vector)}"
            )
        vectors.append(vector)
    return vectors


class VoyageEmbeddingsClient(EmbeddingsClient):
    """Lazy, thread-safe, fork-safe Voyage AI embeddings client."""

    _ALLOWED_OPTIONS = frozenset(
        {"base_url", "output_dimension", "input_type", "batch_size", "timeout_seconds"}
    )

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        **options: Any,
    ):
        unknown = set(options) - self._ALLOWED_OPTIONS
        if unknown:
            raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(unknown))}")

        batch_size = _validate_positive_int(
            "batch_size", options.get("batch_size", _MAX_BATCH_SIZE)
        )
        timeout_seconds = _validate_positive_float(
            "timeout_seconds", options.get("timeout_seconds", _EMBED_TIMEOUT_SECONDS)
        )
        output_dimension = options.get("output_dimension")
        if output_dimension is not None:
            output_dimension = _validate_positive_int("output_dimension", output_dimension)
        input_type = options.get("input_type")
        if input_type is not None and input_type not in {"query", "document"}:
            raise ValueError("input_type must be 'query' or 'document'")

        voyage_cfg = getattr(config, "voyage", None)
        self.model = (
            model
            if model is not None
            else (getattr(voyage_cfg, "embedding_model", None) if voyage_cfg else None)
        )
        self._overrides: dict[str, Any] = {
            "api_key": api_key,
            "base_url": options.get("base_url"),
            "output_dimension": output_dimension,
            "input_type": input_type,
            "batch_size": batch_size,
            "timeout_seconds": timeout_seconds,
        }
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"client": None, "pid": os.getpid()}

    def _current_api_key(self) -> str | None:
        voyage_cfg = getattr(config, "voyage", None)
        api_key = self._overrides["api_key"] or (
            getattr(voyage_cfg, "api_key", None) if voyage_cfg else None
        )
        if isinstance(api_key, str) and api_key.strip():
            return api_key.strip()
        return None

    def _resolve_api_key(self) -> str:
        api_key = self._current_api_key()
        if not api_key:
            raise EmbeddingError("Voyage API key is not configured")
        return api_key

    def _resolve_model(self) -> str:
        voyage_cfg = getattr(config, "voyage", None)
        model = self.model or (
            getattr(voyage_cfg, "embedding_model", None) if voyage_cfg else None
        )
        if not isinstance(model, str) or not model.strip():
            raise EmbeddingError("Voyage embedding model is not configured")
        return model.strip()

    def _resolve_base_url(self) -> str:
        voyage_cfg = getattr(config, "voyage", None)
        base_url = (
            self._overrides["base_url"]
            or (getattr(voyage_cfg, "base_url", None) if voyage_cfg else None)
            or _DEFAULT_BASE_URL
        )
        return base_url.rstrip("/")

    def _resolve_output_dimension(self) -> int | None:
        if self._overrides["output_dimension"] is not None:
            return self._overrides["output_dimension"]
        voyage_cfg = getattr(config, "voyage", None)
        return getattr(voyage_cfg, "output_dimension", None) if voyage_cfg else None

    def _resolve_input_type(self) -> str | None:
        if self._overrides["input_type"] is not None:
            return self._overrides["input_type"]
        voyage_cfg = getattr(config, "voyage", None)
        return getattr(voyage_cfg, "input_type", None) if voyage_cfg else None

    @property
    def client(self) -> httpx.Client:
        """Lazily initialize a thread-safe, fork-safe httpx.Client."""
        pid = os.getpid()
        client = self._state["client"]
        if client is None or self._state["pid"] != pid:
            with self._lock:
                client = self._state["client"]
                if client is None or self._state["pid"] != pid:
                    self._resolve_api_key()
                    client = httpx.Client(timeout=self._overrides["timeout_seconds"])
                    self._state["client"] = client
                    self._state["pid"] = pid
        return client

    def close(self) -> None:
        """Close the underlying HTTP client if initialized."""
        with self._lock:
            client = self._state.get("client")
            self._state["client"] = None
            if client is not None:
                client.close()

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception(_is_transient_error),
        reraise=True,
    )
    def _embed_batch_with_retry(
        self,
        texts: list[str],
        expected_dimension: int | None = None,
    ) -> list[list[float]]:
        api_key = self._resolve_api_key()
        model = self._resolve_model()
        base_url = self._resolve_base_url()
        output_dim = self._resolve_output_dimension()
        input_type = self._resolve_input_type()

        body: dict[str, Any] = {"input": texts, "model": model}
        if output_dim is not None:
            body["output_dimension"] = output_dim
        if input_type is not None:
            body["input_type"] = input_type

        response = self.client.post(
            f"{base_url}/embeddings",
            json=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as exc:
            raise EmbeddingError("Voyage embedding response was not valid JSON") from exc

        return _extract_vectors(
            payload,
            expected_count=len(texts),
            expected_dimension=output_dim if output_dim is not None else expected_dimension,
        )

    def _run_batch(
        self,
        batch: list[str],
        expected_dimension: int | None = None,
    ) -> list[list[float]]:
        try:
            return self._embed_batch_with_retry(
                batch, expected_dimension=expected_dimension
            )
        except EmbeddingError:
            raise
        except RetryError as exc:
            last = exc.last_attempt.exception()
            safe = _sanitize_error_message(str(last), self._current_api_key())
            raise EmbeddingError(
                f"Voyage embedding failed after retries: {safe}"
            ) from last
        except Exception as exc:
            safe = _sanitize_error_message(str(exc), self._current_api_key())
            logger.error("Voyage embedding request failed: %s", safe)
            raise EmbeddingError(f"Voyage embedding request failed: {safe}") from exc

    def embed_text(self, text: str) -> list[float]:
        """Embed a single text and return its vector."""
        validated = _validate_text(text)
        return self._run_batch([validated])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts in batches, preserving input order."""
        if not texts:
            return []
        validated = [_validate_text(text) for text in texts]
        results: list[list[float]] = []
        inferred_dim: int | None = None
        batch_size = self._overrides["batch_size"]
        for start in range(0, len(validated), batch_size):
            batch = validated[start : start + batch_size]
            batch_vectors = self._run_batch(batch, expected_dimension=inferred_dim)
            if inferred_dim is None and batch_vectors:
                inferred_dim = len(batch_vectors[0])
            results.extend(batch_vectors)
        return results


_embeddings_voyage_client = VoyageEmbeddingsClient()
