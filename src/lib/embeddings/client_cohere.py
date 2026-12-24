"""Cohere embeddings client using httpx against the Cohere v2 embed API."""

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

_EMBED_TIMEOUT_SECONDS = 60.0
_MAX_BATCH_SIZE = 96
_COHERE_EMBED_URL = "https://api.cohere.com/v2/embed"
_TRANSIENT_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def _is_transient_error(exc: BaseException) -> bool:
    """Return True for network/timeout/rate-limit/5xx errors that should be retried."""
    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            httpx.ProtocolError,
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


def _validate_text(text: Any) -> str:
    """Validate that a single input text is a non-empty string."""
    if not isinstance(text, str) or not text.strip():
        raise EmbeddingError("Cohere embedding input text must be a non-empty string")
    return text


def _sanitize_error_message(message: str, api_key: str | None) -> str:
    """Redact configured API key if an upstream exception string echoes it."""
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


def _extract_vectors(
    response: httpx.Response,
    expected_count: int,
    expected_dimension: int | None = None,
) -> list[list[float]]:
    """Validate and extract finite, uniform-dimension float vectors from Cohere."""
    try:
        payload = response.json()
    except ValueError as exc:
        raise EmbeddingError("Cohere embedding response is not valid JSON") from exc

    embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
    vectors_raw = None
    if isinstance(embeddings, dict):
        vectors_raw = embeddings.get("float")
    elif isinstance(embeddings, list):
        # The v1-style response shape: a plain list of vectors.
        vectors_raw = embeddings

    if not isinstance(vectors_raw, (list, tuple)) or len(vectors_raw) != expected_count:
        actual = len(vectors_raw) if isinstance(vectors_raw, (list, tuple)) else None
        raise EmbeddingError(
            f"Cohere embedding response count mismatch: expected {expected_count}, got {actual}"
        )

    vectors: list[list[float]] = []
    resolved_dim = expected_dimension
    for index, values in enumerate(vectors_raw):
        if not isinstance(values, (list, tuple)) or not values:
            raise EmbeddingError(
                f"Cohere embedding item at index {index} is missing vector values"
            )
        vector: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingError(
                    f"Cohere embedding item at index {index} contains non-numeric value"
                )
            float_val = float(value)
            if not math.isfinite(float_val):
                raise EmbeddingError(
                    f"Cohere embedding item at index {index} contains non-finite value"
                )
            vector.append(float_val)
        if resolved_dim is None:
            resolved_dim = len(vector)
        elif len(vector) != resolved_dim:
            raise EmbeddingError(
                f"Cohere embedding dimension mismatch at index {index}: "
                f"expected {resolved_dim}, got {len(vector)}"
            )
        vectors.append(vector)

    return vectors


class CohereEmbeddingsClient(EmbeddingsClient):
    """Lazy, thread-safe, fork-safe Cohere embeddings client over httpx."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = _MAX_BATCH_SIZE,
        timeout_seconds: float = _EMBED_TIMEOUT_SECONDS,
    ):
        self._batch_size = _validate_positive_int("batch_size", batch_size)
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive number")
        self._timeout_seconds = float(timeout_seconds)

        cohere_cfg = getattr(config, "cohere", None)
        self._api_key = (
            api_key
            if api_key is not None
            else (getattr(cohere_cfg, "api_key", None) if cohere_cfg else None)
        )
        self.model = (
            model
            if model is not None
            else (getattr(cohere_cfg, "embedding_model", None) if cohere_cfg else None)
        )
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"client": None, "pid": os.getpid()}

    def _resolve_api_key(self) -> str:
        cohere_cfg = getattr(config, "cohere", None)
        api_key = self._api_key or (
            getattr(cohere_cfg, "api_key", None) if cohere_cfg else None
        )
        if not isinstance(api_key, str) or not api_key.strip():
            raise EmbeddingError("Cohere API key is not configured")
        return api_key.strip()

    def _current_api_key(self) -> str | None:
        cohere_cfg = getattr(config, "cohere", None)
        api_key = self._api_key or (
            getattr(cohere_cfg, "api_key", None) if cohere_cfg else None
        )
        if isinstance(api_key, str) and api_key.strip():
            return api_key.strip()
        return None

    def _resolve_model(self) -> str:
        cohere_cfg = getattr(config, "cohere", None)
        model = self.model or (
            getattr(cohere_cfg, "embedding_model", None) if cohere_cfg else None
        )
        if not isinstance(model, str) or not model.strip():
            raise EmbeddingError("Cohere embedding model is not configured")
        return model.strip()

    @property
    def client(self) -> httpx.Client:
        """Lazily initialize a thread-safe, fork-safe httpx client."""
        pid = os.getpid()
        client = self._state["client"]
        if client is None or self._state["pid"] != pid:
            with self._lock:
                client = self._state["client"]
                if client is None or self._state["pid"] != pid:
                    client = httpx.Client(timeout=self._timeout_seconds)
                    self._state["client"] = client
                    self._state["pid"] = pid
        return client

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
        model = self._resolve_model()
        response = self.client.post(
            _COHERE_EMBED_URL,
            headers={
                "Authorization": f"Bearer {self._resolve_api_key()}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "texts": texts,
                "input_type": "search_document",
                "embedding_types": ["float"],
            },
        )
        if response.status_code >= 400:
            # Raise so tenacity can classify transient statuses (429/5xx).
            response.read()
            raise httpx.HTTPStatusError(
                f"Cohere API returned HTTP {response.status_code}",
                request=response.request,
                response=response,
            )
        return _extract_vectors(
            response,
            expected_count=len(texts),
            expected_dimension=expected_dimension,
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
                f"Cohere embedding failed after retries: {safe}"
            ) from last
        except Exception as exc:
            safe = _sanitize_error_message(str(exc), self._current_api_key())
            logger.error("Cohere embedding request failed: %s", safe)
            raise EmbeddingError(f"Cohere embedding request failed: {safe}") from exc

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
        for start in range(0, len(validated), self._batch_size):
            batch = validated[start : start + self._batch_size]
            batch_vectors = self._run_batch(batch, expected_dimension=inferred_dim)
            if inferred_dim is None and batch_vectors:
                inferred_dim = len(batch_vectors[0])
            results.extend(batch_vectors)
        return results


_embeddings_cohere_client = CohereEmbeddingsClient()
