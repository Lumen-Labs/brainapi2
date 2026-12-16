"""Gemini API (API-key) embeddings client using google-genai."""

import logging
import math
import os
import threading
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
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

_EMBED_TIMEOUT_MS = 60_000
_MAX_BATCH_SIZE = 100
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
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _TRANSIENT_HTTP_STATUS_CODES
    return False


def _validate_positive_int(name: str, value: Any) -> int:
    """Validate that a numeric parameter is a strictly positive int (not bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_text(text: Any) -> str:
    """Validate that a single input text is a non-empty string."""
    if not isinstance(text, str) or not text.strip():
        raise EmbeddingError("Gemini embedding input text must be a non-empty string")
    return text


def _sanitize_error_message(message: str, api_key: str | None) -> str:
    """Redact configured API key if an upstream exception string echoes it."""
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


def _extract_vectors(
    response: Any,
    expected_count: int,
    expected_dimension: int | None = None,
) -> list[list[float]]:
    """Validate and extract finite, uniform-dimension float vectors from Gemini."""
    embeddings = getattr(response, "embeddings", None)
    if not isinstance(embeddings, (list, tuple)) or len(embeddings) != expected_count:
        actual = len(embeddings) if isinstance(embeddings, (list, tuple)) else None
        raise EmbeddingError(
            f"Gemini embedding response count mismatch: expected {expected_count}, got {actual}"
        )

    vectors: list[list[float]] = []
    resolved_dim = expected_dimension
    for index, item in enumerate(embeddings):
        values = getattr(item, "values", None)
        if not isinstance(values, (list, tuple)) or not values:
            raise EmbeddingError(
                f"Gemini embedding item at index {index} is missing vector values"
            )
        vector: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingError(
                    f"Gemini embedding item at index {index} contains non-numeric value"
                )
            float_val = float(value)
            if not math.isfinite(float_val):
                raise EmbeddingError(
                    f"Gemini embedding item at index {index} contains non-finite value"
                )
            vector.append(float_val)
        if resolved_dim is None:
            resolved_dim = len(vector)
        elif len(vector) != resolved_dim:
            raise EmbeddingError(
                f"Gemini embedding dimension mismatch at index {index}: "
                f"expected {resolved_dim}, got {len(vector)}"
            )
        vectors.append(vector)

    return vectors


def _l2_normalize(vector: list[float], index: int = 0) -> list[float]:
    """Return ``vector`` scaled to unit L2 length; raise on a zero-length vector."""
    norm = math.sqrt(math.fsum(v * v for v in vector))
    if norm == 0.0 or not math.isfinite(norm):
        raise EmbeddingError(
            f"Gemini embedding item at index {index} has zero length and "
            "cannot be normalized"
        )
    return [v / norm for v in vector]


class GeminiEmbeddingsClient(EmbeddingsClient):
    """Lazy, thread-safe, fork-safe Gemini Developer API embeddings client."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        output_dimensionality: int | None = None,
        batch_size: int = _MAX_BATCH_SIZE,
        timeout_ms: int = _EMBED_TIMEOUT_MS,
    ):
        self._batch_size = _validate_positive_int("batch_size", batch_size)
        self._timeout_ms = _validate_positive_int("timeout_ms", timeout_ms)
        if output_dimensionality is not None:
            output_dimensionality = _validate_positive_int(
                "output_dimensionality", output_dimensionality
            )

        gemini_cfg = getattr(config, "gemini", None)
        self._api_key = (
            api_key
            if api_key is not None
            else (getattr(gemini_cfg, "api_key", None) if gemini_cfg else None)
        )
        self.model = (
            model
            if model is not None
            else (getattr(gemini_cfg, "embedding_model", None) if gemini_cfg else None)
        )
        self._output_dimensionality = (
            output_dimensionality
            if output_dimensionality is not None
            else (
                getattr(gemini_cfg, "output_dimensionality", None)
                if gemini_cfg
                else None
            )
        )
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"client": None, "pid": os.getpid()}

    def _resolve_api_key(self) -> str:
        gemini_cfg = getattr(config, "gemini", None)
        api_key = self._api_key or (
            getattr(gemini_cfg, "api_key", None) if gemini_cfg else None
        )
        if not isinstance(api_key, str) or not api_key.strip():
            raise EmbeddingError("Gemini API key is not configured")
        return api_key.strip()

    def _current_api_key(self) -> str | None:
        gemini_cfg = getattr(config, "gemini", None)
        api_key = self._api_key or (
            getattr(gemini_cfg, "api_key", None) if gemini_cfg else None
        )
        if isinstance(api_key, str) and api_key.strip():
            return api_key.strip()
        return None

    def _resolve_model(self) -> str:
        gemini_cfg = getattr(config, "gemini", None)
        model = self.model or (
            getattr(gemini_cfg, "embedding_model", None) if gemini_cfg else None
        )
        if not isinstance(model, str) or not model.strip():
            raise EmbeddingError("Gemini embedding model is not configured")
        return model.strip()

    def _resolve_output_dimensionality(self) -> int | None:
        if self._output_dimensionality is not None:
            return self._output_dimensionality
        gemini_cfg = getattr(config, "gemini", None)
        return (
            getattr(gemini_cfg, "output_dimensionality", None) if gemini_cfg else None
        )

    @property
    def client(self) -> genai.Client:
        """Lazily initialize a thread-safe, fork-safe Gemini API client."""
        pid = os.getpid()
        client = self._state["client"]
        if client is None or self._state["pid"] != pid:
            with self._lock:
                client = self._state["client"]
                if client is None or self._state["pid"] != pid:
                    api_key = self._resolve_api_key()
                    client = genai.Client(
                        api_key=api_key,
                        vertexai=False,
                        http_options=genai_types.HttpOptions(timeout=self._timeout_ms),
                    )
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
        output_dim = self._resolve_output_dimensionality()
        kwargs: dict[str, Any] = {"model": model, "contents": texts}
        if output_dim is not None:
            kwargs["config"] = genai_types.EmbedContentConfig(
                output_dimensionality=output_dim
            )
        response = self.client.models.embed_content(**kwargs)
        vectors = _extract_vectors(
            response,
            expected_count=len(texts),
            expected_dimension=output_dim if output_dim is not None else expected_dimension,
        )
        if output_dim is not None:
            # Truncated (Matryoshka) vectors are no longer unit length.
            vectors = [_l2_normalize(vec, i) for i, vec in enumerate(vectors)]
        return vectors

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
                f"Gemini embedding failed after retries: {safe}"
            ) from last
        except Exception as exc:
            safe = _sanitize_error_message(str(exc), self._current_api_key())
            logger.error("Gemini embedding request failed: %s", safe)
            raise EmbeddingError(f"Gemini embedding request failed: {safe}") from exc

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


_embeddings_gemini_client = GeminiEmbeddingsClient()
