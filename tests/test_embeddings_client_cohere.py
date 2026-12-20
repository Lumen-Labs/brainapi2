"""Unit tests for Cohere embeddings client and configuration."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.config import Config, CohereConfig
from src.lib.embeddings import client_cohere as cohere_mod
from src.lib.embeddings.client import EmbeddingError
from src.lib.embeddings.client_cohere import (
    CohereEmbeddingsClient,
    _embeddings_cohere_client,
)


def _make_response(
    vectors: list[list[float]], status_code: int = 200
) -> httpx.Response:
    payload = {"embeddings": {"float": vectors}, "response_type": "embeddings_floats"}
    request = httpx.Request("POST", "https://api.cohere.com/v2/embed")
    return httpx.Response(
        status_code,
        headers={"content-type": "application/json"},
        content=json.dumps(payload).encode(),
        request=request,
    )


def _make_error_response(status_code: int, message: str = "failure") -> httpx.Response:
    request = httpx.Request("POST", "https://api.cohere.com/v2/embed")
    return httpx.Response(
        status_code,
        headers={"content-type": "application/json"},
        content=json.dumps({"message": message}).encode(),
        request=request,
    )


def _load_build_embeddings():
    """Load _build_embeddings from src/core/instances.py with mocked adapters."""
    instances_path = Path(__file__).resolve().parents[1] / "src/core/instances.py"
    spec = importlib.util.spec_from_file_location("_test_instances", instances_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    stub_modules = {
        "src.adapters.cache": SimpleNamespaceStub(CacheAdapter=MagicMock),
        "src.adapters.crawler": SimpleNamespaceStub(CrawlerAdapter=MagicMock),
        "src.adapters.data": SimpleNamespaceStub(DataAdapter=MagicMock),
        "src.adapters.embeddings": SimpleNamespaceStub(
            EmbeddingsAdapter=MagicMock, VectorStoreAdapter=MagicMock
        ),
        "src.adapters.graph": SimpleNamespaceStub(GraphAdapter=MagicMock),
        "src.adapters.llm": SimpleNamespaceStub(
            LLMAdapter=lambda *_a, **_kw: MagicMock()
        ),
        "src.lib.redis.client": SimpleNamespaceStub(_redis_client=MagicMock()),
        "src.lib.llm.client_ollama": SimpleNamespaceStub(
            _llm_small_client=MagicMock(), _llm_large_client=MagicMock()
        ),
        "src.lib.embeddings.client_ollama": SimpleNamespaceStub(
            _embeddings_ollama_client=MagicMock()
        ),
        "src.lib.embeddings.client_small": SimpleNamespaceStub(
            _embeddings_small_client=MagicMock()
        ),
        "src.lib.neo4j.client": SimpleNamespaceStub(_neo4j_client=MagicMock()),
        "src.lib.mongo.client": SimpleNamespaceStub(_mongo_client=MagicMock()),
        "src.lib.milvus.client": SimpleNamespaceStub(_milvus_client=MagicMock()),
        "src.lib.crawler.client_lumen": SimpleNamespaceStub(LumenCrawlerClient=MagicMock),
    }
    with patch.dict(sys.modules, stub_modules):
        spec.loader.exec_module(module)
    return module._build_embeddings  # pylint: disable=protected-access


class SimpleNamespaceStub(dict):
    """dict subclass usable as a sys.modules stub namespace."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc


def _base_env(**overrides: str) -> dict[str, str]:
    env = {
        "BRAINPAT_TOKEN": "test-token",
        "MODELS_MODE": "local",
        "EMBEDDINGS_LOCAL_MODEL": "local-model",
        "EMBEDDINGS_SMALL_MODEL": "small-model",
        "EMBEDDING_NODES_DIMENSION": "3",
        "EMBEDDING_TRIPLETS_DIMENSION": "3",
        "EMBEDDING_OBSERVATIONS_DIMENSION": "3",
        "EMBEDDING_DATA_DIMENSION": "3",
        "EMBEDDING_RELATIONSHIPS_DIMENSION": "3",
        "VECTOR_TABLE_SUFFIX": "",
        "REDIS_HOST": "localhost",
        "REDIS_PORT": "6379",
        "NEO4J_HOST": "localhost",
        "NEO4J_PORT": "7687",
        "NEO4J_USERNAME": "neo4j",
        "NEO4J_PASSWORD": "test-password",
        "MILVUS_HOST": "localhost",
        "MILVUS_PORT": "19530",
        "MONGO_CONNECTION_STRING": "mongodb://localhost:27017",
        "POSTGRES_HOST": "localhost",
        "POSTGRES_PORT": "5432",
        "POSTGRES_USERNAME": "postgres",
        "POSTGRES_PASSWORD": "test-password",
        "CELERY_WORKER_CONCURRENCY": "1",
        "OLLAMA_HOST": "localhost",
        "OLLAMA_PORT": "11434",
        "OLLAMA_LLM_SMALL_MODEL": "small",
        "OLLAMA_LLM_LARGE_MODEL": "large",
    }
    env.update(overrides)
    return env


def _client_with_http(fake_http, **kwargs) -> CohereEmbeddingsClient:
    defaults = {"api_key": "test-key", "model": "embed-english-v3.0"}
    defaults.update(kwargs)
    client = CohereEmbeddingsClient(**defaults)
    client._state["client"] = fake_http  # pylint: disable=protected-access
    return client


class TestCohereEmbeddingsClient:
    """Offline unit tests for CohereEmbeddingsClient."""

    def test_empty_texts_returns_empty_list_without_api_call(self):
        """Empty input list returns [] without initializing the httpx client."""
        with patch.object(cohere_mod.httpx, "Client") as mock_client_cls:
            client = CohereEmbeddingsClient(
                api_key="test-key", model="embed-english-v3.0"
            )
            result = client.embed_texts([])
            assert isinstance(result, list)
            assert not result
            mock_client_cls.assert_not_called()

    @pytest.mark.parametrize("bad_text", ["", "   ", "\n\t", None, 123])
    def test_invalid_single_text_raises_embedding_error(self, bad_text):
        """Blank or non-string single inputs raise EmbeddingError before any API call."""
        fake = MagicMock()
        client = _client_with_http(fake, api_key="test-key", model="embed-v4.0")
        with pytest.raises(EmbeddingError, match="non-empty string"):
            client.embed_text(bad_text)
        fake.post.assert_not_called()

    def test_embed_text_single_success_and_request_kwargs(self):
        """A single text is posted to the v2 embed endpoint with Bearer auth."""
        fake = MagicMock()
        fake.post.return_value = _make_response([[0.42, 0.58]])
        client = _client_with_http(fake)

        result = client.embed_text("hello")

        assert result == [0.42, 0.58]
        fake.post.assert_called_once()
        kwargs = fake.post.call_args.kwargs
        assert kwargs["headers"]["Authorization"] == "Bearer test-key"
        assert kwargs["json"] == {
            "model": "embed-english-v3.0",
            "texts": ["hello"],
            "input_type": "search_document",
            "embedding_types": ["float"],
        }

    def test_embed_texts_multiple_preserves_order(self):
        """Multiple texts keep their input order across the response vectors."""
        fake = MagicMock()
        fake.post.return_value = _make_response([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        client = _client_with_http(fake)

        result = client.embed_texts(["a", "b", "c"])

        assert result == [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]

    def test_embed_texts_splits_batches_and_preserves_order(self):
        """Texts beyond the batch limit are split into multiple requests."""
        fake = MagicMock()
        fake.post.side_effect = [
            _make_response([[0.1], [0.2]]),
            _make_response([[0.3]]),
        ]
        client = _client_with_http(fake, batch_size=2)

        result = client.embed_texts(["a", "b", "c"])

        assert result == [[0.1], [0.2], [0.3]]
        assert fake.post.call_count == 2
        second_batch = fake.post.call_args_list[1].kwargs["json"]["texts"]
        assert second_batch == ["c"]

    def test_embed_texts_respects_default_96_item_batch_limit(self):
        """The default batch size matches Cohere's per-request text limit."""
        assert cohere_mod._MAX_BATCH_SIZE == 96
        fake = MagicMock()
        fake.post.return_value = _make_response([[0.1]])
        client = _client_with_http(fake)
        assert client._batch_size == 96  # pylint: disable=protected-access

    @pytest.mark.parametrize(
        "transient_exc",
        [
            httpx.ConnectError("connection reset"),
            httpx.ReadTimeout("read timed out"),
            httpx.HTTPStatusError(
                "too many requests",
                request=httpx.Request("POST", "https://api.cohere.com/v2/embed"),
                response=_make_error_response(429, "rate limited"),
            ),
            httpx.HTTPStatusError(
                "unavailable",
                request=httpx.Request("POST", "https://api.cohere.com/v2/embed"),
                response=_make_error_response(503, "unavailable"),
            ),
        ],
    )
    def test_transient_errors_retry_then_succeed(self, transient_exc):
        """Transient network, timeout, 429, and 5xx errors are retried and succeed."""
        fake = MagicMock()
        fake.post.side_effect = [transient_exc, _make_response([[0.42, 0.58]])]

        with patch("time.sleep"):
            client = _client_with_http(fake)
            result = client.embed_text("retry me")

        assert result == [0.42, 0.58]
        assert fake.post.call_count == 2

    def test_transient_error_exhausting_retries_raises_embedding_error(self):
        """Exhausting all retry attempts raises EmbeddingError."""
        fake = MagicMock()
        fake.post.side_effect = httpx.ConnectError("down")

        with patch("time.sleep"):
            client = _client_with_http(fake)
            with pytest.raises(EmbeddingError, match="Cohere embedding"):
                client.embed_text("always fails")

        assert fake.post.call_count == 5

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    def test_permanent_client_errors_do_not_retry(self, status_code):
        """Non-retryable 4xx API errors fail fast with EmbeddingError."""
        fake = MagicMock()
        fake.post.return_value = _make_error_response(status_code, "permanent failure")

        client = _client_with_http(fake)
        with pytest.raises(EmbeddingError):
            client.embed_text("bad request")

        assert fake.post.call_count == 1

    @pytest.mark.parametrize(
        "raw_payload",
        [
            b'{"embeddings": {"float": []}}',
            b'{"embeddings": {}}',
            b'{"embeddings": null}',
            b'{"unexpected": true}',
            b'not json at all',
        ],
    )
    def test_malformed_response_raises_embedding_error_without_retry(
        self, raw_payload
    ):
        """Malformed embedding payloads raise EmbeddingError without retrying."""
        request = httpx.Request("POST", "https://api.cohere.com/v2/embed")
        response = httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=raw_payload,
            request=request,
        )
        fake = MagicMock()
        fake.post.return_value = response

        client = _client_with_http(fake)
        with pytest.raises(EmbeddingError):
            client.embed_text("hello")

        assert fake.post.call_count == 1

    def test_fork_resets_cached_client(self):
        """A PID change after fork recreates the underlying httpx.Client."""
        first_http = MagicMock()
        second_http = MagicMock()

        with (
            patch.object(
                cohere_mod.httpx, "Client", side_effect=[first_http, second_http]
            ) as mock_client_cls,
            patch.object(
                cohere_mod.os, "getpid", side_effect=[100, 100, 200, 200]
            ),
        ):
            client = CohereEmbeddingsClient(
                api_key="test-key", model="embed-english-v3.0"
            )
            assert client.client is first_http
            assert client.client is second_http

        assert mock_client_cls.call_count == 2

    def test_missing_api_key_or_model_at_runtime_raises_embedding_error(self):
        """Missing runtime API key or model raises EmbeddingError."""
        with patch.object(cohere_mod, "config", {"cohere": None}):
            no_key_client = CohereEmbeddingsClient(
                api_key="", model="embed-english-v3.0"
            )
            with pytest.raises(EmbeddingError, match="Cohere API key is not configured"):
                no_key_client.embed_text("hello")

            no_model_client = CohereEmbeddingsClient(api_key="test-key", model="")
            with pytest.raises(
                EmbeddingError, match="Cohere embedding model is not configured"
            ):
                no_model_client.embed_text("hello")

    def test_invalid_constructor_limits_raise_value_error(self):
        """Non-positive batch_size or timeout_seconds raises ValueError."""
        with pytest.raises(ValueError, match="batch_size"):
            CohereEmbeddingsClient(
                api_key="test-key", model="embed-english-v3.0", batch_size=0
            )
        with pytest.raises(ValueError, match="timeout_seconds"):
            CohereEmbeddingsClient(
                api_key="test-key", model="embed-english-v3.0", timeout_seconds=0
            )


class TestCohereConfigValidation:
    """Startup configuration validation and factory tests for EMBEDDINGS_PROVIDER=cohere."""

    def test_valid_cohere_embeddings_config_loads(self):
        """EMBEDDINGS_PROVIDER=cohere loads CohereConfig with key and model."""
        env = _base_env(
            EMBEDDINGS_PROVIDER="cohere",
            COHERE_API_KEY="co-test",
            COHERE_EMBEDDING_MODEL="embed-english-v3.0",
        )
        with patch.dict(os.environ, env, clear=True):
            cfg = Config()

        assert cfg.embeddings_provider == "cohere"
        assert cfg.cohere is not None
        assert cfg.cohere.api_key == "co-test"
        assert cfg.cohere.embedding_model == "embed-english-v3.0"

    def test_missing_api_key_raises_value_error(self):
        """Missing COHERE_API_KEY raises a clear ValueError at startup."""
        env = _base_env(
            EMBEDDINGS_PROVIDER="cohere",
            COHERE_EMBEDDING_MODEL="embed-english-v3.0",
        )
        with (
            patch.dict(os.environ, env, clear=True),
            pytest.raises(ValueError, match="Cohere API key is not set"),
        ):
            Config()

    def test_missing_embedding_model_raises_value_error_no_default(self):
        """Missing COHERE_EMBEDDING_MODEL raises ValueError (no silent default model)."""
        env = _base_env(
            EMBEDDINGS_PROVIDER="cohere",
            COHERE_API_KEY="co-test",
        )
        with (
            patch.dict(os.environ, env, clear=True),
            pytest.raises(ValueError, match="Cohere embedding model is not set"),
        ):
            Config()

    def test_other_embeddings_providers_do_not_require_cohere_config(self):
        """Other providers leave config.cohere as None and stay unaffected."""
        env = _base_env(EMBEDDINGS_PROVIDER="ollama")
        with patch.dict(os.environ, env, clear=True):
            cfg = Config()

        assert cfg.embeddings_provider == "ollama"
        assert cfg.cohere is None

    def test_cohere_config_direct_validation(self):
        """Whitespace-only COHERE_API_KEY is rejected by validate_embeddings."""
        with (
            patch.dict(
                os.environ,
                {
                    "COHERE_API_KEY": "   ",
                    "COHERE_EMBEDDING_MODEL": "embed-english-v3.0",
                },
                clear=True,
            ),
            pytest.raises(ValueError, match="Cohere API key is not set"),
        ):
            CohereConfig().validate_embeddings()

    def test_build_embeddings_returns_cohere_client(self):
        """_build_embeddings('cohere') returns the registered CohereEmbeddingsClient."""
        build_embeddings = _load_build_embeddings()
        client = build_embeddings("cohere")
        assert client is _embeddings_cohere_client
        assert isinstance(client, CohereEmbeddingsClient)


class TestCohereProductionHardening:
    """Tests for NaN/Inf rejection, dimension consistency, and redaction."""

    def test_rejects_non_finite_vector_values(self):
        """NaN and Inf floats must be rejected before polluting vector stores."""
        fake = MagicMock()
        fake.post.return_value = _make_response([[0.1, float("nan"), 0.3]])
        client = _client_with_http(fake)
        with pytest.raises(EmbeddingError, match="non-finite"):
            client.embed_text("hello")

    def test_rejects_inconsistent_dimensions_within_batch(self):
        """Mixed vector lengths within a single batch raise EmbeddingError."""
        fake = MagicMock()
        fake.post.return_value = _make_response([[0.1, 0.2, 0.3], [0.4, 0.5]])
        client = _client_with_http(fake)
        with pytest.raises(EmbeddingError, match="dimension mismatch"):
            client.embed_texts(["a", "b"])

    def test_rejects_dimension_drift_across_chunks(self):
        """Vector length changing between batch chunks raises EmbeddingError."""
        fake = MagicMock()
        fake.post.side_effect = [
            _make_response([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            _make_response([[0.7, 0.8]]),
        ]
        client = _client_with_http(fake, batch_size=2)
        with pytest.raises(EmbeddingError, match="dimension mismatch"):
            client.embed_texts(["a", "b", "c"])

    def test_redacts_api_key_in_error_messages(self):
        """Configured API key must never leak in raised EmbeddingError messages."""
        secret = "co-super-secret-key-98765"
        fake = MagicMock()
        fake.post.side_effect = RuntimeError(f"upstream failed with key={secret}")
        client = _client_with_http(fake, api_key=secret)
        with pytest.raises(EmbeddingError) as exc_info:
            client.embed_text("hello")
        assert secret not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"batch_size": True},
            {"timeout_seconds": -1},
            {"timeout_seconds": 0},
            {"timeout_seconds": True},
        ],
    )
    def test_init_rejects_invalid_numeric_arguments(self, kwargs):
        """Constructor rejects non-positive or boolean numeric configuration."""
        with pytest.raises(ValueError):
            CohereEmbeddingsClient(
                api_key="test-key",
                model="embed-english-v3.0",
                **kwargs,
            )
