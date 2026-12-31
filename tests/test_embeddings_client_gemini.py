"""Unit tests for Gemini API embeddings client and configuration."""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from src.config import Config, GeminiConfig
from src.lib.embeddings import client_gemini as gemini_mod
from src.lib.embeddings.client import EmbeddingError
from src.lib.embeddings.client_gemini import (
    GeminiEmbeddingsClient,
    _embeddings_gemini_client,
)


def _make_response(vectors: list[list[float]]) -> SimpleNamespace:
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=vec) for vec in vectors]
    )


def _load_build_embeddings():
    """Load _build_embeddings from src/core/instances.py with mocked adapters."""
    instances_path = Path(__file__).resolve().parents[1] / "src/core/instances.py"
    spec = importlib.util.spec_from_file_location("_test_instances", instances_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    stub_modules = {
        "src.adapters.cache": SimpleNamespace(CacheAdapter=MagicMock),
        "src.adapters.crawler": SimpleNamespace(CrawlerAdapter=MagicMock),
        "src.adapters.data": SimpleNamespace(DataAdapter=MagicMock),
        "src.adapters.embeddings": SimpleNamespace(
            EmbeddingsAdapter=MagicMock, VectorStoreAdapter=MagicMock
        ),
        "src.adapters.graph": SimpleNamespace(GraphAdapter=MagicMock),
        "src.adapters.llm": SimpleNamespace(LLMAdapter=lambda *_a, **_kw: MagicMock()),
        "src.lib.redis.client": SimpleNamespace(_redis_client=MagicMock()),
        "src.lib.llm.client_ollama": SimpleNamespace(
            _llm_small_client=MagicMock(), _llm_large_client=MagicMock()
        ),
        "src.lib.embeddings.client_ollama": SimpleNamespace(
            _embeddings_ollama_client=MagicMock()
        ),
        "src.lib.embeddings.client_small": SimpleNamespace(
            _embeddings_small_client=MagicMock()
        ),
        "src.lib.neo4j.client": SimpleNamespace(_neo4j_client=MagicMock()),
        "src.lib.mongo.client": SimpleNamespace(_mongo_client=MagicMock()),
        "src.lib.milvus.client": SimpleNamespace(_milvus_client=MagicMock()),
        "src.lib.crawler.client_lumen": SimpleNamespace(LumenCrawlerClient=MagicMock),
    }
    with patch.dict(sys.modules, stub_modules):
        spec.loader.exec_module(module)
    return module._build_embeddings  # pylint: disable=protected-access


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


class TestGeminiEmbeddingsClient:
    """Offline unit tests for GeminiEmbeddingsClient."""

    def test_empty_texts_returns_empty_list_without_api_call(self):
        """Empty input list returns [] without initializing the SDK client."""
        with patch.object(gemini_mod.genai, "Client") as mock_client_cls:
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            result = client.embed_texts([])
            assert isinstance(result, list)
            assert not result
            mock_client_cls.assert_not_called()

    @pytest.mark.parametrize("bad_text", ["", "   ", "\n\t", None, 123])
    def test_invalid_single_text_raises_embedding_error(self, bad_text):
        """Blank or non-string single inputs raise EmbeddingError before any API call."""
        with patch.object(gemini_mod.genai, "Client") as mock_client_cls:
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            with pytest.raises(EmbeddingError, match="non-empty string"):
                client.embed_text(bad_text)  # type: ignore[arg-type]
            mock_client_cls.assert_not_called()

    def test_invalid_item_in_batch_raises_before_api_call(self):
        """A blank element inside a batch raises EmbeddingError before any API call."""
        with patch.object(gemini_mod.genai, "Client") as mock_client_cls:
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            with pytest.raises(EmbeddingError, match="non-empty string"):
                client.embed_texts(["valid text", "   "])
            mock_client_cls.assert_not_called()

    def test_embed_text_single_success_and_sdk_kwargs(self):
        """Single text embedding lazily builds an API-key client (vertexai=False)."""
        sdk_client = MagicMock()
        sdk_client.models.embed_content.return_value = _make_response([[0.1, 0.2, 0.3]])

        with patch.object(
            gemini_mod.genai, "Client", return_value=sdk_client
        ) as mock_client_cls:
            client = GeminiEmbeddingsClient(
                api_key="AIza-test-key", model="gemini-embedding-001"
            )
            mock_client_cls.assert_not_called()

            result = client.embed_text("hello world")

        assert result == [0.1, 0.2, 0.3]
        mock_client_cls.assert_called_once()
        client_kwargs = mock_client_cls.call_args.kwargs
        assert client_kwargs["api_key"] == "AIza-test-key"
        assert client_kwargs["vertexai"] is False
        assert isinstance(client_kwargs["http_options"], genai_types.HttpOptions)
        assert client_kwargs["http_options"].timeout == 60_000

        sdk_client.models.embed_content.assert_called_once_with(
            model="gemini-embedding-001",
            contents=["hello world"],
        )

    def test_embed_texts_multiple_preserves_order(self):
        """Multiple texts return vectors in exact input order."""
        sdk_client = MagicMock()
        sdk_client.models.embed_content.return_value = _make_response(
            [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
        )

        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client):
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            result = client.embed_texts(["alpha", "beta", "gamma"])

        assert result == [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
        sdk_client.models.embed_content.assert_called_once_with(
            model="gemini-embedding-001",
            contents=["alpha", "beta", "gamma"],
        )

    def test_embed_texts_splits_batches_and_preserves_order(self):
        """Large text lists are chunked by batch_size while preserving input order."""
        sdk_client = MagicMock()
        seen_batches: list[list[str]] = []

        def fake_embed_content(*, model, contents, **_kwargs):
            assert model == "gemini-embedding-001"
            seen_batches.append(list(contents))
            return _make_response([[float(text.split("-")[1])] for text in contents])

        sdk_client.models.embed_content.side_effect = fake_embed_content

        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client):
            client = GeminiEmbeddingsClient(
                api_key="test-key",
                model="gemini-embedding-001",
                batch_size=3,
            )
            texts = [f"item-{i}" for i in range(8)]
            result = client.embed_texts(texts)

        assert [len(batch) for batch in seen_batches] == [3, 3, 2]
        assert result == [[float(i)] for i in range(8)]

    def test_embed_texts_respects_default_100_item_batch_limit(self):
        """Default batch size splits >100 inputs into <=100-item API requests."""
        sdk_client = MagicMock()
        batch_sizes: list[int] = []

        def fake_embed_content(*, contents, **_kwargs):
            batch_sizes.append(len(contents))
            return _make_response([[float(idx)] for idx in range(len(contents))])

        sdk_client.models.embed_content.side_effect = fake_embed_content

        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client):
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            texts = [f"doc-{i}" for i in range(205)]
            result = client.embed_texts(texts)

        assert batch_sizes == [100, 100, 5]
        assert len(result) == 205

    def test_output_dimensionality_passed_and_validated(self):
        """Configured output_dimensionality is forwarded in EmbedContentConfig."""
        sdk_client = MagicMock()
        sdk_client.models.embed_content.return_value = _make_response([[0.1, 0.2]])

        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client):
            client = GeminiEmbeddingsClient(
                api_key="test-key",
                model="gemini-embedding-001",
                output_dimensionality=2,
            )
            result = client.embed_text("hello")

        norm = math.sqrt(0.1**2 + 0.2**2)
        assert result == pytest.approx([0.1 / norm, 0.2 / norm])
        call_kwargs = sdk_client.models.embed_content.call_args.kwargs
        assert isinstance(call_kwargs["config"], genai_types.EmbedContentConfig)
        assert call_kwargs["config"].output_dimensionality == 2

    def test_truncated_vectors_are_l2_normalized_and_keep_direction(self):
        """Vectors are unit length, same direction, and order is preserved across batches."""
        raw = [[3.0, 4.0], [1.0, 1.0], [0.0, 5.0]]
        sdk_client = MagicMock()
        sdk_client.models.embed_content.side_effect = [
            _make_response(raw[:2]),
            _make_response(raw[2:]),
        ]
        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client):
            client = GeminiEmbeddingsClient(
                api_key="test-key",
                model="gemini-embedding-001",
                output_dimensionality=2,
                batch_size=2,
            )
            result = client.embed_texts(["a", "b", "c"])

        assert len(result) == 3
        for out, orig in zip(result, raw):
            assert math.sqrt(sum(v * v for v in out)) == pytest.approx(1.0, abs=1e-6)
            dot = sum(a * b for a, b in zip(out, orig))
            orig_norm = math.sqrt(sum(v * v for v in orig))
            assert dot / orig_norm == pytest.approx(1.0, abs=1e-6)
        assert result[0] == pytest.approx([0.6, 0.8])

    def test_already_unit_vector_unchanged_with_output_dimensionality(self):
        sdk_client = MagicMock()
        sdk_client.models.embed_content.return_value = _make_response([[0.6, 0.8]])
        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client):
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001", output_dimensionality=2
            )
            assert client.embed_text("x") == pytest.approx([0.6, 0.8], abs=1e-9)

    def test_vectors_not_normalized_without_output_dimensionality(self):
        sdk_client = MagicMock()
        sdk_client.models.embed_content.return_value = _make_response([[3.0, 4.0]])
        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client), patch.object(
            gemini_mod.config, "gemini", None, create=True
        ):
            client = GeminiEmbeddingsClient(api_key="test-key", model="gemini-embedding-001")
            assert client.embed_text("x") == [3.0, 4.0]

    def test_zero_vector_with_output_dimensionality_raises_embedding_error(self):
        sdk_client = MagicMock()
        sdk_client.models.embed_content.return_value = _make_response([[0.0, 0.0]])
        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client):
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001", output_dimensionality=2
            )
            with pytest.raises(EmbeddingError, match="zero length"):
                client.embed_text("x")

    def test_output_dimensionality_mismatch_raises_embedding_error(self):
        """Returned vector length differing from output_dimensionality raises EmbeddingError."""
        sdk_client = MagicMock()
        sdk_client.models.embed_content.return_value = _make_response([[0.1, 0.2, 0.3]])

        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client):
            client = GeminiEmbeddingsClient(
                api_key="test-key",
                model="gemini-embedding-001",
                output_dimensionality=2,
            )
            with pytest.raises(EmbeddingError, match="dimension mismatch"):
                client.embed_text("hello")

    @pytest.mark.parametrize(
        "transient_exc",
        [
            httpx.ConnectError("connection reset"),
            httpx.ReadTimeout("read timed out"),
            genai_errors.ServerError(503, {"error": {"message": "unavailable"}}),
            genai_errors.ClientError(429, {"error": {"message": "rate limited"}}),
        ],
    )
    def test_transient_errors_retry_then_succeed(self, transient_exc):
        """Transient network, timeout, 429, and 5xx errors are retried and succeed."""
        sdk_client = MagicMock()
        sdk_client.models.embed_content.side_effect = [
            transient_exc,
            _make_response([[0.42, 0.58]]),
        ]

        with (
            patch.object(gemini_mod.genai, "Client", return_value=sdk_client),
            patch("time.sleep"),
        ):
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            result = client.embed_text("retry me")

        assert result == [0.42, 0.58]
        assert sdk_client.models.embed_content.call_count == 2

    def test_transient_error_exhausting_retries_raises_embedding_error(self):
        """Exhausting all retry attempts raises EmbeddingError."""
        sdk_client = MagicMock()
        sdk_client.models.embed_content.side_effect = httpx.ConnectError("down")

        with (
            patch.object(gemini_mod.genai, "Client", return_value=sdk_client),
            patch("time.sleep"),
        ):
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            with pytest.raises(EmbeddingError, match="Gemini embedding request failed"):
                client.embed_text("always fails")

        assert sdk_client.models.embed_content.call_count == 5

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    def test_permanent_client_errors_do_not_retry(self, status_code):
        """Non-retryable 4xx API errors fail fast with EmbeddingError."""
        sdk_client = MagicMock()
        sdk_client.models.embed_content.side_effect = genai_errors.ClientError(
            status_code, {"error": {"message": "permanent failure"}}
        )

        with (
            patch.object(gemini_mod.genai, "Client", return_value=sdk_client),
            patch("time.sleep"),
        ):
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            with pytest.raises(EmbeddingError):
                client.embed_text("bad request")

        assert sdk_client.models.embed_content.call_count == 1

    @pytest.mark.parametrize(
        "bad_response",
        [
            SimpleNamespace(embeddings=None),
            SimpleNamespace(embeddings=[]),
            SimpleNamespace(embeddings=[SimpleNamespace(values=None)]),
            SimpleNamespace(embeddings=[SimpleNamespace(values=[])]),
            SimpleNamespace(embeddings=[SimpleNamespace(values=["not-a-float"])]),
            SimpleNamespace(embeddings=[SimpleNamespace(values=[True, 1.0])]),
        ],
    )
    def test_malformed_response_raises_embedding_error_without_retry(
        self, bad_response
    ):
        """Malformed embedding payloads raise EmbeddingError without retrying."""
        sdk_client = MagicMock()
        sdk_client.models.embed_content.return_value = bad_response

        with patch.object(gemini_mod.genai, "Client", return_value=sdk_client):
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            with pytest.raises(EmbeddingError):
                client.embed_text("hello")

        assert sdk_client.models.embed_content.call_count == 1

    def test_fork_resets_cached_client(self):
        """A PID change after fork recreates the underlying genai.Client."""
        first_sdk = MagicMock()
        second_sdk = MagicMock()

        with (
            patch.object(
                gemini_mod.genai, "Client", side_effect=[first_sdk, second_sdk]
            ) as mock_client_cls,
            patch.object(gemini_mod.os, "getpid", side_effect=[100, 100, 200, 200]),
        ):
            client = GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001"
            )
            assert client.client is first_sdk
            assert client.client is second_sdk

        assert mock_client_cls.call_count == 2

    def test_missing_api_key_or_model_at_runtime_raises_embedding_error(self):
        """Missing runtime API key or model raises EmbeddingError."""
        with patch.object(gemini_mod, "config", SimpleNamespace(gemini=None)):
            no_key_client = GeminiEmbeddingsClient(
                api_key="", model="gemini-embedding-001"
            )
            with pytest.raises(EmbeddingError, match="Gemini API key is not configured"):
                no_key_client.embed_text("hello")

            no_model_client = GeminiEmbeddingsClient(api_key="test-key", model="")
            with pytest.raises(
                EmbeddingError, match="Gemini embedding model is not configured"
            ):
                no_model_client.embed_text("hello")

    def test_invalid_constructor_limits_raise_value_error(self):
        """Non-positive batch_size or timeout_ms raises ValueError."""
        with pytest.raises(ValueError, match="batch_size"):
            GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001", batch_size=0
            )
        with pytest.raises(ValueError, match="timeout_ms"):
            GeminiEmbeddingsClient(
                api_key="test-key", model="gemini-embedding-001", timeout_ms=0
            )


class TestGeminiConfigValidation:
    """Startup configuration validation and factory tests for EMBEDDINGS_PROVIDER=gemini."""

    def test_valid_gemini_embeddings_config_loads(self):
        """EMBEDDINGS_PROVIDER=gemini loads GeminiConfig with key, model, and dimension."""
        env = _base_env(
            EMBEDDINGS_PROVIDER="gemini",
            GEMINI_API_KEY="AIza-test",
            GEMINI_EMBEDDING_MODEL="gemini-embedding-001",
            GEMINI_EMBEDDING_OUTPUT_DIMENSIONALITY="768",
        )
        with patch.dict(os.environ, env, clear=True):
            cfg = Config()

        assert cfg.embeddings_provider == "gemini"
        assert cfg.gemini is not None
        assert cfg.gemini.api_key == "AIza-test"
        assert cfg.gemini.embedding_model == "gemini-embedding-001"
        assert cfg.gemini.output_dimensionality == 768

    def test_missing_api_key_raises_value_error(self):
        """Missing GEMINI_API_KEY raises a clear ValueError at startup."""
        env = _base_env(
            EMBEDDINGS_PROVIDER="gemini",
            GEMINI_EMBEDDING_MODEL="gemini-embedding-001",
        )
        with (
            patch.dict(os.environ, env, clear=True),
            pytest.raises(ValueError, match="Gemini API key is not set"),
        ):
            Config()

    def test_missing_embedding_model_raises_value_error_no_default(self):
        """Missing GEMINI_EMBEDDING_MODEL raises ValueError (no silent default model)."""
        env = _base_env(
            EMBEDDINGS_PROVIDER="gemini",
            GEMINI_API_KEY="AIza-test",
        )
        with (
            patch.dict(os.environ, env, clear=True),
            pytest.raises(ValueError, match="Gemini embedding model is not set"),
        ):
            Config()

    @pytest.mark.parametrize("bad_dim", ["0", "-10", "abc"])
    def test_invalid_output_dimensionality_raises_value_error(self, bad_dim):
        """Non-positive or non-integer output dimensionality raises ValueError."""
        env = _base_env(
            EMBEDDINGS_PROVIDER="gemini",
            GEMINI_API_KEY="AIza-test",
            GEMINI_EMBEDDING_MODEL="gemini-embedding-001",
            GEMINI_EMBEDDING_OUTPUT_DIMENSIONALITY=bad_dim,
        )
        with (
            patch.dict(os.environ, env, clear=True),
            pytest.raises(
                ValueError,
                match="GEMINI_EMBEDDING_OUTPUT_DIMENSIONALITY must be a positive integer",
            ),
        ):
            Config()

    def test_other_embeddings_providers_do_not_require_gemini_config(self):
        """Other providers leave config.gemini as None and stay unaffected."""
        env = _base_env(EMBEDDINGS_PROVIDER="ollama")
        with patch.dict(os.environ, env, clear=True):
            cfg = Config()

        assert cfg.embeddings_provider == "ollama"
        assert cfg.gemini is None

    def test_gemini_config_direct_validation(self):
        """Whitespace-only GEMINI_API_KEY is rejected by validate_embeddings."""
        with (
            patch.dict(
                os.environ,
                {
                    "GEMINI_API_KEY": "   ",
                    "GEMINI_EMBEDDING_MODEL": "gemini-embedding-001",
                },
                clear=True,
            ),
            pytest.raises(ValueError, match="Gemini API key is not set"),
        ):
            GeminiConfig().validate_embeddings()

    def test_build_embeddings_returns_gemini_client(self):
        """_build_embeddings('gemini') returns the registered GeminiEmbeddingsClient."""
        build_embeddings = _load_build_embeddings()
        client = build_embeddings("gemini")
        assert client is _embeddings_gemini_client
        assert isinstance(client, GeminiEmbeddingsClient)


class TestGeminiProductionHardening:
    """Tests for NaN/Inf rejection, dimension consistency, redaction, and init guards."""

    @staticmethod
    def _mock_client(side_effect_or_return, *, api_key="test-key", batch_size=100):
        fake = MagicMock()
        if isinstance(side_effect_or_return, list):
            fake.models.embed_content.side_effect = side_effect_or_return
        else:
            fake.models.embed_content.return_value = side_effect_or_return
        client = GeminiEmbeddingsClient(
            api_key=api_key,
            model="gemini-embedding-001",
            batch_size=batch_size,
        )
        client._state["client"] = fake  # pylint: disable=protected-access
        return client

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_non_finite_vector_values(self, bad_value):
        """NaN and Inf floats must be rejected before polluting vector stores."""
        client = self._mock_client(_make_response([[0.1, bad_value, 0.3]]))
        with pytest.raises(EmbeddingError, match="non-finite"):
            client.embed_text("hello")

    def test_rejects_inconsistent_dimensions_within_batch(self):
        """Mixed vector lengths within a single batch raise EmbeddingError."""
        client = self._mock_client(_make_response([[0.1, 0.2, 0.3], [0.4, 0.5]]))
        with pytest.raises(EmbeddingError, match="dimension mismatch"):
            client.embed_texts(["a", "b"])

    def test_rejects_dimension_drift_across_chunks(self):
        """Vector length changing between batch chunks raises EmbeddingError."""
        client = self._mock_client(
            [
                _make_response([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
                _make_response([[0.7, 0.8]]),
            ],
            batch_size=2,
        )
        with pytest.raises(EmbeddingError, match="dimension mismatch"):
            client.embed_texts(["a", "b", "c"])

    def test_redacts_api_key_in_error_messages(self):
        """Configured API key must never leak in raised EmbeddingError messages."""
        secret = "AIzaSy-super-secret-key-98765"
        client = self._mock_client(
            [RuntimeError(f"upstream failed with key={secret} on request")],
            api_key=secret,
        )
        with pytest.raises(EmbeddingError) as exc_info:
            client.embed_text("hello")
        assert secret not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"output_dimensionality": 0},
            {"output_dimensionality": -128},
            {"output_dimensionality": True},
            {"batch_size": True},
            {"timeout_ms": False},
        ],
    )
    def test_init_rejects_invalid_numeric_arguments(self, kwargs):
        """Constructor rejects non-positive or boolean numeric configuration."""
        with pytest.raises(ValueError, match="positive integer"):
            GeminiEmbeddingsClient(
                api_key="test-key",
                model="gemini-embedding-001",
                **kwargs,
            )
