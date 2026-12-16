"""Unit tests for the Voyage AI embeddings client and configuration."""

import json
import math
from typing import Any

import httpx
import pytest
from tenacity import wait_none

from src.config import Config, VoyageConfig
from src.core.instances import _build_embeddings
from src.lib.embeddings.client import EmbeddingError
from src.lib.embeddings.client_voyage import (
    VoyageEmbeddingsClient,
    _embeddings_voyage_client,
)


def _mock_client(handler) -> httpx.Client:
    """Create an httpx.Client backed by an in-memory MockTransport."""
    return httpx.Client(transport=httpx.MockTransport(handler))


def _set_valid_voyage_env(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "voyage")
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-test-secret-key")
    monkeypatch.setenv("VOYAGE_EMBEDDING_MODEL", "voyage-3")
    monkeypatch.delenv("VOYAGE_BASE_URL", raising=False)
    monkeypatch.delenv("VOYAGE_EMBEDDING_OUTPUT_DIMENSION", raising=False)
    monkeypatch.delenv("VOYAGE_EMBEDDING_INPUT_TYPE", raising=False)


class TestVoyageConfig:
    """Tests for VoyageConfig and Config integration."""

    def test_valid_config(self, monkeypatch):
        _set_valid_voyage_env(monkeypatch)
        monkeypatch.setenv("VOYAGE_BASE_URL", "https://proxy.example.com/v1/")
        monkeypatch.setenv("VOYAGE_EMBEDDING_OUTPUT_DIMENSION", "512")
        monkeypatch.setenv("VOYAGE_EMBEDDING_INPUT_TYPE", "document")

        cfg = Config()
        assert cfg.embeddings_provider == "voyage"
        assert cfg.voyage is not None
        assert cfg.voyage.api_key == "pa-test-secret-key"
        assert cfg.voyage.embedding_model == "voyage-3"
        assert cfg.voyage.base_url == "https://proxy.example.com/v1"
        assert cfg.voyage.output_dimension == 512
        assert cfg.voyage.input_type == "document"

    def test_missing_api_key_raises(self, monkeypatch):
        _set_valid_voyage_env(monkeypatch)
        monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
        with pytest.raises(ValueError, match="Voyage API key is not set"):
            Config()

    def test_missing_model_raises(self, monkeypatch):
        _set_valid_voyage_env(monkeypatch)
        monkeypatch.delenv("VOYAGE_EMBEDDING_MODEL", raising=False)
        with pytest.raises(ValueError, match="Voyage embedding model is not set"):
            Config()

    def test_invalid_base_url_raises(self, monkeypatch):
        _set_valid_voyage_env(monkeypatch)
        monkeypatch.setenv("VOYAGE_BASE_URL", "ftp://api.voyageai.com/v1")
        with pytest.raises(ValueError, match="VOYAGE_BASE_URL"):
            VoyageConfig().validate_embeddings()

    @pytest.mark.parametrize("bad_dim", ["0", "-10", "abc"])
    def test_invalid_output_dimension_raises(self, monkeypatch, bad_dim):
        _set_valid_voyage_env(monkeypatch)
        monkeypatch.setenv("VOYAGE_EMBEDDING_OUTPUT_DIMENSION", bad_dim)
        with pytest.raises(ValueError, match="VOYAGE_EMBEDDING_OUTPUT_DIMENSION"):
            VoyageConfig().validate_embeddings()

    def test_invalid_input_type_raises(self, monkeypatch):
        _set_valid_voyage_env(monkeypatch)
        monkeypatch.setenv("VOYAGE_EMBEDDING_INPUT_TYPE", "passage")
        with pytest.raises(ValueError, match="VOYAGE_EMBEDDING_INPUT_TYPE"):
            VoyageConfig().validate_embeddings()


class TestVoyageEmbeddingsClient:
    """Tests for VoyageEmbeddingsClient behaviour, retries, and validation."""

    def test_provider_builder_returns_singleton(self):
        assert _build_embeddings("voyage") is _embeddings_voyage_client

    def test_empty_list_returns_empty_without_http(self):
        called = False

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(200, json={"data": []})

        client = VoyageEmbeddingsClient(api_key="pa-key", model="voyage-3")
        client._state["client"] = _mock_client(handler)
        assert client.embed_texts([]) == []
        assert called is False

    def test_embed_text_and_optional_params(self):
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]},
            )

        client = VoyageEmbeddingsClient(
            api_key="pa-secret",
            model="voyage-3-large",
            base_url="https://api.voyageai.com/v1/",
            output_dimension=3,
            input_type="query",
        )
        client._state["client"] = _mock_client(handler)

        vector = client.embed_text("hello world")
        assert vector == [0.1, 0.2, 0.3]
        assert captured["url"] == "https://api.voyageai.com/v1/embeddings"
        assert captured["auth"] == "Bearer pa-secret"
        assert captured["body"] == {
            "input": ["hello world"],
            "model": "voyage-3-large",
            "output_dimension": 3,
            "input_type": "query",
        }

    def test_embed_texts_sorts_out_of_order_indices_and_splits_batches(self):
        batches: list[list[str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            texts = body["input"]
            batches.append(texts)
            # Return items in reverse index order to verify sorting.
            items = [
                {"index": idx, "embedding": [float(len(text)), float(idx)]}
                for idx, text in reversed(list(enumerate(texts)))
            ]
            return httpx.Response(200, json={"data": items})

        client = VoyageEmbeddingsClient(
            api_key="pa-secret",
            model="voyage-3",
            batch_size=2,
        )
        client._state["client"] = _mock_client(handler)

        inputs = ["a", "bb", "ccc", "dddd", "eeeee"]
        vectors = client.embed_texts(inputs)
        assert batches == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
        assert vectors == [
            [1.0, 0.0],
            [2.0, 1.0],
            [3.0, 0.0],
            [4.0, 1.0],
            [5.0, 0.0],
        ]

    def test_retries_on_transient_errors_then_succeeds(self, monkeypatch):
        attempts = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ReadTimeout("timed out")
            if attempts == 2:
                return httpx.Response(429, json={"detail": "rate limited"})
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]},
            )

        client = VoyageEmbeddingsClient(api_key="pa-secret", model="voyage-3")
        client._state["client"] = _mock_client(handler)
        monkeypatch.setattr(client._embed_batch_with_retry.retry, "wait", wait_none())

        assert client.embed_text("retry me") == [1.0, 2.0]
        assert attempts == 3

    def test_non_transient_401_fails_immediately_and_redacts_key(self):
        attempts = 0
        secret = "pa-super-secret-token"

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(
                401,
                text=f"Invalid token {secret}",
            )

        client = VoyageEmbeddingsClient(api_key=secret, model="voyage-3")
        client._state["client"] = _mock_client(handler)

        with pytest.raises(EmbeddingError) as exc_info:
            client.embed_text("hello")
        assert attempts == 1
        assert secret not in str(exc_info.value)

    def test_exhausted_retries_raise_embedding_error_and_redact_key(self, monkeypatch):
        attempts = 0
        secret = "pa-another-secret"

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            raise httpx.ConnectError(f"failed with {secret}")

        client = VoyageEmbeddingsClient(api_key=secret, model="voyage-3")
        client._state["client"] = _mock_client(handler)
        monkeypatch.setattr(client._embed_batch_with_retry.retry, "wait", wait_none())

        with pytest.raises(EmbeddingError) as exc_info:
            client.embed_text("hello")
        assert attempts == 5
        assert secret not in str(exc_info.value)

    @pytest.mark.parametrize("bad_input", ["", "   ", None, 123])
    def test_invalid_input_text_raises(self, bad_input):
        client = VoyageEmbeddingsClient(api_key="pa-secret", model="voyage-3")
        with pytest.raises(EmbeddingError, match="non-empty string"):
            client.embed_text(bad_input)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "payload",
        [
            {"data": []},
            {"data": [{"index": 1, "embedding": [0.1]}]},
            {"data": [{"index": 0, "embedding": [0.1]}, {"index": 0, "embedding": [0.2]}]},
            {"data": [{"index": 0, "embedding": [True, 0.2]}]},
            {"data": [{"index": 0, "embedding": [math.nan, 0.2]}]},
            {"data": [{"index": 0, "embedding": []}]},
            {
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 1, "embedding": [0.1]},
                ]
            },
        ],
    )
    def test_malformed_response_raises_embedding_error(self, payload):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=payload)

        client = VoyageEmbeddingsClient(api_key="pa-secret", model="voyage-3")
        client._state["client"] = _mock_client(handler)

        texts = ["one", "two"] if len(payload.get("data", [])) == 2 else ["one"]
        with pytest.raises(EmbeddingError):
            client.embed_texts(texts)

    def test_fork_safety_reinitializes_client_on_pid_change(self, monkeypatch):
        created: list[httpx.Client] = []
        orig_client = httpx.Client

        def fake_httpx_client(*args, **kwargs):
            inst = orig_client(*args, **kwargs)
            created.append(inst)
            return inst

        monkeypatch.setattr(httpx, "Client", fake_httpx_client)
        monkeypatch.setattr("os.getpid", lambda: 1001)

        client = VoyageEmbeddingsClient(api_key="pa-secret", model="voyage-3")
        first = client.client
        assert client.client is first

        monkeypatch.setattr("os.getpid", lambda: 1002)
        second = client.client
        assert second is not first
        assert len(created) == 2

        first.close()
        second.close()

    def test_invalid_init_params_raise_value_error(self):
        with pytest.raises(ValueError, match="batch_size"):
            VoyageEmbeddingsClient(api_key="pa-secret", model="voyage-3", batch_size=0)
        with pytest.raises(ValueError, match="timeout_seconds"):
            VoyageEmbeddingsClient(
                api_key="pa-secret", model="voyage-3", timeout_seconds=-1.0
            )
        with pytest.raises(ValueError, match="output_dimension"):
            VoyageEmbeddingsClient(
                api_key="pa-secret", model="voyage-3", output_dimension=True
            )
        with pytest.raises(ValueError, match="input_type"):
            VoyageEmbeddingsClient(
                api_key="pa-secret", model="voyage-3", input_type="bad"
            )
