"""Offline contract tests shared by every EmbeddingsClient implementation.

Each client is built with its SDK/HTTP backend replaced by a mock that embeds
"t<N>" as [N]. The same four checks then run against all clients:

* ``embed_texts([])`` returns ``[]`` and never calls the backend (network clients)
* the output has one vector per input text
* output order matches input order, including across batches and when the
  backend answers out of order (``index`` field)
* invalid input raises ``src.lib.embeddings.client.EmbeddingError``

Where a client deviates from the contract the case is marked
``xfail(strict=True)`` with the reason, so a future fix turns it into a failure
that asks for the marker to be removed.
"""

# pylint: disable=unused-argument,redefined-outer-name,protected-access,missing-function-docstring
# pylint: disable=too-few-public-methods

from __future__ import annotations

import importlib
import io
import json
import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.config import config
from src.lib.embeddings.client import EmbeddingError

_EXPECTED = (AssertionError, pytest.fail.Exception)
_LAZY_MODULES = ("client_openai", "client_vertex")  # fail at import without config


def _n(text: str) -> float:
    """Recover N from 't<N>' (also from the 'passage: ' prefixed form)."""
    match = re.search(r"(\d+)$", text)
    return float(match.group(1)) if match else -1.0  # blank text: backend "succeeds"


class _Backend:
    """Records every call made to the mocked SDK/HTTP layer."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def record(self, texts) -> list[str]:
        texts = [texts] if isinstance(texts, str) else list(texts)
        self.calls.append(texts)
        return texts


def _import(monkeypatch, name: str):  # pylint: disable=unused-argument
    return importlib.import_module(f"src.lib.embeddings.{name}")


def _openai_data(texts):
    # answer out of order on purpose; clients must sort by `index`
    return [
        SimpleNamespace(index=i, embedding=[_n(t)]) for i, t in reversed(list(enumerate(texts)))
    ]


def _build_openai(monkeypatch, be, batch_size):
    monkeypatch.setattr(
        config,
        "openai",
        SimpleNamespace(api_key="k", base_url=None, embedding_model="m"),
        raising=False,
    )
    mod = _import(monkeypatch, "client_openai")
    client = mod.OpenAIEmbeddingsClient()
    sdk = MagicMock()
    sdk.embeddings.create.side_effect = lambda *, model, input: SimpleNamespace(
        data=_openai_data(be.record(input))
    )
    client._client = sdk  # pylint: disable=protected-access
    return client


def _build_ollama(monkeypatch, be, batch_size):
    mod = _import(monkeypatch, "client_ollama")
    client = mod.OllamaEmbeddingsClient()
    sdk = MagicMock()
    sdk.embeddings.create.side_effect = lambda *, model, input: SimpleNamespace(
        data=_openai_data(be.record(input))
    )
    client.client = sdk
    return client


def _build_vertex(monkeypatch, be, batch_size):
    monkeypatch.setattr(
        config,
        "gcp",
        SimpleNamespace(credentials_path="x.json", project_id="p", embedding_model="m"),
        raising=False,
    )
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "x.json")
    mod = _import(monkeypatch, "client_vertex")
    sdk = MagicMock()
    sdk.models.embed_content.side_effect = lambda *, model, contents: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[_n(t)]) for t in be.record(contents)]
    )
    monkeypatch.setattr(mod.genai, "Client", lambda **_kw: sdk)
    return mod.VertexEmbeddingsClient()


def _build_gemini(monkeypatch, be, batch_size):
    mod = _import(monkeypatch, "client_gemini")
    client = mod.GeminiEmbeddingsClient(api_key="k", model="m", batch_size=batch_size)
    sdk = MagicMock()
    sdk.models.embed_content.side_effect = lambda *, model, contents, **_kw: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[_n(t)]) for t in be.record(contents)]
    )
    client._state["client"] = sdk  # pylint: disable=protected-access
    return client


def _build_voyage(monkeypatch, be, batch_size):
    mod = _import(monkeypatch, "client_voyage")
    client = mod.VoyageEmbeddingsClient(api_key="k", model="m", batch_size=batch_size)

    def post(_url, *, json, **_kw):  # pylint: disable=redefined-outer-name
        texts = be.record(json["input"])
        data = [{"index": i, "embedding": [_n(t)]} for i, t in enumerate(texts)]
        return MagicMock(json=lambda: {"data": data[::-1]})

    http = MagicMock()
    http.post.side_effect = post
    client._state["client"] = http  # pylint: disable=protected-access
    return client


def _build_bedrock(monkeypatch, be, batch_size):
    mod = _import(monkeypatch, "client_bedrock")
    client = mod.BedrockEmbeddingsClient()
    client.model = "m"
    rt = MagicMock()

    def invoke_model(*, body, **_kw):
        (text,) = be.record(json.loads(body)["inputText"])
        return {"body": io.BytesIO(json.dumps({"embedding": [_n(text)]}).encode())}

    rt.invoke_model.side_effect = invoke_model
    client._client = rt  # pylint: disable=protected-access
    return client


def _fake_st_model(be):
    def encode(x, convert_to_numpy=True):  # pylint: disable=unused-argument
        texts = be.record(x)
        return SimpleNamespace(
            tolist=lambda: [_n(t) for t in texts]
            if isinstance(x, str)
            else [[_n(t)] for t in texts]
        )

    return SimpleNamespace(encode=encode)


def _build_small(monkeypatch, be, batch_size):
    mod = _import(monkeypatch, "client_small")
    monkeypatch.setattr(mod, "_get_model", lambda: _fake_st_model(be))
    return mod.EmbeddingsClientSmall()


def _build_local(monkeypatch, be, batch_size):
    mod = _import(monkeypatch, "local")
    monkeypatch.setattr(mod, "_get_model", lambda: _fake_st_model(be))
    return mod.LocalEmbeddingsClient()


# name -> (builder, calls a remote service?, batches by itself?)
CLIENTS = {
    "openai": (_build_openai, True, False),
    "bedrock": (_build_bedrock, True, False),
    "gemini": (_build_gemini, True, True),
    "ollama": (_build_ollama, True, False),
    "vertex": (_build_vertex, True, False),
    "voyage": (_build_voyage, True, True),
    "small": (_build_small, False, False),
    "local": (_build_local, False, False),
}


def _xfail(reason: str):
    return pytest.mark.xfail(reason=reason, strict=True, raises=_EXPECTED)


def _param(name, *marks):
    return pytest.param(name, marks=list(marks), id=name)


NO_VALIDATION = (
    "no input validation: blank input is sent to the backend instead of raising EmbeddingError"
)
EMPTY_CALLS_BACKEND = "embed_texts([]) still sends a request to the backend instead of returning []"


@pytest.fixture
def make(monkeypatch):
    before = set(sys.modules)

    def _make(name, batch_size=3):
        be = _Backend()
        return CLIENTS[name][0](monkeypatch, be, batch_size), be

    yield _make
    for mod in _LAZY_MODULES:
        full = f"src.lib.embeddings.{mod}"
        if full not in before:
            sys.modules.pop(full, None)


@pytest.mark.parametrize(
    "name",
    [
        _param("openai", _xfail(EMPTY_CALLS_BACKEND)),
        _param("bedrock"),
        _param("gemini"),
        _param("ollama", _xfail(EMPTY_CALLS_BACKEND)),
        _param("vertex", _xfail(EMPTY_CALLS_BACKEND)),
        _param("voyage"),
        _param("small"),
        _param("local"),
    ],
)
def test_empty_list_returns_empty_without_backend_call(make, name):
    client, be = make(name)
    assert client.embed_texts([]) == []
    if CLIENTS[name][1]:
        assert be.calls == []


@pytest.mark.parametrize("name", list(CLIENTS))
def test_output_length_matches_input_length(make, name):
    client, _ = make(name)
    texts = [f"t{i}" for i in range(7)]
    assert len(client.embed_texts(texts)) == len(texts)


@pytest.mark.parametrize("name", list(CLIENTS))
def test_order_is_preserved(make, name):
    client, be = make(name, batch_size=3)
    texts = [f"t{i}" for i in range(7)]
    assert client.embed_texts(texts) == [[float(i)] for i in range(7)]
    if CLIENTS[name][2]:  # batching clients must really have split the input
        assert [len(c) for c in be.calls] == [3, 3, 1]


@pytest.mark.parametrize(
    "name",
    [
        _param("openai", _xfail(NO_VALIDATION)),
        _param("bedrock", _xfail(NO_VALIDATION)),
        _param("gemini"),
        _param("ollama", _xfail(NO_VALIDATION)),
        _param("vertex", _xfail(NO_VALIDATION)),
        _param("voyage"),
        _param("small", _xfail(NO_VALIDATION)),
        _param("local", _xfail(NO_VALIDATION)),
    ],
)
@pytest.mark.parametrize("bad", ["", "   "])
def test_blank_text_raises_embedding_error(make, name, bad):
    client, _ = make(name)
    with pytest.raises(EmbeddingError):
        client.embed_text(bad)
    with pytest.raises(EmbeddingError):
        client.embed_texts(["t1", bad])


@pytest.mark.parametrize(
    "name",
    [
        _param("openai"),
        _param("gemini"),
        _param("voyage"),
        _param(
            "local",
            _xfail(
                "local.py defines its own EmbeddingError, so `except EmbeddingError` "
                "on the shared class misses it"
            ),
        ),
    ],
)
def test_error_class_is_the_shared_embedding_error(make, name):
    """Clients that raise EmbeddingError must raise the one from client.py."""
    client, _ = make(name)
    module = sys.modules[type(client).__module__]
    assert module.EmbeddingError is EmbeddingError


@pytest.mark.parametrize("name", ["bedrock", "vertex"])
@pytest.mark.xfail(
    reason="raises EmbeddingClientError (unrelated to EmbeddingError) on failure",
    strict=True,
    raises=_EXPECTED,
)
def test_upstream_failure_raises_embedding_error(make, name):
    client, _ = make(name)
    target = client._client if name == "bedrock" else client.client  # pylint: disable=protected-access
    method = target.invoke_model if name == "bedrock" else target.models.embed_content
    method.side_effect = RuntimeError("boom")
    try:
        client.embed_text("t1")
    except EmbeddingError:
        return
    except Exception as exc:  # pylint: disable=broad-except
        raise AssertionError(f"raised {type(exc).__name__}, not EmbeddingError") from exc
    raise AssertionError("did not raise")
