from __future__ import annotations

import hashlib
import math
from typing import Any, Protocol

from evals.baseline.textlib import tokenize
from evals.config import (
    BEDROCK_PROVIDERS,
    DEFAULT_ST_EMBEDDING_MODEL,
    bedrock_runtime_openai_url,
    query_prefix_for_embedding_model,
)


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0:
        return vec
    return [v / norm for v in vec]


def hashed_ngram_vector(text: str, dim: int = 256) -> list[float]:
    vec = [0.0] * dim
    toks = tokenize(text)
    blob = f" {' '.join(toks)} "
    for n in (2, 3, 4):
        if len(blob) < n:
            continue
        for i in range(len(blob) - n + 1):
            gram = blob[i : i + n]
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
    return _l2_normalize(vec)


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class Embedder(Protocol):
    name: str

    def embed(
        self, texts: list[str], *, is_query: bool = False
    ) -> tuple[list[list[float]], dict[str, int]]:
        ...


class HashEmbedder:
    name = "hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(
        self, texts: list[str], *, is_query: bool = False
    ) -> tuple[list[list[float]], dict[str, int]]:
        del is_query
        vectors = [hashed_ngram_vector(text, dim=self.dim) for text in texts]
        chars = sum(len(text) for text in texts)
        return vectors, {
            "embedding_calls": 0,
            "embedding_tokens": max(1, chars // 4),
            "embedding_backend": 0,
        }


class OpenAIEmbedder:
    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
    ) -> None:
        from openai import OpenAI

        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)
        self.model = model

    def embed(
        self, texts: list[str], *, is_query: bool = False
    ) -> tuple[list[list[float]], dict[str, int]]:
        del is_query
        if not texts:
            return [], {"embedding_calls": 0, "embedding_tokens": 0, "embedding_backend": 0}
        response = self._client.embeddings.create(model=self.model, input=texts)
        vectors = [item.embedding for item in response.data]
        usage = getattr(response, "usage", None)
        tokens = int(getattr(usage, "total_tokens", 0) or 0)
        return vectors, {
            "embedding_calls": 1,
            "embedding_tokens": tokens,
            "embedding_backend": 1,
        }


class BedrockEmbedder:
    name = "bedrock"

    def __init__(
        self,
        model: str,
        *,
        api_key: str = "",
        base_url: str | None = None,
        region: str = "",
    ) -> None:
        if not (model or "").strip():
            raise SystemExit(
                "EVAL_EMBEDDING_MODEL is required when EVAL_EMBEDDING_PROVIDER "
                "is bedrock. There is no default embedding model id."
            )
        self.model = model.strip()
        self.model_name = self.model
        self.api_key = api_key
        self.base_url = base_url
        self.region = region
        self._openai = None
        self._runtime_client = None
        token = (api_key or "").strip()
        if base_url:
            from openai import OpenAI

            self._openai = OpenAI(api_key=token or "none", base_url=base_url)
        elif token:
            from openai import OpenAI

            self._openai = OpenAI(
                api_key=token,
                base_url=bedrock_runtime_openai_url(region),
            )

    def embed(
        self, texts: list[str], *, is_query: bool = False
    ) -> tuple[list[list[float]], dict[str, int]]:
        if not texts:
            return [], {
                "embedding_calls": 0,
                "embedding_tokens": 0,
                "embedding_backend": 0,
            }
        if self._openai is not None:
            response = self._openai.embeddings.create(model=self.model, input=texts)
            vectors = [item.embedding for item in response.data]
            usage = getattr(response, "usage", None)
            tokens = int(getattr(usage, "total_tokens", 0) or 0)
            return vectors, {
                "embedding_calls": 1,
                "embedding_tokens": tokens,
                "embedding_backend": 1,
            }
        return self._invoke(texts, is_query=is_query)

    def _client(self):
        if self._runtime_client is None:
            try:
                import boto3
            except ImportError as exc:
                raise SystemExit(
                    "boto3 is required for Bedrock embeddings unless "
                    "EVAL_EMBEDDING_BASE_URL and EVAL_EMBEDDING_API_KEY "
                    "(or AWS_BEARER_TOKEN_BEDROCK) are set."
                ) from exc
            kwargs = {}
            if self.region:
                kwargs["region_name"] = self.region
            self._runtime_client = boto3.client("bedrock-runtime", **kwargs)
        return self._runtime_client

    def _invoke(
        self, texts: list[str], *, is_query: bool
    ) -> tuple[list[list[float]], dict[str, int]]:
        import json

        runtime = self._client()
        vectors: list[list[float]] = []
        tokens = 0
        calls = 0
        input_type = "search_query" if is_query else "search_document"
        for text in texts:
            vector, used = _invoke_one_embedding(
                runtime, self.model, text, input_type=input_type
            )
            vectors.append(vector)
            tokens += used
            calls += 1
        return vectors, {
            "embedding_calls": calls,
            "embedding_tokens": tokens,
            "embedding_backend": calls,
        }


def _invoke_one_embedding(
    runtime: Any, model: str, text: str, *, input_type: str
) -> tuple[list[float], int]:
    import json

    payloads = (
        {"inputText": text},
        {"texts": [text], "input_type": input_type},
        {"inputText": text, "embeddingTypes": ["float"]},
    )
    last_error: Exception | None = None
    for payload in payloads:
        try:
            response = runtime.invoke_model(
                modelId=model,
                body=json.dumps(payload),
                contentType="application/json",
                accept="application/json",
            )
            body = json.loads(response["body"].read())
            vector = _vector_from_embedding_body(body)
            if vector:
                chars = max(1, len(text) // 4)
                return vector, chars
        except Exception as exc:
            last_error = exc
            continue
    raise SystemExit(
        "Bedrock embedding invoke_model failed for EVAL_EMBEDDING_MODEL. "
        f"Last error: {last_error}"
    )


def _vector_from_embedding_body(body: dict[str, Any]) -> list[float]:
    if isinstance(body.get("embedding"), list):
        return [float(x) for x in body["embedding"]]
    embeddings = body.get("embeddings")
    if isinstance(embeddings, list) and embeddings:
        first = embeddings[0]
        if isinstance(first, list):
            return [float(x) for x in first]
        if isinstance(first, dict) and isinstance(first.get("embedding"), list):
            return [float(x) for x in first["embedding"]]
    return []


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model: str = DEFAULT_ST_EMBEDDING_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for the strong hybrid baseline. "
                "Install with `pip install -r evals/requirements-strong.txt`. "
                "CI smoke uses hashed n-grams and does not need this package."
            ) from exc
        self.model_name = model or DEFAULT_ST_EMBEDDING_MODEL
        self.query_prefix = query_prefix_for_embedding_model(self.model_name)
        self.model = SentenceTransformer(self.model_name)

    def embed(
        self, texts: list[str], *, is_query: bool = False
    ) -> tuple[list[list[float]], dict[str, int]]:
        if not texts:
            return [], {
                "embedding_calls": 0,
                "embedding_tokens": 0,
                "embedding_backend": 0,
            }
        payload = texts
        if is_query and self.query_prefix:
            payload = [f"{self.query_prefix}{text}" for text in texts]
        encoded = self.model.encode(
            payload,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        vectors = [list(map(float, row)) for row in encoded]
        chars = sum(len(text) for text in texts)
        return vectors, {
            "embedding_calls": 1,
            "embedding_tokens": max(1, chars // 4),
            "embedding_backend": 0,
        }


def make_embedder(
    provider: str,
    *,
    api_key: str = "",
    model: str = "",
    base_url: str | None = None,
    dim: int = 256,
    region: str = "",
) -> Embedder:
    name = (provider or "sentence-transformers").strip().lower()
    if name in {"hash", "hashed", "ngram"}:
        return HashEmbedder(dim=dim)
    if name in BEDROCK_PROVIDERS:
        return BedrockEmbedder(
            model,
            api_key=api_key,
            base_url=base_url,
            region=region,
        )
    if name in {"openai", "azure"}:
        if not api_key:
            raise SystemExit(
                "EVAL_EMBEDDING_API_KEY or OPENAI_API_KEY is required for openai embeddings."
            )
        return OpenAIEmbedder(api_key=api_key, model=model, base_url=base_url)
    if name in {"sentence-transformers", "st", "local", "auto"}:
        return SentenceTransformerEmbedder(model=model or DEFAULT_ST_EMBEDDING_MODEL)
    raise SystemExit(
        f"Unknown embedding provider {provider!r}. "
        "Use sentence-transformers (local open models), bedrock, openai, "
        "or hash (CI smoke only)."
    )
