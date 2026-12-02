import json
import logging

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    RetryError,
)

from src.adapters.interfaces.embeddings import EmbeddingsClient
from src.config import config
from src.lib.embeddings.client import EmbeddingClientError


logger = logging.getLogger(__name__)

_THROTTLE_CODES = frozenset(
    {
        "ThrottlingException",
        "Throttling",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "RequestLimitExceeded",
    }
)

_STORE_DIMENSION_ATTR = {
    "nodes": "embedding_nodes_dimension",
    "triplets": "embedding_triplets_dimension",
    "observations": "embedding_observations_dimension",
    "data": "embedding_data_dimension",
    "relationships": "embedding_relationships_dimension",
}


def _is_throttle(exc: BaseException) -> bool:
    if not isinstance(exc, ClientError):
        return False
    code = ((exc.response or {}).get("Error") or {}).get("Code") or ""
    return code in _THROTTLE_CODES


class BedrockEmbeddingsClient(EmbeddingsClient):
    def __init__(self):
        bedrock = getattr(config, "bedrock", None)
        self.model = getattr(bedrock, "embedding_model", None) if bedrock else None
        self._max_chars = (
            getattr(bedrock, "embedding_max_chars", 16000) if bedrock else 16000
        )
        self._normalize = (
            getattr(bedrock, "embedding_normalize", True) if bedrock else True
        )
        self._client = None

    def _session_kwargs(self) -> dict:
        bedrock = config.bedrock
        kwargs = {"region_name": bedrock.region}
        if bedrock.access_key_id and bedrock.secret_access_key:
            kwargs["aws_access_key_id"] = bedrock.access_key_id
            kwargs["aws_secret_access_key"] = bedrock.secret_access_key
            if bedrock.session_token:
                kwargs["aws_session_token"] = bedrock.session_token
        return kwargs

    @property
    def client(self):
        if self._client is None:
            session = boto3.Session(**self._session_kwargs())
            self._client = session.client("bedrock-runtime")
        return self._client

    def _truncate(self, text: str) -> str:
        raw = text if isinstance(text, str) else str(text or "")
        limit = int(self._max_chars or 0)
        if 0 < limit < len(raw):
            logger.warning(
                "Truncating embedding input from %s to %s characters",
                len(raw),
                limit,
            )
            return raw[:limit]
        return raw

    def _configured_dimension(self, store: str | None = None) -> int | None:
        embeddings = getattr(config, "embeddings", None)
        if embeddings is None:
            return None
        if store:
            attr = _STORE_DIMENSION_ATTR.get(store)
            if not attr:
                return None
            dimension = getattr(embeddings, attr, None)
            return int(dimension) if dimension else None
        dims: list[int] = []
        for attr in _STORE_DIMENSION_ATTR.values():
            dimension = getattr(embeddings, attr, None)
            if dimension:
                dims.append(int(dimension))
        if dims and all(item == dims[0] for item in dims):
            return dims[0]
        return None

    def _request_body(self, text: str, store: str | None = None) -> str:
        payload: dict = {"inputText": self._truncate(text)}
        dimension = self._configured_dimension(store)
        if dimension:
            payload["dimensions"] = dimension
            payload["normalize"] = bool(self._normalize)
        return json.dumps(payload)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        retry=retry_if_exception(_is_throttle),
        reraise=True,
    )
    def _invoke(self, text: str, store: str | None = None) -> list[float]:
        response = self.client.invoke_model(
            modelId=self.model,
            body=self._request_body(text, store),
            contentType="application/json",
            accept="application/json",
        )
        payload = json.loads(response["body"].read())
        return payload["embedding"]

    def _embed_one(self, text: str, store: str | None = None) -> list[float]:
        try:
            return self._invoke(text, store)
        except EmbeddingClientError:
            raise
        except (RetryError, ClientError, BotoCoreError, Exception) as exc:
            logger.exception("Embedding request failed")
            raise EmbeddingClientError("Embedding request failed") from exc

    def embed_text(self, text: str, store: str | None = None) -> list[float]:
        return self._embed_one(text, store)

    def embed_texts(
        self, texts: list[str], store: str | None = None
    ) -> list[list[float]]:
        return [self._embed_one(text, store) for text in texts]


_embeddings_bedrock_client = BedrockEmbeddingsClient()
