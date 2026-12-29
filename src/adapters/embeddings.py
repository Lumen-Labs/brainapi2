"""
File: /embeddings.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Thursday January 29th 2026 8:43:59 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import logging
import threading
import time
import uuid
try:
    from tenacity import (
        retry,
        stop_after_attempt,
        wait_exponential,
        retry_if_exception_type,
        RetryError,
    )
except ModuleNotFoundError:
    def retry(*args, **kwargs):
        def _decorator(func):
            return func

        return _decorator

    def stop_after_attempt(*args, **kwargs):
        return None

    def wait_exponential(*args, **kwargs):
        return None

    def retry_if_exception_type(*args, **kwargs):
        return None

    class RetryError(Exception):
        pass

from typing import Optional

from src.adapters.interfaces.embeddings import EmbeddingsClient, VectorStoreClient
from src.constants.embeddings import Vector
try:
    from src.lib.embeddings.client import EmbeddingClientError, EmbeddingError
except ModuleNotFoundError:
    class EmbeddingError(Exception):
        pass

    class EmbeddingClientError(Exception):
        pass

logger = logging.getLogger(__name__)


class EmbeddingFailureStrategy:
    def on_single_failure(self, error: EmbeddingError) -> Vector:
        raise NotImplementedError

    def on_batch_failure(self, error: EmbeddingError, count: int) -> list[Vector]:
        raise NotImplementedError


class ReturnEmptyVectorStrategy(EmbeddingFailureStrategy):
    def on_single_failure(self, error: EmbeddingError) -> Vector:
        print(f"Embedding failed in adapter, returning empty vector: {error}")
        return Vector(id=str(uuid.uuid4()), embeddings=[], metadata={})

    def on_batch_failure(self, error: EmbeddingError, count: int) -> list[Vector]:
        print(f"Embedding failed in adapter, returning empty vectors: {error}")
        return [Vector(id=str(uuid.uuid4()), embeddings=[], metadata={}) for _ in range(count)]


class RaiseEmbeddingFailureStrategy(EmbeddingFailureStrategy):
    def on_single_failure(self, error: EmbeddingError) -> Vector:
        raise error

    def on_batch_failure(self, error: EmbeddingError, count: int) -> list[Vector]:
        raise error


class EmbeddingsAdapter:
    def __init__(self, failure_strategy: EmbeddingFailureStrategy | None = None):
        self.embeddings = None
        self.failure_strategy = failure_strategy or ReturnEmptyVectorStrategy()

    def add_client(self, client: EmbeddingsClient) -> None:
        """
        Add a embeddings client to the adapter.
        """
        self.embeddings = client

    def set_failure_strategy(self, strategy: EmbeddingFailureStrategy) -> None:
        self.failure_strategy = strategy

    def _embed_text_coalesced(self, text: str) -> list[float]:
        if not hasattr(self, "_embed_lock"):
            self._embed_lock = threading.Lock()
            self._embed_pending = []
        waiter = {"text": text, "event": threading.Event(), "result": None, "error": None}
        with self._embed_lock:
            self._embed_pending.append(waiter)
            leader = len(self._embed_pending) == 1
        if leader:
            time.sleep(0.005)
            with self._embed_lock:
                batch = list(self._embed_pending)
                self._embed_pending = []
            unique = []
            seen = set()
            for item in batch:
                if item["text"] not in seen:
                    seen.add(item["text"])
                    unique.append(item["text"])
            try:
                if len(unique) == 1:
                    vectors = [self._embed_text_with_retry(unique[0])]
                else:
                    vectors = self._embed_texts_with_retry(unique)
                by_text = dict(zip(unique, vectors))
                for item in batch:
                    item["result"] = by_text[item["text"]]
                    item["event"].set()
            except Exception as error:
                for item in batch:
                    item["error"] = error
                    item["event"].set()
        waiter["event"].wait()
        if waiter["error"] is not None:
            raise waiter["error"]
        return waiter["result"]

    def _to_embedding_error(self, error: Exception) -> EmbeddingError:
        if isinstance(error, EmbeddingError):
            return error
        if isinstance(error, RetryError):
            last_attempt = getattr(error, "last_attempt", None)
            if last_attempt and hasattr(last_attempt, "exception"):
                last_exception = last_attempt.exception()
                if isinstance(last_exception, EmbeddingError):
                    return last_exception
                if isinstance(last_exception, Exception):
                    return EmbeddingError("Embedding request failed")
        return EmbeddingError("Embedding request failed")

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(EmbeddingError),
    )
    def _embed_text_with_retry(self, text: str) -> list[float]:
        from src.core.saving.pipeline_runtime import record_embedding
        try:
            result = self.embeddings.embed_text(text)
        except Exception as error:
            record_embedding(self.embeddings, [text], error)
            raise
        record_embedding(self.embeddings, [text])
        return result

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(EmbeddingError),
    )
    def _embed_texts_with_retry(self, texts: list[str]) -> list[list[float]]:
        from src.core.saving.pipeline_runtime import record_embedding
        try:
            result = self.embeddings.embed_texts(texts)
        except Exception as error:
            record_embedding(self.embeddings, texts, error)
            raise
        record_embedding(self.embeddings, texts)
        return result

    def embed_text(self, text: str) -> Vector:
        """
        Embed a text and return a vector.
        """
        try:
            from src.core.saving.provider_limiter import call_with_limit, estimate_prompt_tokens

            embeddings = call_with_limit(
                "embedding",
                type(self.embeddings).__module__,
                getattr(self.embeddings, "model", "embedding"),
                estimate_prompt_tokens(text),
                lambda: self._embed_text_coalesced(text),
            )
            return Vector(id=str(uuid.uuid4()), embeddings=embeddings, metadata={})
        except (EmbeddingError, RetryError) as e:
            return self.failure_strategy.on_single_failure(self._to_embedding_error(e))
        except EmbeddingClientError:
            logger.exception("Embedding request failed")
            raise
        except Exception as e:
            logger.exception("Embedding request failed")
            raise EmbeddingClientError("Embedding request failed") from e

    def embed_texts(self, texts: list[str]) -> list[Vector]:
        """
        Embed a list of texts and return a list of vectors.
        """
        try:
            from src.core.saving.provider_limiter import call_with_limit, estimate_prompt_tokens

            embeddings_list = call_with_limit(
                "embedding",
                type(self.embeddings).__module__,
                getattr(self.embeddings, "model", "embedding"),
                sum(estimate_prompt_tokens(text) for text in texts),
                lambda: self._embed_texts_with_retry(texts),
            )
            return [
                Vector(id=str(uuid.uuid4()), embeddings=embeddings, metadata={})
                for embeddings in embeddings_list
            ]
        except (EmbeddingError, RetryError) as e:
            return self.failure_strategy.on_batch_failure(
                self._to_embedding_error(e), len(texts)
            )
        except EmbeddingClientError:
            logger.exception("Embedding request failed")
            raise
        except Exception as e:
            logger.exception("Embedding request failed")
            raise EmbeddingClientError("Embedding request failed") from e


class VectorStoreAdapter:
    def __init__(self):
        self.vector_store = None

    def add_client(self, client: VectorStoreClient) -> None:
        """
        Add a vector store client to the adapter.
        """
        self.vector_store = client

    def add_vectors(
        self, vectors: list[Vector], store: str, brain_id: str = "default"
    ) -> list[str]:
        """
        Add vectors to the vector store.
        """
        from src.core.saving.identity import stable_vector_id
        from src.core.saving.ingest_write_buffer import capture_vector_write

        for vector in vectors:
            metadata = vector.metadata or {}
            resource = metadata.get("uuid") or metadata.get("resource_id")
            if resource:
                vector.id = stable_vector_id(store, str(resource))
        if capture_vector_write(brain_id, vectors, store):
            from src.lib.postgresql.vectors import string_to_int64

            return [string_to_int64(vector.id) for vector in vectors]
        return self.vector_store.add_vectors(vectors, store, brain_id)

    def search_vectors(
        self,
        data_vector: list[float],
        brain_id: str = "default",
        store: str = "default",
        k: int = 10,
    ) -> list[Vector]:
        """
        Search vectors in the vector store and return the top k vectors.
        """
        from src.utils.vector_search import stable_top_k_vectors

        vectors = self.vector_store.search_vectors(data_vector, brain_id, store, k)
        return stable_top_k_vectors(list(vectors), k)

    def get_by_ids(
        self,
        ids: list[str],
        store: str,
        brain_id: str = "default",
        consistency_level: str | None = None,
    ) -> list[Vector]:
        """
        Get vectors by their IDs.
        """
        from src.core.saving.ingest_write_buffer import staged_vector_records

        lookup = {}
        if consistency_level is not None:
            lookup["consistency_level"] = consistency_level
        staged = staged_vector_records(brain_id, store, ids)
        if staged:
            missing = [vector_id for vector_id in ids if str(vector_id) not in staged]
            live = (
                self.vector_store.get_by_ids(missing, store, brain_id, **lookup)
                if missing
                else []
            )
            return [*live, *(Vector.model_validate(value) for value in staged.values() if value)]
        return self.vector_store.get_by_ids(ids, store, brain_id, **lookup)

    def search_similar_by_ids(
        self,
        vector_ids: list[str],
        brain_id: str,
        store: str,
        min_similarity: float,
        limit: int = 10,
    ) -> dict[str, list[Vector]]:
        """
        Finds vectors similar to the provided vector IDs within a specified store and brain.

        Parameters:
            vector_ids (list[str]): IDs of the source vectors to find similarities for.
            brain_id (str): Identifier of the brain/namespace to search within.
            store (str): Name of the vector store to query.
            min_similarity (float): Minimum similarity threshold for returned vectors (inclusive).
            limit (int): Maximum number of similar vectors to return per source ID.

        Returns:
            dict[str, list[Vector]]: Mapping from each source vector ID to a list of similar Vectors.
            Each list contains at most `limit` items, includes only vectors with similarity >= `min_similarity`,
            and is ordered by descending similarity.
        """
        return self.vector_store.search_similar_by_ids(
            vector_ids, brain_id, store, min_similarity, limit
        )

    def remove_vectors(
        self, ids: list[str], store: str, brain_id: str = "default"
    ) -> None:
        """
        Remove vectors from the vector store.
        """
        from src.core.saving.ingest_write_buffer import capture_operation

        if capture_operation(brain_id, {
            "adapter": "vector",
            "method": "remove_vectors",
            "args": {"ids": list(ids), "store": store},
        }):
            return None
        return self.vector_store.remove_vectors(ids, store, brain_id)

    def remove_vectors_by_resource_id(
        self, resource_ids: list[str], store: str, brain_id: str = "default"
    ) -> None:
        method = getattr(self.vector_store, "remove_vectors_by_resource_id", None)
        if method is None:
            return None
        return method(resource_ids, store, brain_id)

    def list_vectors(
        self,
        store: str,
        brain_id: str = "default",
        limit: int = 10,
        skip: int = 0,
        include_embeddings: bool = False,
    ) -> tuple[list[Vector], int]:
        """
        List vectors in a store with pagination.
        """
        return self.vector_store.list_vectors(
            store, brain_id, limit, skip, include_embeddings
        )

    def all_vectors(
        self, store: str, brain_id: str = "default", page_size: int = 500
    ) -> list[Vector]:
        read_all = getattr(self.vector_store, "all_vectors", None)
        if read_all is not None:
            return read_all(store, brain_id, page_size)
        rows: list[Vector] = []
        while True:
            page = self.vector_store.page_vectors(
                store, brain_id, limit=page_size, offset=len(rows)
            )
            rows.extend(page)
            if len(page) < page_size:
                return rows

    def vector_dimension(self, store: str, brain_id: str = "default") -> Optional[int]:
        method = getattr(self.vector_store, "vector_dimension", None)
        if method is None:
            return None
        return method(store, brain_id)


_embeddings_adapter = EmbeddingsAdapter()
_vector_store_adapter = VectorStoreAdapter()
