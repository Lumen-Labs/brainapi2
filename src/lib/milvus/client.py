"""
File: /client.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Monday January 5th 2026 9:57:30 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import os
import hashlib

os.environ["GRPC_DNS_RESOLVER"] = "native"

if os.getenv("MILVUS_URI") and not os.getenv("MILVUS_URI").startswith(
    ("http://", "https://")
):
    os.environ["MILVUS_URI"] = f"https://{os.getenv('MILVUS_URI')}"

from pymilvus import MilvusClient as Milvus
from pymilvus import connections, db
from pymilvus.exceptions import ErrorCode, MilvusException
from pymilvus.milvus_client.index import IndexParams

from src.adapters.interfaces.embeddings import VectorStoreClient
from src.config import config
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector

_SEARCH_TIMEOUT_SECONDS = 10.0
_WRITE_BATCH_SIZE = 1000


def _collection_is_loaded(client, store: str, timeout: float | None) -> bool:
    getter = getattr(client, "get_load_state", None)
    if not callable(getter):
        return False
    try:
        state = getter(store, timeout=timeout)
    except Exception:
        return False
    value = state.get("state", state) if isinstance(state, dict) else state
    name = getattr(value, "name", None) or value
    return str(name).rsplit(".", 1)[-1] == "Loaded"


def _collection_has_index(client, store: str, timeout: float | None) -> bool:
    lister = getattr(client, "list_indexes", None)
    if not callable(lister):
        return False
    try:
        indexes = lister(store, field_name="embeddings", timeout=timeout)
    except TypeError:
        try:
            indexes = lister(store, field_name="embeddings")
        except Exception:
            return False
    except Exception:
        return False
    return bool(indexes)


def _create_vector_index(client, store: str, timeout: float | None) -> None:
    try:
        index_params = IndexParams()
        index_params.add_index(
            field_name="embeddings",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        client.create_index(
            collection_name=store,
            index_params=index_params,
            timeout=timeout,
        )
    except Exception as e:
        print(f"[Milvus] Error creating index for collection {store}: {e}")


def string_to_int64(s: str) -> int:
    sha256 = hashlib.sha256(s.encode()).digest()
    return int.from_bytes(sha256[:8], byteorder="big") % (2**63)


def _to_int_id(value) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return string_to_int64(str(value))


class MilvusClient(VectorStoreClient):
    """
    Milvus client.
    """

    def __init__(self):
        self._clients = {}
        self._default_client = None
        self._lock = None
        self._pid = None

    def _get_lock(self):
        if self._lock is None:
            import threading

            self._lock = threading.Lock()
        return self._lock

    def _reset_client_if_forked(self):
        import os as os_module

        current_pid = os_module.getpid()
        if hasattr(self, "_pid") and self._pid is not None and self._pid != current_pid:
            for brain_id in list(self._clients.keys()):
                try:
                    self._clients[brain_id].close()
                except Exception:
                    pass
                del self._clients[brain_id]
            if self._default_client is not None:
                try:
                    self._default_client.close()
                except Exception:
                    pass
                self._default_client = None
        self._pid = current_pid

    def _get_default_client(self):
        """
        Get or create a default Milvus client (without db_name) for database management operations.
        """
        self._reset_client_if_forked()
        if self._default_client is None:
            with self._get_lock():
                self._reset_client_if_forked()
                if self._default_client is None:
                    if config.milvus.uri and config.milvus.token:
                        self._default_client = Milvus(
                            uri=config.milvus.uri,
                            token=config.milvus.token,
                            timeout=30,
                        )
                    elif config.milvus.host and config.milvus.port:
                        uri = f"http://{config.milvus.host}:{config.milvus.port}"
                        self._default_client = Milvus(
                            uri=uri,
                            token=config.milvus.token if config.milvus.token else None,
                            timeout=30,
                        )
                    else:
                        raise ValueError("Invalid Milvus configuration")
        return self._default_client

    def _ensure_database(self, brain_id: str):
        """
        Ensure the database exists, creating it if necessary.
        """
        try:
            if config.milvus.uri and config.milvus.token:
                connections.connect(
                    uri=config.milvus.uri,
                    token=config.milvus.token,
                    timeout=30,
                )
            elif config.milvus.host and config.milvus.port:
                uri = f"http://{config.milvus.host}:{config.milvus.port}"
                connections.connect(
                    uri=uri,
                    token=config.milvus.token if config.milvus.token else None,
                    timeout=30,
                )
            else:
                raise ValueError("Invalid Milvus configuration")

            databases = db.list_database()
            if brain_id not in databases:
                db.create_database(brain_id)
        except Exception as e:
            error_msg = str(e).lower()
            if (
                "already exists" not in error_msg
                and "database not found" not in error_msg
                and "already connected" not in error_msg
            ):
                raise

    def _get_client(self, brain_id: str):
        """
        Get or create a Milvus client for the specified database (brain_id).
        """
        self._reset_client_if_forked()
        if brain_id not in self._clients:
            with self._get_lock():
                self._reset_client_if_forked()
                if brain_id not in self._clients:
                    self._ensure_database(brain_id)
                    if config.milvus.uri and config.milvus.token:
                        self._clients[brain_id] = Milvus(
                            uri=config.milvus.uri,
                            token=config.milvus.token,
                            db_name=brain_id,
                        )
                    elif config.milvus.host and config.milvus.port:
                        uri = f"http://{config.milvus.host}:{config.milvus.port}"
                        self._clients[brain_id] = Milvus(
                            uri=uri,
                            token=config.milvus.token if config.milvus.token else None,
                            db_name=brain_id,
                        )
                    else:
                        raise ValueError("Invalid Milvus configuration")
        return self._clients[brain_id]

    def clear_brain_data(self, brain_id: str) -> None:
        if config.milvus.uri and config.milvus.token:
            connections.connect(
                uri=config.milvus.uri,
                token=config.milvus.token,
                timeout=30,
            )
        elif config.milvus.host and config.milvus.port:
            uri = f"http://{config.milvus.host}:{config.milvus.port}"
            connections.connect(
                uri=uri,
                token=config.milvus.token if config.milvus.token else None,
                timeout=30,
            )
        else:
            raise ValueError("Invalid Milvus configuration")

        self._forget_stores(brain_id)
        if brain_id not in db.list_database():
            return
        client = self._get_client(brain_id)
        for collection in client.list_collections():
            client.drop_collection(collection_name=collection)

    def _forget_stores(self, brain_id: str) -> None:
        self._ready_stores = {
            key for key in getattr(self, "_ready_stores", None) or () if key[0] != brain_id
        }

    def _upsert(self, client, store: str, brain_id: str, rows: list[dict]) -> None:
        try:
            client.upsert(store, rows)
        except MilvusException as error:
            if error.code != ErrorCode.COLLECTION_NOT_FOUND and (
                "can't find collection" not in str(error)
            ):
                raise
            self._forget_stores(brain_id)
            self._ensure_store(store, brain_id)
            client.upsert(store, rows)

    def _ensure_store(
        self,
        store: str,
        brain_id: str,
        timeout: float | None = _SEARCH_TIMEOUT_SECONDS,
    ) -> None:
        """
        Ensure the store exists and is loaded in the specified database.
        """
        client = self._get_client(brain_id)
        if store not in EMBEDDING_STORES_SIZES:
            raise ValueError(f"Store {store} not available")

        ready = getattr(self, "_ready_stores", None)
        if ready is None:
            self._ready_stores = set()
            ready = self._ready_stores
        cache_key = (brain_id, store)
        if cache_key in ready:
            return

        if not client.has_collection(store, timeout=timeout):
            client.create_collection(
                store,
                dimension=EMBEDDING_STORES_SIZES[store],
                vector_field_name="embeddings",
                timeout=timeout,
            )

        if _collection_is_loaded(client, store, timeout):
            ready.add(cache_key)
            return
        if not _collection_has_index(client, store, timeout):
            _create_vector_index(client, store, timeout)
        try:
            client.load_collection(store, timeout=timeout)
        except Exception:
            pass
        ready.add(cache_key)

    def add_vectors(
        self, vectors: list[Vector], store: str, brain_id: str
    ) -> list[str]:
        """
        Add vectors to the vector store.
        """
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)
        vs = [
            {
                **(vector.metadata or {}),
                "id": string_to_int64(str(vector.id)),
                "embeddings": vector.embeddings,
                "uuid": vector.id,
            }
            for vector in vectors
        ]
        for start in range(0, len(vs), _WRITE_BATCH_SIZE):
            self._upsert(client, store, brain_id, vs[start : start + _WRITE_BATCH_SIZE])
        return [v["id"] for v in vs]

    def upsert_staged_vectors(self, vectors: list[Vector], store: str, brain_id: str):
        if not vectors:
            return
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)
        self._upsert(client, store, brain_id, [
            {
                **(vector.metadata or {}),
                "id": string_to_int64(vector.id),
                "embeddings": vector.embeddings,
                "uuid": vector.id,
            }
            for vector in vectors
        ])

    def search_vectors(
        self, data_vector: list[float], brain_id: str, store: str, k: int = 10
    ) -> list[Vector]:
        """
        Search vectors in the vector store and return the top k vectors.
        """
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id, timeout=_SEARCH_TIMEOUT_SECONDS)

        from src.utils.vector_search import ann_overfetch_k, stable_top_k_vectors

        fetch_k = ann_overfetch_k(k)
        _results = client.search(
            store,
            data=[data_vector],
            limit=fetch_k,
            output_fields=["$meta"],
            timeout=_SEARCH_TIMEOUT_SECONDS,
        )
        results = []
        for query_results in _results:
            for result in query_results:
                raw_score = float(result.get("distance", 0.0))
                results.append(
                    Vector(
                        id=str(result["id"]),
                        metadata={
                            k: v
                            for k, v in result.get("entity").items()
                            if k not in ["id", "embeddings", "distance"]
                        },
                        distance=1.0 - raw_score,
                    )
                )
        return stable_top_k_vectors(results, k)

    def get_by_ids(
        self,
        ids: list[str],
        store: str,
        brain_id: str,
        consistency_level: str | None = None,
    ) -> list[Vector]:
        """
        Get vectors by their IDs from the specified database (brain_id).
        """
        if not ids:
            return []
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)
        int_ids = [_to_int_id(item) for item in ids]
        query_kwargs = {
            "collection_name": store,
            "ids": int_ids,
            "output_fields": ["embeddings", "$meta"],
        }
        if consistency_level is not None:
            query_kwargs["consistency_level"] = consistency_level
        collection = client.query(**query_kwargs)
        return [
            Vector(
                id=result.get("uuid", str(result["id"])),
                embeddings=result.get("embeddings"),
                metadata={
                    k: v
                    for k, v in result.items()
                    if k not in ["id", "embeddings", "distance"]
                },
            )
            for result in collection
        ]

    def search_similar_by_ids(
        self,
        vector_ids: list[str],
        brain_id: str,
        store: str,
        min_similarity: float,
        limit: int = 10,
    ) -> dict[str, list[Vector]]:
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)
        try:
            client.load_collection(store)
        except Exception:
            pass

        if not vector_ids:
            return {}

        int_ids = [_to_int_id(item) for item in vector_ids]
        orig_by_int = {_to_int_id(item): item for item in vector_ids}
        expr = "id in [" + ",".join(str(item) for item in int_ids) + "]"
        queried = client.query(
            collection_name=store,
            filter=expr,
            output_fields=["embeddings", "$meta"],
        )
        id_to_emb: dict[str, list[float]] = {}

        for item in queried or []:
            emb = item.get("embeddings")
            if emb is None:
                continue
            orig = item.get("uuid")
            if orig in vector_ids:
                id_to_emb[orig] = emb
            queried_pk = item.get("id")
            if queried_pk is None:
                continue
            mapped = orig_by_int.get(_to_int_id(queried_pk))
            if mapped is not None:
                id_to_emb[mapped] = emb

        data_batch = [id_to_emb.get(v_id) for v_id in vector_ids]
        if not any(data_batch):
            return {v_id: [] for v_id in vector_ids}

        batch_indices = [i for i, emb in enumerate(data_batch) if emb is not None]
        batch_embeddings = [data_batch[i] for i in batch_indices]
        batch_ids = [vector_ids[i] for i in batch_indices]

        out: dict[str, list[Vector]] = {v_id: [] for v_id in vector_ids}
        chunk_size = 10
        for start in range(0, len(batch_embeddings), chunk_size):
            end = start + chunk_size
            chunk_embeddings = batch_embeddings[start:end]
            chunk_ids = batch_ids[start:end]

            raw_results = client.search(
                collection_name=store,
                data=chunk_embeddings,
                limit=max(limit * 5, limit),
                output_fields=["$meta"],
            )

            for idx, query_results in enumerate(raw_results or []):
                origin_uuid = chunk_ids[idx]
                if out.get(origin_uuid):
                    continue

                collected: list[Vector] = []
                for r in query_results or []:
                    r_entity = r.get("entity", {})
                    if r_entity.get("uuid") == origin_uuid:
                        continue
                    raw_score = float(r.get("distance", 0.0))
                    distance = 1.0 - raw_score
                    sim = 1.0 - distance
                    if sim >= min_similarity:
                        collected.append(
                            Vector(
                                id=str(r["id"]),
                                metadata={
                                    k: v
                                    for k, v in r.get("entity", {}).items()
                                    if k not in ["id", "embeddings", "distance"]
                                },
                                distance=distance,
                            )
                        )
                        if len(collected) >= limit:
                            break
                out[origin_uuid] = collected

        return out

    def remove_vectors_by_resource_id(
        self, resource_ids: list[str], store: str, brain_id: str
    ) -> None:
        if not resource_ids:
            return
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)
        quoted = ",".join(f'"{str(item).replace(chr(34), "")}"' for item in resource_ids)
        try:
            client.delete(store, filter=f"resource_id in [{quoted}]")
        except Exception as exc:
            print(f"[Milvus] Failed to remove passage vectors from {store}: {exc}")

    def remove_vectors(self, ids: list[str], store: str, brain_id: str) -> None:
        """
        Remove vectors from the vector store.
        """
        if not ids:
            return
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)
        int_ids = [_to_int_id(item) for item in ids]
        try:
            client.delete(store, ids=int_ids)
        except Exception as e:
            print(f"[Milvus] Failed to remove vectors from {store}: {e}")
            raise

    def list_vectors(
        self,
        store: str,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        include_embeddings: bool = False,
    ) -> tuple[list[Vector], int]:
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)
        try:
            client.load_collection(store)
        except Exception:
            pass

        output_fields = ["$meta"]
        if include_embeddings:
            output_fields.insert(0, "embeddings")

        stats = client.get_collection_stats(store)
        total = int(stats.get("row_count", 0))

        rows = client.query(
            collection_name=store,
            filter="id >= 0",
            output_fields=output_fields,
            limit=limit,
            offset=skip,
        )
        results = []
        for row in rows or []:
            metadata = {
                k: v
                for k, v in row.items()
                if k not in ["id", "embeddings", "distance", "uuid"]
            }
            results.append(
                Vector(
                    id=row.get("uuid", str(row.get("id", ""))),
                    embeddings=row.get("embeddings") if include_embeddings else None,
                    metadata=metadata,
                )
            )
        return results, total

    def all_vectors(self, store: str, brain_id: str, page_size: int) -> list[Vector]:
        if store not in EMBEDDING_STORES_SIZES:
            return []
        client = self._get_client(brain_id)
        if not client.has_collection(store):
            return []
        try:
            client.load_collection(store)
        except Exception:
            pass
        iterator = client.query_iterator(
            collection_name=store,
            batch_size=page_size,
            filter="id >= 0",
            output_fields=["embeddings", "$meta"],
        )
        rows = []
        try:
            while batch := iterator.next():
                rows.extend(batch)
        finally:
            iterator.close()
        ordered = sorted(rows, key=lambda row: str(row.get("uuid") or ""))
        results: list[Vector] = []
        for row in ordered:
            metadata = {
                key: value
                for key, value in row.items()
                if key not in {"id", "embeddings", "distance", "uuid"}
            }
            embeddings = row.get("embeddings")
            if embeddings is not None and not isinstance(embeddings, list):
                embeddings = list(embeddings)
            row_uuid = row.get("uuid")
            if row_uuid and not metadata.get("uuid"):
                metadata["uuid"] = str(row_uuid)
            results.append(
                Vector(
                    id=str(row_uuid or row.get("id") or ""),
                    embeddings=embeddings,
                    metadata=metadata,
                )
            )
        return results

    def vector_dimension(self, store: str, brain_id: str) -> int | None:
        if store not in EMBEDDING_STORES_SIZES:
            return None
        client = self._get_client(brain_id)
        if not client.has_collection(store):
            return None
        info = client.describe_collection(store)
        for field in info.get("fields") or []:
            if field.get("name") != "embeddings":
                continue
            params = field.get("params") or {}
            dim = params.get("dim") or field.get("dim")
            if dim:
                return int(dim)
        return EMBEDDING_STORES_SIZES[store]


_milvus_client = MilvusClient()
