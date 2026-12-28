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
from pymilvus.milvus_client.index import IndexParams

from src.adapters.interfaces.embeddings import VectorStoreClient
from src.config import config
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector


def string_to_int64(s: str) -> int:
    sha256 = hashlib.sha256(s.encode()).digest()
    return int.from_bytes(sha256[:8], byteorder="big") % (2**63)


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

    def _shared_database(self) -> bool:
        return bool(getattr(config.milvus, "single_database", None))

    def _physical_database(self, brain_id: str) -> str:
        override = getattr(config.milvus, "single_database", None)
        if override:
            return override
        return brain_id

    def _quote_filter_value(self, value: str) -> str:
        return str(value).replace("\\", "\\\\").replace('"', '\\"')

    def _brain_filter(self, brain_id: str) -> str | None:
        if not self._shared_database():
            return None
        return f'brain_id == "{self._quote_filter_value(brain_id)}"'

    def _combine_filters(self, *parts: str | None) -> str | None:
        clauses = [part for part in parts if part]
        if not clauses:
            return None
        return " && ".join(clauses)

    def _vector_pk(self, brain_id: str, vector_id: str) -> int:
        if self._shared_database():
            return string_to_int64(f"{brain_id}:{vector_id}")
        return hash(vector_id) % (2**63)

    def _ensure_database(self, brain_id: str):
        """
        Ensure the database exists, creating it if necessary.
        """
        db_name = self._physical_database(brain_id)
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
            if db_name not in databases:
                db.create_database(db_name)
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
        db_name = self._physical_database(brain_id)
        self._reset_client_if_forked()
        if db_name not in self._clients:
            with self._get_lock():
                self._reset_client_if_forked()
                if db_name not in self._clients:
                    self._ensure_database(brain_id)
                    if config.milvus.uri and config.milvus.token:
                        self._clients[db_name] = Milvus(
                            uri=config.milvus.uri,
                            token=config.milvus.token,
                            db_name=db_name,
                        )
                    elif config.milvus.host and config.milvus.port:
                        uri = f"http://{config.milvus.host}:{config.milvus.port}"
                        self._clients[db_name] = Milvus(
                            uri=uri,
                            token=config.milvus.token if config.milvus.token else None,
                            db_name=db_name,
                        )
                    else:
                        raise ValueError("Invalid Milvus configuration")
        return self._clients[db_name]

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

        if self._shared_database():
            client = self._get_client(brain_id)
            filt = self._brain_filter(brain_id)
            for collection in client.list_collections():
                try:
                    client.delete(collection_name=collection, filter=filt)
                except Exception as exc:
                    print(f"[Milvus] Failed to clear {collection} for {brain_id}: {exc}")
            return

        if brain_id not in db.list_database():
            return
        client = self._get_client(brain_id)
        for collection in client.list_collections():
            client.drop_collection(collection_name=collection)

    def _collection_vector_dim(self, client, store: str) -> int | None:
        try:
            desc = client.describe_collection(store)
        except Exception:
            return None
        fields = desc.get("fields") or []
        schema = desc.get("schema")
        if not fields and isinstance(schema, dict):
            fields = schema.get("fields") or []
        for field in fields:
            if not isinstance(field, dict) or field.get("name") != "embeddings":
                continue
            params = field.get("params") or {}
            dim = params.get("dim") if isinstance(params, dict) else None
            if dim is None:
                dim = field.get("dim")
            if dim is not None:
                return int(dim)
        return None

    def _ensure_store(self, store: str, brain_id: str) -> None:
        """
        Ensure the store exists and is loaded in the specified database.
        """
        client = self._get_client(brain_id)
        if store not in EMBEDDING_STORES_SIZES:
            raise ValueError(f"Store {store} not available")

        expected_dim = EMBEDDING_STORES_SIZES[store]
        collection_created = False
        if client.has_collection(store):
            existing_dim = self._collection_vector_dim(client, store)
            if existing_dim is not None and existing_dim != expected_dim:
                raise ValueError(
                    f"Milvus collection {store!r} in database "
                    f"{self._physical_database(brain_id)!r} has dim {existing_dim}, "
                    f"expected {expected_dim}. Point MILVUS_SINGLE_DATABASE at an "
                    f"empty database."
                )
        else:
            client.create_collection(
                store,
                dimension=expected_dim,
                vector_field_name="embeddings",
            )
            collection_created = True

        if collection_created:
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
                )
            except Exception as e:
                print(f"[Milvus] Error creating index for collection {store}: {e}")

        try:
            client.load_collection(store)
        except Exception:
            pass

    def add_vectors(
        self, vectors: list[Vector], store: str, brain_id: str
    ) -> list[str]:
        """
        Add vectors to the vector store.
        """
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)
        vs = []
        for vector in vectors:
            row = {
                "id": self._vector_pk(brain_id, vector.id),
                "embeddings": vector.embeddings,
                "uuid": vector.id,
                **(vector.metadata or {}),
            }
            if self._shared_database():
                row["brain_id"] = brain_id
            vs.append(row)
        client.insert(
            store,
            vs,
        )
        return [v["id"] for v in vs]

    def search_vectors(
        self, data_vector: list[float], brain_id: str, store: str, k: int = 10
    ) -> list[Vector]:
        """
        Search vectors in the vector store and return the top k vectors.
        """
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)

        try:
            client.load_collection(store)
        except Exception:
            pass

        from src.utils.vector_search import ann_overfetch_k, stable_top_k_vectors

        fetch_k = ann_overfetch_k(k)
        search_kwargs = {
            "data": [data_vector],
            "limit": fetch_k,
            "output_fields": ["$meta"],
        }
        filt = self._brain_filter(brain_id)
        if filt:
            search_kwargs["filter"] = filt
        _results = client.search(store, **search_kwargs)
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

    def _query_ids(self, brain_id: str, ids: list) -> list:
        out = []
        for item in ids:
            text = str(item)
            if text.lstrip("-").isdigit():
                out.append(int(text))
            else:
                out.append(self._vector_pk(brain_id, text))
        return out

    def get_by_ids(self, ids: list[str], store: str, brain_id: str) -> list[Vector]:
        """
        Get vectors by their IDs from the specified database (brain_id).
        """
        if not ids:
            return []
        client = self._get_client(brain_id)
        self._ensure_store(store, brain_id)
        collection = client.query(
            collection_name=store,
            ids=self._query_ids(brain_id, ids),
            output_fields=["embeddings", "$meta"],
        )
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

        expr = self._combine_filters(
            self._brain_filter(brain_id),
            "id in [" + ",".join(str(v) for v in vector_ids) + "]",
        )
        queried = client.query(
            collection_name=store,
            filter=expr,
            output_fields=["embeddings", "$meta"],
        )
        id_to_emb: dict[str, list[float]] = {}

        for item in queried or []:
            emb = item.get("embeddings") or item.get("embeddings")
            uuid = item.get("id")
            if emb is not None and uuid:
                id_to_emb[uuid] = emb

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

            similar_kwargs = {
                "collection_name": store,
                "data": chunk_embeddings,
                "limit": max(limit * 5, limit),
                "output_fields": ["$meta"],
            }
            filt = self._brain_filter(brain_id)
            if filt:
                similar_kwargs["filter"] = filt
            raw_results = client.search(**similar_kwargs)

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
        quoted = ",".join(
            f'"{self._quote_filter_value(str(item))}"' for item in resource_ids
        )
        try:
            client.delete(
                store,
                filter=self._combine_filters(
                    self._brain_filter(brain_id),
                    f"resource_id in [{quoted}]",
                ),
            )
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
        try:
            if self._shared_database():
                quoted = ",".join(
                    f'"{self._quote_filter_value(str(item))}"' for item in ids
                )
                client.delete(
                    store,
                    filter=self._combine_filters(
                        self._brain_filter(brain_id),
                        f"uuid in [{quoted}]",
                    ),
                )
            else:
                client.delete(store, ids=ids)
        except Exception as e:
            print(f"[Milvus] Failed to remove vectors from {store}: {e}")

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

        output_fields = ["uuid", "$meta"]
        if include_embeddings:
            output_fields.insert(0, "embeddings")

        stats = client.get_collection_stats(store)
        total = int(stats.get("row_count", 0))

        rows = client.query(
            collection_name=store,
            filter=self._brain_filter(brain_id) or "id >= 0",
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

    def page_vectors(
        self, store: str, brain_id: str, *, limit: int, offset: int
    ) -> list[Vector]:
        if store not in EMBEDDING_STORES_SIZES or limit <= 0:
            return []
        client = self._get_client(brain_id)
        if not client.has_collection(store):
            return []
        try:
            client.load_collection(store)
        except Exception:
            pass
        rows = client.query(
            collection_name=store,
            filter=self._brain_filter(brain_id) or "id >= 0",
            output_fields=["embeddings", "uuid", "$meta"],
            limit=limit,
            offset=offset,
        )
        ordered = sorted(rows or [], key=lambda row: str(row.get("uuid") or ""))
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
        return self._collection_vector_dim(client, store)


_milvus_client = MilvusClient()
