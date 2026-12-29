"""
File: /vectors.py
Project: postgresql
Created Date: Sunday May 24th 2026
Author: Christian Nonis <alch.infoemail@gmail.com>
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
import re
import threading
from typing import Any, Iterator, Optional

import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector

from src.adapters.interfaces.embeddings import VectorStoreClient
from src.config import config
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.lib.postgresql.read_query import READ_QUERY_TIMEOUT_MS

from .write_track import WriteTrackingConnection
from ._provisioning import (
    borrow,
    clear_brain_database,
    ensure_brain_database,
    get_brain_pool,
)


logger = logging.getLogger(__name__)


_STORE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_TABLE_SUFFIX_RE = re.compile(r"^[A-Za-z0-9_]*$")


class VectorDimensionMismatchError(RuntimeError):
    """Existing pgvector table dimension does not match configured EMBEDDING_*_DIMENSION."""


def string_to_int64(s: str) -> int:
    sha256 = hashlib.sha256(s.encode()).digest()
    return int.from_bytes(sha256[:8], byteorder="big") % (2**63)


def _to_int_id(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return string_to_int64(value)
    return string_to_int64(str(value))


def _safe_store(store: str) -> str:
    if not _STORE_NAME_RE.match(store):
        raise ValueError(f"Invalid store name: {store}")
    return store


def resolve_vector_table_suffix(suffix: Optional[str] = None) -> str:
    if suffix is None:
        suffix = getattr(config, "vector_table_suffix", "") or ""
    value = str(suffix)
    if not _TABLE_SUFFIX_RE.match(value):
        raise ValueError(
            f"Invalid VECTOR_TABLE_SUFFIX: {value!r}. "
            "Use only letters, digits, and underscore."
        )
    return value


def vector_table_name(store: str, suffix: Optional[str] = None) -> str:
    return f"vectors_{_safe_store(store)}{resolve_vector_table_suffix(suffix)}"


def _table_name(store: str, suffix: Optional[str] = None) -> str:
    return vector_table_name(store, suffix)


def _vector_index_ddl(
    table: str, dimension: int, *, search_enabled: bool | None = None
) -> str:
    dim = int(dimension)
    if search_enabled is None:
        search_enabled = bool(config.search_enabled)
    if dim <= 2000:
        return f"""
            CREATE INDEX IF NOT EXISTS idx_{table}_embeddings
                ON {table} USING hnsw (embeddings vector_cosine_ops);
            """
    if not search_enabled:
        return ""
    return f"""
            CREATE INDEX IF NOT EXISTS idx_{table}_embeddings_halfvec
                ON {table} USING hnsw
                ((embeddings::halfvec({dim})) halfvec_cosine_ops);
            """


def _uses_halfvec_ann(dimension: int, *, search_enabled: bool | None = None) -> bool:
    if search_enabled is None:
        search_enabled = bool(config.search_enabled)
    try:
        dim = int(dimension)
    except (TypeError, ValueError):
        return False
    return search_enabled and dim > 2000


def _table_vector_dimension(cur: psycopg2.extensions.cursor, table: str) -> Optional[int]:
    cur.execute(
        """
        SELECT a.atttypmod
        FROM pg_attribute a
        JOIN pg_class c ON a.attrelid = c.oid
        JOIN pg_namespace n ON c.relnamespace = n.oid
        WHERE c.relname = %s
          AND a.attname = 'embeddings'
          AND NOT a.attisdropped
          AND n.nspname = current_schema()
        """,
        (table,),
    )
    row = cur.fetchone()
    if not row or row[0] is None or row[0] < 1:
        return None
    return int(row[0])


class PostgreSQLVectorStoreClient(VectorStoreClient):
    """
    Vector store backed by PostgreSQL with the pgvector extension.

    Each brain owns its own database (`brain_<sanitized_id>`); per-store tables
    live inside that database with no `brain_id` column. The `vector` extension
    is enabled lazily, once per brain database.
    """

    def __init__(self, table_suffix: Optional[str] = None):
        self._lock = threading.RLock()
        self._brain_extensions_ready: set[str] = set()
        self._initialized_stores: set[str] = set()
        self._table_suffix_override = table_suffix

    def _store_table(self, store: str) -> str:
        return vector_table_name(
            store, getattr(self, "_table_suffix_override", None)
        )

    def _store_init_key(self, store: str, brain_id: str) -> str:
        return f"{brain_id}:{self._store_table(store)}"

    @contextmanager
    def _connection(self, brain_id: str) -> Iterator[psycopg2.extensions.connection]:
        self._ensure_extension(brain_id)
        with borrow(get_brain_pool(brain_id)) as conn:
            register_vector(conn)
            yield WriteTrackingConnection(conn, brain_id)

    def _ensure_extension(self, brain_id: str) -> None:
        if brain_id in self._brain_extensions_ready:
            return
        with self._lock:
            if brain_id in self._brain_extensions_ready:
                return
            from src.core.read_replica.mode import is_read_only_replica

            if is_read_only_replica():
                self._brain_extensions_ready.add(brain_id)
                return
            ensure_brain_database(brain_id)
            with borrow(get_brain_pool(brain_id, write=True)) as conn:
                with conn.cursor() as cur:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.commit()
            self._brain_extensions_ready.add(brain_id)

    def clear_brain_data(self, brain_id: str) -> None:
        clear_brain_database(brain_id, table_prefixes=("vectors_",))
        from src.core.read_replica.revision import bump_published_revision

        bump_published_revision(brain_id)

    def _ensure_store(self, store: str, brain_id: str) -> None:
        if store not in EMBEDDING_STORES_SIZES:
            raise ValueError(f"Store {store} not available")
        key = self._store_init_key(store, brain_id)
        if key in self._initialized_stores:
            return
        with self._lock:
            if key in self._initialized_stores:
                return
            from src.core.read_replica.mode import is_read_only_replica

            if is_read_only_replica():
                self._initialized_stores.add(key)
                return
            dimension = EMBEDDING_STORES_SIZES[store]
            table = self._store_table(store)
            index_ddl = _vector_index_ddl(table, dimension)
            ddl = f"""
            CREATE TABLE IF NOT EXISTS {table} (
                id BIGINT PRIMARY KEY,
                uuid TEXT NOT NULL,
                embeddings vector({dimension}),
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
            );
            CREATE INDEX IF NOT EXISTS idx_{table}_uuid
                ON {table} (uuid);
            {index_ddl}
            """
            with self._connection(brain_id) as conn:
                with conn.cursor() as cur:
                    existing_dim = _table_vector_dimension(cur, table)
                    if existing_dim is not None and existing_dim != dimension:
                        message = (
                            f"Vector table {table} for brain {brain_id} has "
                            f"dimension {existing_dim}, but the configured "
                            f"EMBEDDING_*_DIMENSION is {dimension}. Refusing to "
                            "DROP or recreate the table. Set VECTOR_TABLE_SUFFIX "
                            "to write a new table beside the existing one, or "
                            "restore matching dimensions."
                        )
                        logger.error(message)
                        conn.rollback()
                        raise VectorDimensionMismatchError(message)
                    try:
                        cur.execute(ddl)
                    except Exception as exc:
                        if _uses_halfvec_ann(dimension):
                            raise RuntimeError(
                                "SEARCH_ENABLED=true requires a halfvec HNSW index "
                                f"on {table} (dimension {dimension} > 2000). "
                                "The vector backend could not create it: "
                                f"{exc}"
                            ) from exc
                        raise
                conn.commit()
            self._initialized_stores.add(key)

    def store_table_exists(self, store: str, brain_id: str) -> bool:
        table = self._store_table(store)
        with self._connection(brain_id) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass(%s)", (table,))
                row = cur.fetchone()
        return bool(row and row[0])

    def list_vector_ids(self, store: str, brain_id: str) -> set[int]:
        if not self.store_table_exists(store, brain_id):
            return set()
        table = self._store_table(store)
        with self._connection(brain_id) as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT id FROM {table}")
                return {int(row[0]) for row in cur.fetchall()}

    def existing_vector_ids(
        self, store: str, brain_id: str, ids: list[int]
    ) -> set[int]:
        if not ids or not self.store_table_exists(store, brain_id):
            return set()
        table = self._store_table(store)
        with self._connection(brain_id) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT id FROM {table} WHERE id = ANY(%s)",
                    (list(ids),),
                )
                return {int(row[0]) for row in cur.fetchall()}

    def fetch_reembed_fingerprints(
        self, store: str, brain_id: str, ids: list[int]
    ) -> dict[int, str]:
        if not ids or not self.store_table_exists(store, brain_id):
            return {}
        table = self._store_table(store)
        with self._connection(brain_id) as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    f"SELECT id, metadata FROM {table} WHERE id = ANY(%s)",
                    (list(ids),),
                )
                rows = cur.fetchall()
        out: dict[int, str] = {}
        for row in rows:
            metadata = dict(row.get("metadata") or {})
            fingerprint = metadata.get("_reembed_fp")
            if fingerprint:
                out[int(row["id"])] = str(fingerprint)
        return out

    def delete_vector_ids(
        self, ids: list[int], store: str, brain_id: str
    ) -> int:
        if not ids or not self.store_table_exists(store, brain_id):
            return 0
        table = self._store_table(store)
        with self._connection(brain_id) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {table} WHERE id = ANY(%s)",
                    (list(ids),),
                )
                deleted = int(cur.rowcount or 0)
            conn.commit()
        return deleted

    def fetch_vector_rows(
        self,
        store: str,
        brain_id: str,
        *,
        after_id: Optional[int] = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if not self.store_table_exists(store, brain_id):
            return []
        table = self._store_table(store)
        with self._connection(brain_id) as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                if after_id is None:
                    cur.execute(
                        f"""
                        SELECT id, uuid, metadata
                        FROM {table}
                        ORDER BY id
                        LIMIT %s
                        """,
                        (limit,),
                    )
                else:
                    cur.execute(
                        f"""
                        SELECT id, uuid, metadata
                        FROM {table}
                        WHERE id > %s
                        ORDER BY id
                        LIMIT %s
                        """,
                        (after_id, limit),
                    )
                rows = cur.fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            metadata = dict(row["metadata"] or {})
            results.append(
                {
                    "id": int(row["id"]),
                    "uuid": str(row["uuid"] or row["id"]),
                    "metadata": metadata,
                }
            )
        return results

    def add_vectors(
        self, vectors: list[Vector], store: str, brain_id: str
    ) -> list[str]:
        if not vectors:
            return []
        self._ensure_store(store, brain_id)
        table = self._store_table(store)
        rows = []
        ids: list[int] = []
        for vector in vectors:
            int_id = string_to_int64(vector.id)
            ids.append(int_id)
            metadata = dict(vector.metadata or {})
            metadata.pop("id", None)
            metadata.pop("embeddings", None)
            metadata.pop("distance", None)
            rows.append(
                (
                    int_id,
                    vector.id,
                    vector.embeddings,
                    json.dumps(metadata, default=str),
                )
            )
        with self._connection(brain_id) as conn:
            with conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    f"""
                    INSERT INTO {table}
                        (id, uuid, embeddings, metadata)
                    VALUES %s
                    ON CONFLICT (id) DO UPDATE SET
                        uuid = EXCLUDED.uuid,
                        embeddings = EXCLUDED.embeddings,
                        metadata = EXCLUDED.metadata
                    """,
                    rows,
                    template="(%s, %s, %s, %s::jsonb)",
                )
            conn.commit()
        return ids

    def upsert_embedded_rows(
        self,
        rows: list[dict[str, Any]],
        store: str,
        brain_id: str,
    ) -> list[int]:
        if not rows:
            return []
        self._ensure_store(store, brain_id)
        table = self._store_table(store)
        payload = []
        ids: list[int] = []
        for row in rows:
            int_id = int(row["id"])
            ids.append(int_id)
            metadata = dict(row.get("metadata") or {})
            metadata.pop("id", None)
            metadata.pop("embeddings", None)
            metadata.pop("distance", None)
            payload.append(
                (
                    int_id,
                    str(row["uuid"]),
                    row["embeddings"],
                    json.dumps(metadata, default=str),
                )
            )
        with self._connection(brain_id) as conn:
            with conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    f"""
                    INSERT INTO {table}
                        (id, uuid, embeddings, metadata)
                    VALUES %s
                    ON CONFLICT (id) DO UPDATE SET
                        uuid = EXCLUDED.uuid,
                        embeddings = EXCLUDED.embeddings,
                        metadata = EXCLUDED.metadata
                    """,
                    payload,
                    template="(%s, %s, %s, %s::jsonb)",
                )
            conn.commit()
        return ids

    def search_vectors(
        self, data_vector: list[float], brain_id: str, store: str, k: int = 10
    ) -> list[Vector]:
        from src.utils.vector_search import ann_overfetch_k, stable_top_k_vectors

        self._ensure_store(store, brain_id)
        if k <= 0:
            return []
        table = self._store_table(store)
        fetch_k = ann_overfetch_k(k)
        dimension = EMBEDDING_STORES_SIZES[store]
        use_halfvec = _uses_halfvec_ann(dimension)
        if use_halfvec:
            order_sql = (
                f"embeddings::halfvec({dimension}) "
                f"<=> (%s::vector)::halfvec({dimension})"
            )
        else:
            order_sql = "embeddings <=> %s::vector"
        with self._connection(brain_id) as conn:
            previous_autocommit = conn.autocommit
            try:
                if previous_autocommit:
                    conn.autocommit = False
                with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                    cur.execute(
                        f"SET LOCAL statement_timeout = {int(READ_QUERY_TIMEOUT_MS)}"
                    )
                    cur.execute(
                        "SELECT set_config('hnsw.ef_search', %s, true)",
                        (str(max(100, fetch_k)),),
                    )
                    cur.execute(
                        f"""
                    SELECT id, uuid, metadata,
                           (embeddings <=> %s::vector) AS distance
                    FROM {table}
                    ORDER BY {order_sql}, uuid ASC, id ASC
                    LIMIT %s
                    """,
                        (data_vector, data_vector, fetch_k),
                    )
                    rows = cur.fetchall()
                conn.rollback()
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
            finally:
                try:
                    conn.autocommit = previous_autocommit
                except Exception:
                    pass
        results: list[Vector] = []
        for row in rows:
            metadata = dict(row["metadata"] or {})
            row_uuid = row.get("uuid")
            if row_uuid and not metadata.get("uuid"):
                metadata["uuid"] = str(row_uuid)
            results.append(
                Vector(
                    id=str(row_uuid or row["id"]),
                    metadata=metadata,
                    distance=float(row["distance"]),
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
        del consistency_level
        if not ids:
            return []
        self._ensure_store(store, brain_id)
        table = self._store_table(store)
        int_ids = [_to_int_id(i) for i in ids]
        with self._connection(brain_id) as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    f"""
                    SELECT id, uuid, embeddings, metadata
                    FROM {table}
                    WHERE id = ANY(%s)
                    """,
                    (int_ids,),
                )
                rows = cur.fetchall()
        results: list[Vector] = []
        for row in rows:
            embeddings = row["embeddings"]
            if embeddings is not None and not isinstance(embeddings, list):
                embeddings = list(embeddings)
            results.append(
                Vector(
                    id=row["uuid"] or str(row["id"]),
                    embeddings=embeddings,
                    metadata=dict(row["metadata"] or {}),
                )
            )
        return results

    def search_similar_by_ids(
        self,
        vector_ids: list[str],
        brain_id: str,
        store: str,
        min_similarity: float,
        limit: int = 10,
    ) -> dict[str, list[Vector]]:
        if not vector_ids:
            return {}
        self._ensure_store(store, brain_id)
        table = self._store_table(store)
        int_ids = [_to_int_id(i) for i in vector_ids]

        with self._connection(brain_id) as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    f"""
                    SELECT id, uuid, embeddings
                    FROM {table}
                    WHERE id = ANY(%s)
                    """,
                    (int_ids,),
                )
                origin_rows = cur.fetchall()
        embeddings_by_id: dict[int, list[float]] = {}
        for row in origin_rows:
            embedding = row["embeddings"]
            if embedding is None:
                continue
            embeddings_by_id[row["id"]] = [float(value) for value in embedding]

        out: dict[str, list[Vector]] = {str(v_id): [] for v_id in vector_ids}
        if not embeddings_by_id:
            return out

        fetch_limit = max(limit * 5, limit) + 1
        with self._connection(brain_id) as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                for origin_id, embedding in embeddings_by_id.items():
                    cur.execute(
                        f"""
                        SELECT id, uuid, metadata,
                               (embeddings <=> %s::vector) AS distance
                        FROM {table}
                        ORDER BY embeddings <=> %s::vector
                        LIMIT %s
                        """,
                        (embedding, embedding, fetch_limit),
                    )
                    rows = cur.fetchall()
                    collected: list[Vector] = []
                    for row in rows:
                        if row["id"] == origin_id:
                            continue
                        distance = float(row["distance"])
                        similarity = 1.0 - distance
                        if similarity < min_similarity:
                            continue
                        collected.append(
                            Vector(
                                id=str(row["id"]),
                                metadata=dict(row["metadata"] or {}),
                                distance=distance,
                            )
                        )
                        if len(collected) >= limit:
                            break
                    out[str(origin_id)] = collected
        return out

    def remove_vectors_by_resource_id(
        self, resource_ids: list[str], store: str, brain_id: str
    ) -> None:
        if not resource_ids:
            return
        self._ensure_store(store, brain_id)
        table = self._store_table(store)
        with self._connection(brain_id) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {table} WHERE metadata->>'resource_id' = ANY(%s)",
                    (list(resource_ids),),
                )
            conn.commit()

    def remove_vectors(self, ids: list[str], store: str, brain_id: str) -> None:
        if not ids:
            return
        self._ensure_store(store, brain_id)
        table = self._store_table(store)
        int_ids = [_to_int_id(i) for i in ids]
        try:
            with self._connection(brain_id) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        DELETE FROM {table}
                        WHERE id = ANY(%s)
                        """,
                        (int_ids,),
                    )
                conn.commit()
        except Exception as exc:
            print(f"[PostgreSQLVectorStore] Failed to remove vectors from {store}: {exc}")

    def list_vectors(
        self,
        store: str,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        include_embeddings: bool = False,
    ) -> tuple[list[Vector], int]:
        self._ensure_store(store, brain_id)
        table = self._store_table(store)
        embedding_col = ", embeddings" if include_embeddings else ""
        with self._connection(brain_id) as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(f"SELECT COUNT(*) AS total FROM {table}")
                total = int(cur.fetchone()["total"])
                cur.execute(
                    f"""
                    SELECT id, uuid, metadata{embedding_col}
                    FROM {table}
                    ORDER BY id
                    LIMIT %s OFFSET %s
                    """,
                    (limit, skip),
                )
                rows = cur.fetchall()
        results: list[Vector] = []
        for row in rows:
            embeddings = None
            if include_embeddings:
                embeddings = row.get("embeddings")
                if embeddings is not None and not isinstance(embeddings, list):
                    embeddings = list(embeddings)
            results.append(
                Vector(
                    id=row["uuid"] or str(row["id"]),
                    embeddings=embeddings,
                    metadata=dict(row["metadata"] or {}),
                )
            )
        return results, total


    def page_vectors(
        self, store: str, brain_id: str, *, limit: int, offset: int
    ) -> list[Vector]:
        if store not in EMBEDDING_STORES_SIZES or limit <= 0:
            return []
        table = self._store_table(store)
        with self._connection(brain_id) as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute("SELECT to_regclass(%s) AS rel", (table,))
                found = cur.fetchone()
                if not found or not found["rel"]:
                    return []
                cur.execute(
                    f"""
                    SELECT id, uuid, embeddings, metadata
                    FROM {table}
                    ORDER BY uuid
                    LIMIT %s OFFSET %s
                    """,
                    (limit, offset),
                )
                rows = cur.fetchall()
        results: list[Vector] = []
        for row in rows:
            embeddings = row["embeddings"]
            if embeddings is not None and not isinstance(embeddings, list):
                embeddings = list(embeddings)
            metadata = dict(row["metadata"] or {})
            if row.get("uuid") and not metadata.get("uuid"):
                metadata["uuid"] = str(row["uuid"])
            results.append(
                Vector(
                    id=str(row["uuid"] or row["id"]),
                    embeddings=embeddings,
                    metadata=metadata,
                )
            )
        return results

    def vector_dimension(self, store: str, brain_id: str) -> Optional[int]:
        if store not in EMBEDDING_STORES_SIZES:
            return None
        table = self._store_table(store)
        with self._connection(brain_id) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass(%s)", (table,))
                found = cur.fetchone()
                if not found or not found[0]:
                    return None
                return _table_vector_dimension(cur, table)


_postgresql_vector_store_client: Optional[PostgreSQLVectorStoreClient] = None


def get_postgresql_vector_store_client() -> PostgreSQLVectorStoreClient:
    global _postgresql_vector_store_client
    if _postgresql_vector_store_client is None:
        _postgresql_vector_store_client = PostgreSQLVectorStoreClient()
    return _postgresql_vector_store_client
