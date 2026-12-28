"""Published read-revision watermark for cache invalidation."""

from __future__ import annotations

import logging
import threading
from typing import Optional

from src.core.read_replica.mode import is_read_only_replica

logger = logging.getLogger(__name__)

REVISION_HEADER = "X-Brain-Revision"
ETAG_HEADER = "ETag"
_READ_STATE_DDL = """
CREATE TABLE IF NOT EXISTS brain_read_state (
    id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    published_revision BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
INSERT INTO brain_read_state (id, published_revision)
VALUES (1, 0)
ON CONFLICT (id) DO NOTHING;
"""
_fallback_lock = threading.Lock()
_fallback_revisions: dict[str, int] = {}
_BUMP_GUARD = threading.local()


def format_etag(revision: int) -> str:
    return f'"{int(revision)}"'


def revision_headers(brain_id: str, revision: int) -> dict[str, str]:
    etag = format_etag(revision)
    return {
        REVISION_HEADER: str(int(revision)),
        ETAG_HEADER: etag,
        "Cache-Control": "private, must-revalidate",
        "X-Brain-ID": brain_id,
    }


def _postgres_enabled() -> bool:
    from src.config import config

    data_db = str(getattr(config, "data_db", "") or "").strip().lower()
    graph_db = str(getattr(config, "graph_db", "") or "").strip().lower()
    vector_db = str(getattr(config, "vector_db", "") or "").strip().lower()
    return "postgresql" in {data_db, graph_db, vector_db} or data_db in {
        "",
        "postgresql",
    }


def ensure_read_state_table(brain_id: str) -> None:
    if is_read_only_replica() or not _postgres_enabled():
        return
    from src.lib.postgresql._naming import brain_db_name
    from src.lib.postgresql._provisioning import borrow, get_brain_pool

    pool = get_brain_pool(brain_id, write=True)
    with borrow(pool) as conn:
        with conn.cursor() as cur:
            cur.execute(_READ_STATE_DDL)
        conn.commit()
    logger.debug("Ensured brain_read_state for %s", brain_db_name(brain_id))


def _read_postgres_revision(brain_id: str) -> Optional[int]:
    from src.lib.postgresql._provisioning import borrow, get_brain_pool

    try:
        pool = get_brain_pool(brain_id)
        with borrow(pool) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT published_revision FROM brain_read_state WHERE id = 1"
                )
                row = cur.fetchone()
        if not row:
            return 0
        return int(row[0])
    except Exception as exc:
        logger.debug("published revision lookup failed for %s: %s", brain_id, exc)
        return None


def get_published_revision(brain_id: str) -> int:
    if not brain_id:
        return 0
    if _postgres_enabled():
        revision = _read_postgres_revision(brain_id)
        if revision is not None:
            return revision
    with _fallback_lock:
        return int(_fallback_revisions.get(brain_id, 0))


_BUMP_SQL = """
INSERT INTO brain_read_state (id, published_revision, updated_at)
VALUES (1, 1, NOW())
ON CONFLICT (id) DO UPDATE SET
    published_revision = brain_read_state.published_revision + 1,
    updated_at = NOW()
RETURNING published_revision
"""


def bump_revision_on_connection(conn) -> Optional[int]:
    with conn.cursor() as cur:
        cur.execute(_READ_STATE_DDL)
        cur.execute(_BUMP_SQL)
        row = cur.fetchone()
    if not row:
        return None
    return int(row[0])


def _bump_postgres_revision(brain_id: str) -> Optional[int]:
    from src.lib.postgresql._provisioning import borrow, get_brain_pool

    ensure_read_state_table(brain_id)
    pool = get_brain_pool(brain_id, write=True)
    with borrow(pool) as conn:
        revision = bump_revision_on_connection(conn)
        conn.commit()
    return revision


def bump_published_revision(brain_id: str) -> int:
    if not brain_id or is_read_only_replica():
        return get_published_revision(brain_id) if brain_id else 0
    if getattr(_BUMP_GUARD, "active", False):
        return get_published_revision(brain_id)
    _BUMP_GUARD.active = True
    try:
        if _postgres_enabled():
            try:
                revision = _bump_postgres_revision(brain_id)
                if revision is not None:
                    with _fallback_lock:
                        _fallback_revisions[brain_id] = revision
                    return revision
            except Exception:
                logger.debug(
                    "Failed to bump published revision for brain %s",
                    brain_id,
                    exc_info=True,
                )
        with _fallback_lock:
            nxt = int(_fallback_revisions.get(brain_id, 0)) + 1
            _fallback_revisions[brain_id] = nxt
            return nxt
    finally:
        _BUMP_GUARD.active = False


def reset_revision_state_for_tests() -> None:
    with _fallback_lock:
        _fallback_revisions.clear()
