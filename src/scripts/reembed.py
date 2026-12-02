"""Resumable re-embed of pgvector tables into a suffix-named target.

Reads source vector rows (ids, uuid, metadata, and recoverable source text),
embeds with the currently configured provider, and upserts into target tables
with the same ids. Source tables are never modified.

    python -m src.scripts.reembed --brain <id> --source-suffix '' \\
        --target-suffix <suffix>
    python -m src.scripts.reembed --all --source-suffix '' \\
        --target-suffix <suffix> [--batch N] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

STORES = ("nodes", "triplets", "observations", "data", "relationships")
_TEXT_KEYS = ("text", "content", "description", "search_text", "name", "predicate")


@dataclass
class StoreCounts:
    store: str
    source: int = 0
    skipped: int = 0
    embedded: int = 0
    missing_text: int = 0
    dry_run: int = 0


@dataclass
class BrainCounts:
    brain_id: str
    stores: list[StoreCounts] = field(default_factory=list)

    @property
    def source(self) -> int:
        return sum(item.source for item in self.stores)

    @property
    def skipped(self) -> int:
        return sum(item.skipped for item in self.stores)

    @property
    def embedded(self) -> int:
        return sum(item.embedded for item in self.stores)

    @property
    def missing_text(self) -> int:
        return sum(item.missing_text for item in self.stores)


def metadata_source_text(metadata: Optional[dict]) -> Optional[str]:
    if not metadata:
        return None
    for key in _TEXT_KEYS:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            parts = [str(item).strip() for item in value if str(item).strip()]
            if parts:
                return " ".join(parts)
    return None


def plan_reembed_rows(
    rows: Iterable[dict[str, Any]],
    existing_ids: set[int],
) -> tuple[list[dict[str, Any]], StoreCounts]:
    counts = StoreCounts(store="")
    pending: list[dict[str, Any]] = []
    for row in rows:
        counts.source += 1
        int_id = int(row["id"])
        if int_id in existing_ids:
            counts.skipped += 1
            continue
        text = row.get("text") or metadata_source_text(row.get("metadata"))
        if not text:
            counts.missing_text += 1
            continue
        pending.append({**row, "text": text, "id": int_id})
    return pending, counts


def rows_from_embeddings(
    rows: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row, values in zip(rows, embeddings):
        if not values:
            continue
        out.append(
            {
                "id": int(row["id"]),
                "uuid": str(row["uuid"]),
                "embeddings": list(values),
                "metadata": dict(row.get("metadata") or {}),
            }
        )
    return out


def reembed_pending(
    pending: list[dict[str, Any]],
    embed_texts: Callable[[list[str]], list[list[float]]],
    write_rows: Callable[[list[dict[str, Any]]], list[Any]],
    *,
    dry_run: bool,
) -> tuple[int, int]:
    if not pending:
        return 0, 0
    if dry_run:
        return 0, len(pending)
    texts = [str(row["text"]) for row in pending]
    embeddings = embed_texts(texts)
    payload = rows_from_embeddings(pending, embeddings)
    if payload:
        write_rows(payload)
    return len(payload), 0


def _table_exists(cur, table: str) -> bool:
    cur.execute("SELECT to_regclass(%s)", (table,))
    row = cur.fetchone()
    return bool(row and row[0])


def _fetch_text_map(cur, sql: str, ids: list[str]) -> dict[str, str]:
    if not ids:
        return {}
    cur.execute(sql, (ids,))
    mapping: dict[str, str] = {}
    for row in cur.fetchall():
        key = str(row[0] or "")
        value = row[1]
        if key and isinstance(value, str) and value.strip():
            mapping[key] = value.strip()
    return mapping


def fill_missing_texts(brain_id: str, store: str, rows: list[dict[str, Any]]) -> None:
    missing = [row for row in rows if not metadata_source_text(row.get("metadata"))]
    if not missing:
        return
    from src.lib.postgresql._provisioning import borrow, get_brain_pool

    uuids = [str(row["uuid"]) for row in missing]
    resource_ids = [
        str((row.get("metadata") or {}).get("resource_id") or "")
        for row in missing
    ]
    resource_ids = [item for item in resource_ids if item]
    texts: dict[str, str] = {}
    with borrow(get_brain_pool(brain_id)) as conn:
        with conn.cursor() as cur:
            if store == "data" and _table_exists(cur, "data_text_chunks"):
                texts.update(
                    _fetch_text_map(
                        cur,
                        "SELECT id, text FROM data_text_chunks WHERE id = ANY(%s)",
                        resource_ids,
                    )
                )
            elif store == "observations" and _table_exists(cur, "data_observations"):
                texts.update(
                    _fetch_text_map(
                        cur,
                        "SELECT id, text FROM data_observations WHERE id = ANY(%s)",
                        uuids,
                    )
                )
            elif store == "nodes" and _table_exists(cur, "kg_nodes"):
                texts.update(
                    _fetch_text_map(
                        cur,
                        """
                        SELECT uuid,
                               COALESCE(
                                   NULLIF(data->>'search_text', ''),
                                   NULLIF(data->>'name', '')
                               )
                        FROM kg_nodes
                        WHERE uuid = ANY(%s)
                        """,
                        uuids,
                    )
                )
            elif store in ("relationships", "triplets") and _table_exists(
                cur, "kg_relationships"
            ):
                texts.update(
                    _fetch_text_map(
                        cur,
                        """
                        SELECT uuid,
                               COALESCE(
                                   NULLIF(data->>'description', ''),
                                   NULLIF(rel_type, '')
                               )
                        FROM kg_relationships
                        WHERE uuid = ANY(%s)
                        """,
                        uuids,
                    )
                )
    for row in missing:
        resource_id = str((row.get("metadata") or {}).get("resource_id") or "")
        text = texts.get(str(row["uuid"])) or texts.get(resource_id)
        if text:
            row["text"] = text


def _embed_with_adapter(texts: list[str]) -> list[list[float]]:
    from src.adapters.embeddings import RaiseEmbeddingFailureStrategy
    from src.core.instances import embeddings_adapter

    embeddings_adapter.set_failure_strategy(RaiseEmbeddingFailureStrategy())
    vectors = embeddings_adapter.embed_texts(texts)
    return [list(item.embeddings or []) for item in vectors]


def reembed_store(
    *,
    source,
    target,
    brain_id: str,
    store: str,
    batch_size: int,
    dry_run: bool,
    embed_texts: Callable[[list[str]], list[list[float]]] | None = None,
) -> StoreCounts:
    counts = StoreCounts(store=store)
    if not source.store_table_exists(store, brain_id):
        logger.info("brain=%s store=%s source table missing; skipping", brain_id, store)
        return counts
    embed = embed_texts or _embed_with_adapter

    def write_rows(payload: list[dict[str, Any]]) -> list[Any]:
        return target.upsert_embedded_rows(payload, store, brain_id)

    after_id: Optional[int] = None
    while True:
        rows = source.fetch_vector_rows(
            store, brain_id, after_id=after_id, limit=batch_size
        )
        if not rows:
            break
        after_id = rows[-1]["id"]
        fill_missing_texts(brain_id, store, rows)
        batch_ids = [int(row["id"]) for row in rows]
        existing_ids = target.existing_vector_ids(store, brain_id, batch_ids)
        pending, batch_counts = plan_reembed_rows(rows, existing_ids)
        counts.source += batch_counts.source
        counts.skipped += batch_counts.skipped
        counts.missing_text += batch_counts.missing_text
        written, dry = reembed_pending(
            pending,
            embed,
            write_rows,
            dry_run=dry_run,
        )
        counts.embedded += written
        counts.dry_run += dry
    logger.info(
        "brain=%s store=%s source=%s skipped=%s embedded=%s missing_text=%s dry_run=%s",
        brain_id,
        store,
        counts.source,
        counts.skipped,
        counts.embedded,
        counts.missing_text,
        counts.dry_run,
    )
    return counts


def reembed_brain(
    brain_id: str,
    *,
    source_suffix: str,
    target_suffix: str,
    batch_size: int,
    dry_run: bool,
    stores: Iterable[str] = STORES,
    embed_texts: Callable[[list[str]], list[list[float]]] | None = None,
    source_client=None,
    target_client=None,
) -> BrainCounts:
    from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient

    source = source_client or PostgreSQLVectorStoreClient(table_suffix=source_suffix)
    target = target_client or PostgreSQLVectorStoreClient(table_suffix=target_suffix)
    summary = BrainCounts(brain_id=brain_id)
    for store in stores:
        summary.stores.append(
            reembed_store(
                source=source,
                target=target,
                brain_id=brain_id,
                store=store,
                batch_size=batch_size,
                dry_run=dry_run,
                embed_texts=embed_texts,
            )
        )
    return summary


def _brain_ids(brain: Optional[str], all_brains: bool) -> list[str]:
    if brain:
        return [brain]
    if not all_brains:
        raise ValueError("pass --brain or --all")
    from src.lib.postgresql.data import get_postgresql_data_client

    brains = get_postgresql_data_client().get_brains_list()
    return [item.name_key for item in brains]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--brain", help="Brain id to re-embed")
    target.add_argument(
        "--all",
        action="store_true",
        dest="all_brains",
        help="Re-embed every registered brain",
    )
    parser.add_argument(
        "--source-suffix",
        required=True,
        help="Suffix of source vector tables. Empty string keeps vectors_<store>.",
    )
    parser.add_argument(
        "--target-suffix",
        required=True,
        help="Suffix of target vector tables, e.g. a VECTOR_TABLE_SUFFIX value.",
    )
    parser.add_argument("--batch", type=int, default=32, help="Rows per batch")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count work without embedding or writing",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    if args.batch <= 0:
        raise SystemExit("--batch must be a positive integer")
    if args.source_suffix == args.target_suffix:
        raise SystemExit("--source-suffix and --target-suffix must differ")
    from src.config import config

    if config.vector_db != "postgresql":
        raise SystemExit("reembed requires VECTOR_DB=postgresql")

    brains = _brain_ids(args.brain, args.all_brains)
    reports = []
    for brain_id in brains:
        summary = reembed_brain(
            brain_id,
            source_suffix=args.source_suffix,
            target_suffix=args.target_suffix,
            batch_size=args.batch,
            dry_run=args.dry_run,
        )
        reports.append(
            {
                "brain_id": summary.brain_id,
                "source": summary.source,
                "skipped": summary.skipped,
                "embedded": summary.embedded,
                "missing_text": summary.missing_text,
                "stores": [asdict(item) for item in summary.stores],
            }
        )
    json.dump({"dry_run": args.dry_run, "brains": reports}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
