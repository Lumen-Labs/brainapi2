"""Resumable re-embed of pgvector tables into a suffix-named target.

Rebuilds each store's embed text the way ingestion does, embeds with the
currently configured provider, and upserts into target tables with the same
ids. Source tables are never modified.

    python -m src.scripts.reembed --brain <id> --source-suffix '' \\
        --target-suffix <suffix>
    python -m src.scripts.reembed --all --source-suffix '' \\
        --target-suffix <suffix> [--batch N] [--dry-run]
        [--refresh] [--force-ids 1,2] [--reconcile] [--reconcile-only]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

STORES = ("nodes", "triplets", "observations", "data", "relationships")
REEMBED_FP_KEY = "_reembed_fp"


@dataclass
class StoreCounts:
    store: str
    source: int = 0
    skipped: int = 0
    embedded: int = 0
    missing_text: int = 0
    refreshed: int = 0
    deleted: int = 0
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

    @property
    def refreshed(self) -> int:
        return sum(item.refreshed for item in self.stores)

    @property
    def deleted(self) -> int:
        return sum(item.deleted for item in self.stores)


def _strip_fp(metadata: Optional[dict]) -> dict:
    cleaned = dict(metadata or {})
    cleaned.pop(REEMBED_FP_KEY, None)
    return cleaned


def source_fingerprint(row: dict[str, Any], text: Optional[str]) -> str:
    payload = {
        "id": int(row["id"]),
        "uuid": str(row.get("uuid") or ""),
        "metadata": _strip_fp(row.get("metadata")),
        "text": text or "",
    }
    blob = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _entity_uuid(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    return str(metadata.get("uuid") or row.get("uuid") or "")


def ingestion_text_for_row(
    store: str,
    row: dict[str, Any],
    sidecar: dict[str, Any],
) -> Optional[str]:
    metadata = row.get("metadata") or {}
    if store == "nodes":
        from src.core.search.catalog_graph import node_embed_text

        node_uuid = _entity_uuid(row)
        kg = (sidecar.get("nodes") or {}).get(node_uuid) or {}
        search_text = str(kg.get("search_text") or "").strip()
        name = str(kg.get("name") or metadata.get("name") or "").strip()
        text, _ = node_embed_text(
            SimpleNamespace(
                name=name,
                uuid=node_uuid,
                properties={"search_text": search_text},
            )
        )
        return text.strip() or None

    if store in ("relationships", "triplets"):
        rel_uuid = _entity_uuid(row)
        rel = (sidecar.get("relationships") or {}).get(rel_uuid)
        if rel is None:
            node_ids = metadata.get("node_ids") or []
            predicate = str(metadata.get("predicate") or "")
            if len(node_ids) >= 2:
                key = (str(node_ids[0]), str(node_ids[1]), predicate)
                rel = (sidecar.get("rel_endpoints") or {}).get(key)
        rel = rel or {}
        description = str(rel.get("description") or "").strip()
        predicate = str(
            rel.get("rel_type") or metadata.get("predicate") or ""
        ).strip()
        text = description or predicate
        return text or None

    if store == "data":
        resource_id = str(metadata.get("resource_id") or "")
        text = (sidecar.get("data") or {}).get(resource_id)
        if isinstance(text, str) and text.strip():
            return text.strip()
        return None

    if store == "observations":
        obs_id = str(metadata.get("uuid") or row.get("uuid") or "")
        text = (sidecar.get("observations") or {}).get(obs_id)
        if isinstance(text, str) and text.strip():
            return text.strip()
        return None

    return None


def attach_ingestion_texts(
    store: str,
    rows: list[dict[str, Any]],
    sidecar: dict[str, Any],
) -> None:
    for row in rows:
        row["text"] = ingestion_text_for_row(store, row, sidecar)


def plan_reembed_rows(
    rows: Iterable[dict[str, Any]],
    existing_ids: set[int],
    *,
    existing_fps: Optional[dict[int, str]] = None,
    force_ids: Optional[set[int]] = None,
    refresh: bool = False,
) -> tuple[list[dict[str, Any]], StoreCounts]:
    counts = StoreCounts(store="")
    pending: list[dict[str, Any]] = []
    fingerprints = existing_fps or {}
    forced = force_ids or set()
    for row in rows:
        counts.source += 1
        int_id = int(row["id"])
        text = row.get("text")
        fingerprint = source_fingerprint(row, text)
        row = {**row, "text": text, "id": int_id, REEMBED_FP_KEY: fingerprint}
        if not text:
            counts.missing_text += 1
            continue
        present = int_id in existing_ids
        changed = present and fingerprints.get(int_id) not in (None, fingerprint)
        forced_row = int_id in forced
        if present and not refresh and not forced_row and not changed:
            counts.skipped += 1
            continue
        if present and (refresh or forced_row or changed):
            counts.refreshed += 1
        pending.append(row)
    return pending, counts


def rows_from_embeddings(
    rows: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row, values in zip(rows, embeddings):
        if not values:
            continue
        metadata = _strip_fp(row.get("metadata"))
        fingerprint = row.get(REEMBED_FP_KEY)
        if fingerprint:
            metadata[REEMBED_FP_KEY] = fingerprint
        out.append(
            {
                "id": int(row["id"]),
                "uuid": str(row["uuid"]),
                "embeddings": list(values),
                "metadata": metadata,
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


def _fetch_rows(cur, sql: str, ids: list[str]) -> list[tuple]:
    if not ids:
        return []
    cur.execute(sql, (ids,))
    return list(cur.fetchall())


def load_sidecars(brain_id: str, store: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    sidecar: dict[str, Any] = {
        "nodes": {},
        "relationships": {},
        "rel_endpoints": {},
        "data": {},
        "observations": {},
    }
    if not rows:
        return sidecar
    from src.lib.postgresql._provisioning import borrow, get_brain_pool

    uuids = []
    resource_ids = []
    endpoint_nodes: list[str] = []
    for row in rows:
        metadata = row.get("metadata") or {}
        entity_uuid = _entity_uuid(row)
        if entity_uuid:
            uuids.append(entity_uuid)
        resource_id = str(metadata.get("resource_id") or "")
        if resource_id:
            resource_ids.append(resource_id)
        for node_id in metadata.get("node_ids") or []:
            endpoint_nodes.append(str(node_id))
        obs_id = str(metadata.get("uuid") or row.get("uuid") or "")
        if obs_id:
            uuids.append(obs_id)

    with borrow(get_brain_pool(brain_id)) as conn:
        with conn.cursor() as cur:
            if store == "nodes" and _table_exists(cur, "kg_nodes"):
                for row in _fetch_rows(
                    cur,
                    """
                    SELECT uuid, data->>'search_text', data->>'name'
                    FROM kg_nodes
                    WHERE uuid = ANY(%s)
                    """,
                    uuids,
                ):
                    sidecar["nodes"][str(row[0])] = {
                        "search_text": row[1] or "",
                        "name": row[2] or "",
                    }
            elif store == "data" and _table_exists(cur, "data_text_chunks"):
                for row in _fetch_rows(
                    cur,
                    "SELECT id, text FROM data_text_chunks WHERE id = ANY(%s)",
                    resource_ids,
                ):
                    if row[1]:
                        sidecar["data"][str(row[0])] = str(row[1])
            elif store == "observations" and _table_exists(cur, "data_observations"):
                for row in _fetch_rows(
                    cur,
                    "SELECT id, text FROM data_observations WHERE id = ANY(%s)",
                    uuids,
                ):
                    if row[1]:
                        sidecar["observations"][str(row[0])] = str(row[1])

    if store in ("relationships", "triplets"):
        sidecar.update(_load_relationship_sidecars(brain_id, uuids, endpoint_nodes))
    return sidecar


def _load_relationship_sidecars(
    brain_id: str,
    uuids: list[str],
    endpoint_nodes: list[str],
) -> dict[str, Any]:
    from src.lib.postgresql._provisioning import borrow, get_brain_pool

    sidecar: dict[str, Any] = {"relationships": {}, "rel_endpoints": {}}
    lookup_uuids = list(dict.fromkeys([item for item in uuids if item]))
    lookup_nodes = list(dict.fromkeys([item for item in endpoint_nodes if item]))
    with borrow(get_brain_pool(brain_id)) as conn:
        with conn.cursor() as cur:
            if not _table_exists(cur, "kg_relationships"):
                return sidecar
            fetched: list[tuple] = []
            if lookup_uuids:
                cur.execute(
                    """
                    SELECT uuid, rel_type, source_uuid, target_uuid,
                           data->>'description', data->'properties'->>'description'
                    FROM kg_relationships
                    WHERE uuid = ANY(%s)
                    """,
                    (lookup_uuids,),
                )
                fetched.extend(cur.fetchall())
            if lookup_nodes:
                cur.execute(
                    """
                    SELECT uuid, rel_type, source_uuid, target_uuid,
                           data->>'description', data->'properties'->>'description'
                    FROM kg_relationships
                    WHERE source_uuid = ANY(%s) OR target_uuid = ANY(%s)
                    """,
                    (lookup_nodes, lookup_nodes),
                )
                fetched.extend(cur.fetchall())
    for row in fetched:
        payload = {
            "rel_type": row[1] or "",
            "description": (row[4] or "").strip() or row[5] or "",
            "source_uuid": row[2] or "",
            "target_uuid": row[3] or "",
        }
        sidecar["relationships"][str(row[0])] = payload
        sidecar["rel_endpoints"][
            (str(row[2] or ""), str(row[3] or ""), str(row[1] or ""))
        ] = payload
    return sidecar


def load_and_attach_texts(brain_id: str, store: str, rows: list[dict[str, Any]]) -> None:
    sidecar = load_sidecars(brain_id, store, rows)
    attach_ingestion_texts(store, rows, sidecar)


def _embed_with_adapter(
    texts: list[str], store: str | None = None
) -> list[list[float]]:
    from src.adapters.embeddings import RaiseEmbeddingFailureStrategy
    from src.core.instances import embeddings_adapter

    embeddings_adapter.set_failure_strategy(RaiseEmbeddingFailureStrategy())
    client = getattr(embeddings_adapter, "embeddings", None)
    embed_texts = getattr(client, "embed_texts", None) if client is not None else None
    if embed_texts is not None:
        try:
            return embed_texts(texts, store=store)
        except TypeError:
            pass
    vectors = embeddings_adapter.embed_texts(texts)
    return [list(item.embeddings or []) for item in vectors]


def reconcile_store(
    *,
    source,
    target,
    brain_id: str,
    store: str,
    dry_run: bool,
) -> int:
    if not target.store_table_exists(store, brain_id):
        return 0
    source_ids = set()
    if source.store_table_exists(store, brain_id):
        source_ids = source.list_vector_ids(store, brain_id)
    extra = [
        item
        for item in target.list_vector_ids(store, brain_id)
        if item not in source_ids
    ]
    if not extra:
        return 0
    if dry_run:
        return len(extra)
    return int(target.delete_vector_ids(extra, store, brain_id) or 0)


def reembed_store(
    *,
    source,
    target,
    brain_id: str,
    store: str,
    batch_size: int,
    dry_run: bool,
    embed_texts: Callable[[list[str]], list[list[float]]] | None = None,
    sidecar_loader: Callable[[str, str, list[dict[str, Any]]], dict[str, Any]] | None = None,
    force_ids: Optional[set[int]] = None,
    refresh: bool = False,
    reconcile: bool = False,
) -> StoreCounts:
    counts = StoreCounts(store=store)
    if not source.store_table_exists(store, brain_id):
        logger.info("brain=%s store=%s source table missing; skipping", brain_id, store)
        if reconcile:
            counts.deleted = reconcile_store(
                source=source,
                target=target,
                brain_id=brain_id,
                store=store,
                dry_run=dry_run,
            )
        return counts

    def embed(texts: list[str]) -> list[list[float]]:
        if embed_texts is not None:
            try:
                return embed_texts(texts, store=store)  # type: ignore[call-arg]
            except TypeError:
                return embed_texts(texts)
        return _embed_with_adapter(texts, store=store)

    def write_rows(payload: list[dict[str, Any]]) -> list[Any]:
        return target.upsert_embedded_rows(payload, store, brain_id)

    loader = sidecar_loader or load_sidecars
    after_id: Optional[int] = None
    while True:
        rows = source.fetch_vector_rows(
            store, brain_id, after_id=after_id, limit=batch_size
        )
        if not rows:
            break
        after_id = rows[-1]["id"]
        sidecar = loader(brain_id, store, rows)
        attach_ingestion_texts(store, rows, sidecar)
        batch_ids = [int(row["id"]) for row in rows]
        existing_ids = target.existing_vector_ids(store, brain_id, batch_ids)
        existing_fps = target.fetch_reembed_fingerprints(store, brain_id, batch_ids)
        pending, batch_counts = plan_reembed_rows(
            rows,
            existing_ids,
            existing_fps=existing_fps,
            force_ids=force_ids,
            refresh=refresh,
        )
        counts.source += batch_counts.source
        counts.skipped += batch_counts.skipped
        counts.missing_text += batch_counts.missing_text
        counts.refreshed += batch_counts.refreshed
        written, dry = reembed_pending(
            pending,
            embed,
            write_rows,
            dry_run=dry_run,
        )
        counts.embedded += written
        counts.dry_run += dry

    if reconcile:
        deleted = reconcile_store(
            source=source,
            target=target,
            brain_id=brain_id,
            store=store,
            dry_run=dry_run,
        )
        counts.deleted += deleted
        if dry_run:
            counts.dry_run += deleted

    logger.info(
        "brain=%s store=%s source=%s skipped=%s embedded=%s refreshed=%s "
        "missing_text=%s deleted=%s dry_run=%s",
        brain_id,
        store,
        counts.source,
        counts.skipped,
        counts.embedded,
        counts.refreshed,
        counts.missing_text,
        counts.deleted,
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
    sidecar_loader: Callable[[str, str, list[dict[str, Any]]], dict[str, Any]] | None = None,
    force_ids: Optional[set[int]] = None,
    refresh: bool = False,
    reconcile: bool = False,
    reconcile_only: bool = False,
) -> BrainCounts:
    from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient

    source = source_client or PostgreSQLVectorStoreClient(table_suffix=source_suffix)
    target = target_client or PostgreSQLVectorStoreClient(table_suffix=target_suffix)
    summary = BrainCounts(brain_id=brain_id)
    for store in stores:
        if reconcile_only:
            counts = StoreCounts(store=store)
            counts.deleted = reconcile_store(
                source=source,
                target=target,
                brain_id=brain_id,
                store=store,
                dry_run=dry_run,
            )
            if dry_run:
                counts.dry_run = counts.deleted
            summary.stores.append(counts)
            continue
        summary.stores.append(
            reembed_store(
                source=source,
                target=target,
                brain_id=brain_id,
                store=store,
                batch_size=batch_size,
                dry_run=dry_run,
                embed_texts=embed_texts,
                sidecar_loader=sidecar_loader,
                force_ids=force_ids,
                refresh=refresh,
                reconcile=reconcile,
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


def _parse_force_ids(raw: str) -> set[int]:
    if not raw or not str(raw).strip():
        return set()
    ids: set[int] = set()
    for part in str(raw).replace(" ", ",").split(","):
        if not part.strip():
            continue
        ids.add(int(part.strip()))
    return ids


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
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-embed source ids even when they already exist in the target",
    )
    parser.add_argument(
        "--force-ids",
        default="",
        help="Comma-separated source ids to re-embed even if present",
    )
    parser.add_argument(
        "--reconcile",
        action="store_true",
        help="Delete target ids that are missing from the source",
    )
    parser.add_argument(
        "--reconcile-only",
        action="store_true",
        help="Only delete target ids missing from the source",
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

    force_ids = _parse_force_ids(args.force_ids)
    brains = _brain_ids(args.brain, args.all_brains)
    reports = []
    for brain_id in brains:
        summary = reembed_brain(
            brain_id,
            source_suffix=args.source_suffix,
            target_suffix=args.target_suffix,
            batch_size=args.batch,
            dry_run=args.dry_run,
            force_ids=force_ids,
            refresh=args.refresh,
            reconcile=args.reconcile or args.reconcile_only,
            reconcile_only=args.reconcile_only,
        )
        reports.append(
            {
                "brain_id": summary.brain_id,
                "source": summary.source,
                "skipped": summary.skipped,
                "embedded": summary.embedded,
                "missing_text": summary.missing_text,
                "refreshed": summary.refreshed,
                "deleted": summary.deleted,
                "stores": [asdict(item) for item in summary.stores],
            }
        )
    json.dump(
        {
            "dry_run": args.dry_run,
            "refresh": args.refresh,
            "reconcile": args.reconcile or args.reconcile_only,
            "brains": reports,
        },
        sys.stdout,
        indent=2,
    )
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
