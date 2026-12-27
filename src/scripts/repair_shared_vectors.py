from __future__ import annotations

import argparse
import json
import logging
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple

from src.constants.embeddings import Vector
from src.lib.postgresql.vectors import string_to_int64

logger = logging.getLogger(__name__)

SHARED_ID = string_to_int64("")
SHARED = (
    "(data->>'v_id' = %(shared)s OR data->'properties'->>'v_id' = %(shared)s)"
)
NODE_COLUMNS = "uuid, NULL, NULL, NULL, data"
RELATIONSHIP_COLUMNS = "uuid, rel_type, source_uuid, target_uuid, data"
STORES = {
    "relationships": ("kg_relationships", "rel", RELATIONSHIP_COLUMNS),
    "nodes": ("kg_nodes", "node", NODE_COLUMNS),
}


class RepairCounts(NamedTuple):
    store: str
    affected: int
    repaired: int
    without_text: int


def _value(data: dict[str, Any], key: str) -> Any:
    nested = data.get("properties")
    nested = nested if isinstance(nested, dict) else {}
    return data.get(key) or nested.get(key)


def _describe(store: str, row: tuple) -> tuple[str, dict[str, Any]]:
    from src.core.search.catalog_graph import node_embed_text

    uuid, rel_type, source, target, data = row
    if store == "nodes":
        name = str(data.get("name") or "")
        text, _ = node_embed_text(
            SimpleNamespace(
                name=name,
                uuid=uuid,
                properties={"search_text": _value(data, "search_text")},
            )
        )
        metadata = {"labels": data.get("labels") or [], "name": name, "uuid": uuid}
    else:
        text = str(_value(data, "description") or "").strip() or rel_type
        metadata = {"uuid": uuid, "node_ids": [source, target], "predicate": rel_type}
        if _value(data, "amount") is not None:
            metadata["amount"] = _value(data, "amount")
    if _value(data, "ingest_task_ids"):
        metadata["ingest_task_ids"] = _value(data, "ingest_task_ids")
    return text.strip(), metadata


def _point_to(cursor: Any, table: str, uuid: str, vector_id: int) -> int:
    cursor.execute(
        f"""
        UPDATE {table} SET data =
            CASE WHEN data->'properties'->>'v_id' = %(shared)s
                THEN jsonb_set(
                    CASE WHEN data->>'v_id' = %(shared)s
                        THEN jsonb_set(data, '{{v_id}}', %(new)s::jsonb) ELSE data END,
                    '{{properties,v_id}}', %(new)s::jsonb)
                ELSE jsonb_set(data, '{{v_id}}', %(new)s::jsonb) END
        WHERE uuid = %(uuid)s AND {SHARED}
        """,
        {"shared": str(SHARED_ID), "new": json.dumps(vector_id), "uuid": uuid},
    )
    return cursor.rowcount


def repair_store(
    brain_id: str,
    store: str,
    *,
    batch_size: int = 32,
    dry_run: bool = False,
    embed_texts: Callable[..., list[list[float]]] | None = None,
) -> RepairCounts:
    from src.lib.postgresql.graph_store import PostgreSQLGraphStore
    from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient
    from src.scripts.reembed import _embed_with_adapter

    table, prefix, columns = STORES[store]
    embed = embed_texts or _embed_with_adapter
    graph, vectors = PostgreSQLGraphStore(), PostgreSQLVectorStoreClient()
    shared = {"shared": str(SHARED_ID)}
    with graph._connection(brain_id) as connection:
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT uuid FROM {table} WHERE {SHARED} ORDER BY uuid", shared)
            uuids = [row[0] for row in cursor.fetchall()]
        connection.rollback()
    if dry_run or not uuids:
        return RepairCounts(store, len(uuids), 0, 0)

    repaired = without_text = 0
    for start in range(0, len(uuids), batch_size):
        with graph._connection(brain_id) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"SELECT {columns} FROM {table} WHERE uuid = ANY(%(uuids)s) AND {SHARED}",
                    {**shared, "uuids": uuids[start : start + batch_size]},
                )
                rows = [(row[0], *_describe(store, row)) for row in cursor.fetchall()]
            connection.rollback()
        without_text += sum(not text for _, text, _ in rows)
        rows = [row for row in rows if row[1]]
        if not rows:
            continue
        texts = list(dict.fromkeys(text for _, text, _ in rows))
        embedded = dict(zip(texts, embed(texts, store=store), strict=True))
        if not all(embedded.values()):
            raise RuntimeError("The embedding provider returned an empty vector.")
        ids = vectors.add_vectors(
            [
                Vector(id=f"{prefix}:{uuid}", embeddings=embedded[text], metadata=metadata)
                for uuid, text, metadata in rows
            ],
            store,
            brain_id,
        )
        with graph._connection(brain_id) as connection:
            with connection.cursor() as cursor:
                for (uuid, _, _), vector_id in zip(rows, ids, strict=True):
                    repaired += _point_to(cursor, table, uuid, vector_id)
            connection.commit()

    with graph._connection(brain_id) as connection:
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT EXISTS (SELECT 1 FROM {table} WHERE {SHARED})", shared)
            still_used = cursor.fetchone()[0]
        connection.rollback()
    if not still_used:
        vectors.delete_vector_ids([SHARED_ID], store, brain_id)
    return RepairCounts(store, len(uuids), repaired, without_text)


def main(argv: list[str] | None = None) -> int:
    from src.scripts.reembed import _brain_ids

    parser = argparse.ArgumentParser(
        description="Give relationships and nodes that share one stored embedding their own. "
        "PostgreSQL storage only."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--brain", help="Brain to repair")
    target.add_argument("--all", action="store_true", dest="all_brains", help="Repair every brain")
    parser.add_argument("--batch", type=int, default=32, help="Records per batch")
    parser.add_argument("--dry-run", action="store_true", help="Count without changing anything")
    options = parser.parse_args(argv)
    if options.batch < 1:
        parser.error("--batch must be at least 1")
    failed = 0
    for brain_id in _brain_ids(options.brain, options.all_brains):
        for store in STORES:
            try:
                counts = repair_store(
                    brain_id, store, batch_size=options.batch, dry_run=options.dry_run
                )
            except Exception:
                logger.exception("repair_failed brain_id=%s store=%s", brain_id, store)
                failed += 1
                continue
            if counts.affected:
                print(json.dumps({"brain_id": brain_id, **counts._asdict()}))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
