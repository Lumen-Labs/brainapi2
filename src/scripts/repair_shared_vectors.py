from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple

from src.constants.embeddings import Vector
from src.core.saving.identity import stable_vector_id
from src.lib.postgresql.vectors import string_to_int64

logger = logging.getLogger(__name__)

SHARED_ID = string_to_int64("")
SHARED_PARAMETER = {"shared": str(SHARED_ID)}
SWITCH_BATCH = 5000
SHARED = (
    "(data->>'v_id' = %(shared)s OR data->'properties'->>'v_id' = %(shared)s)"
)
NODE_COLUMNS = "uuid, NULL, NULL, NULL, data"
RELATIONSHIP_COLUMNS = "uuid, rel_type, source_uuid, target_uuid, data"
STORES = {
    "relationships": ("kg_relationships", RELATIONSHIP_COLUMNS),
    "nodes": ("kg_nodes", NODE_COLUMNS),
}


class RepairCounts(NamedTuple):
    store: str
    affected: int
    repaired: int
    without_text: int
    texts: int


def _value(data: dict[str, Any], key: str) -> Any:
    nested = data.get("properties")
    nested = nested if isinstance(nested, dict) else {}
    return data.get(key) or nested.get(key)


def _describe(store: str, row: tuple) -> tuple[str, dict[str, Any]]:
    from src.core.search.catalog_graph import node_embed_text, relationship_embed_text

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
        text = relationship_embed_text(
            rel_type, data.get("description"), data.get("properties")
        )
        metadata = {"uuid": uuid, "node_ids": [source, target], "predicate": rel_type}
        if _value(data, "amount") is not None:
            metadata["amount"] = _value(data, "amount")
    if _value(data, "ingest_task_ids"):
        metadata["ingest_task_ids"] = _value(data, "ingest_task_ids")
    return text.strip(), metadata


def _affected(graph: Any, brain_id: str, store: str) -> list[tuple[str, str, dict[str, Any]]]:
    table, columns = STORES[store]
    with graph._connection(brain_id) as connection:
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT {columns} FROM {table} WHERE {SHARED}", SHARED_PARAMETER)
            rows = [(row[0], *_describe(store, row)) for row in cursor.fetchall()]
        connection.rollback()
    return sorted(rows, key=lambda row: (row[1], row[0]))


def _present(vectors: Any, brain_id: str, store: str, ids: list[int]) -> set[int]:
    with vectors._connection(brain_id) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"SELECT id FROM {vectors._store_table(store)} WHERE id = ANY(%s)", (ids,)
            )
            found = {row[0] for row in cursor.fetchall()}
        connection.rollback()
    return found


def _switch(graph: Any, brain_id: str, store: str, pointers: list[tuple[str, int]]) -> int:
    table = STORES[store][0]
    changed = 0
    for start in range(0, len(pointers), SWITCH_BATCH):
        batch = pointers[start : start + SWITCH_BATCH]
        with graph._write_scope(brain_id), graph._connection(brain_id) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    UPDATE {table} AS target SET data =
                        CASE WHEN data->'properties'->>'v_id' = %(shared)s
                            THEN jsonb_set(
                                CASE WHEN data->>'v_id' = %(shared)s
                                    THEN jsonb_set(data, '{{v_id}}', to_jsonb(fresh.id))
                                    ELSE data END,
                                '{{properties,v_id}}', to_jsonb(fresh.id))
                            ELSE jsonb_set(data, '{{v_id}}', to_jsonb(fresh.id)) END
                    FROM unnest(%(uuids)s::text[], %(ids)s::bigint[]) AS fresh(uuid, id)
                    WHERE target.uuid = fresh.uuid AND {SHARED}
                    """,
                    {
                        **SHARED_PARAMETER,
                        "uuids": [uuid for uuid, _ in batch],
                        "ids": [vector_id for _, vector_id in batch],
                    },
                )
                changed += cursor.rowcount
    return changed


def repair_store(
    brain_id: str,
    store: str,
    *,
    batch_size: int = 100,
    workers: int = 1,
    dry_run: bool = False,
    embed_texts: Callable[..., list[list[float]]] | None = None,
) -> RepairCounts:
    from src.lib.postgresql.graph_store import PostgreSQLGraphStore
    from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient
    from src.scripts.reembed import _embed_with_adapter

    embed = embed_texts or _embed_with_adapter
    graph, vectors = PostgreSQLGraphStore(), PostgreSQLVectorStoreClient()
    found = _affected(graph, brain_id, store)
    rows = [row for row in found if row[1]]
    counts = RepairCounts(
        store, len(found), 0, len(found) - len(rows), len({text for _, text, _ in rows})
    )
    if dry_run or not rows:
        return counts

    pointers = [(uuid, string_to_int64(stable_vector_id(store, uuid))) for uuid, _, _ in rows]
    embedded: dict[str, list[float]] = {}
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(rows), batch_size):
            ids = [vector_id for _, vector_id in pointers[start : start + batch_size]]
            present = _present(vectors, brain_id, store, ids)
            batch = [
                row
                for row, vector_id in zip(rows[start : start + batch_size], ids, strict=True)
                if vector_id not in present
            ]
            texts = list(dict.fromkeys(text for _, text, _ in batch))
            embedded = {text: embedded[text] for text in texts if text in embedded}
            missing = [text for text in texts if text not in embedded]
            parts = [part for part in (missing[i::workers] for i in range(workers)) if part]
            for part, result in zip(
                parts, pool.map(lambda part: embed(part, store=store), parts), strict=True
            ):
                embedded.update(zip(part, result, strict=True))
            if not all(embedded.values()):
                raise RuntimeError("The embedding provider returned an empty vector.")
            vectors.add_vectors(
                [
                    Vector(id=stable_vector_id(store, uuid), embeddings=embedded[text], metadata=metadata)
                    for uuid, text, metadata in batch
                ],
                store,
                brain_id,
            )

    repaired = _switch(graph, brain_id, store, pointers)
    if not _affected(graph, brain_id, store):
        vectors.delete_vector_ids([SHARED_ID], store, brain_id)
    return counts._replace(repaired=repaired)


def main(argv: list[str] | None = None) -> int:
    from src.scripts.reembed import _brain_ids

    parser = argparse.ArgumentParser(
        description="Give relationships and nodes that share one stored embedding their own. "
        "PostgreSQL storage only."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--brain", help="Brain to repair")
    target.add_argument("--all", action="store_true", dest="all_brains", help="Repair every brain")
    parser.add_argument("--batch", type=int, default=100, help="Records per batch")
    parser.add_argument("--workers", type=int, default=1, help="Parallel embedding calls")
    parser.add_argument("--dry-run", action="store_true", help="Count without changing anything")
    options = parser.parse_args(argv)
    if options.batch < 1 or options.workers < 1:
        parser.error("--batch and --workers must be at least 1")
    failed = 0
    for brain_id in _brain_ids(options.brain, options.all_brains):
        for store in STORES:
            try:
                counts = repair_store(
                    brain_id,
                    store,
                    batch_size=options.batch,
                    workers=options.workers,
                    dry_run=options.dry_run,
                )
            except Exception:
                logger.exception("repair_failed brain_id=%s store=%s", brain_id, store)
                failed += 1
                continue
            if counts.affected:
                print(json.dumps({"brain_id": brain_id, **counts._asdict()}), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
