from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, NamedTuple

from src.core.search.catalog_graph import relationship_embed_text

logger = logging.getLogger(__name__)

NAME_BATCH = 200
MAX_DISTANCE = 0.0001
CANDIDATES = (
    "btrim(coalesce(r.data->>'description', '')) = '' "
    "AND btrim(coalesce(r.data->'properties'->>'description', '')) NOT IN ('', r.rel_type)"
)


class RepairCounts(NamedTuple):
    checked: int
    affected: int
    repaired: int
    shared: int
    texts: int


class Affected(NamedTuple):
    vector_id: int
    name: str
    text: str


def _literal(values: list[float]) -> str:
    return "[" + ",".join(repr(float(value)) for value in values) + "]"


def _embed_all(
    embed: Callable[..., list[list[float]]], texts: list[str], batch_size: int, workers: int
) -> dict[str, list[float]]:
    parts = [texts[start : start + batch_size] for start in range(0, len(texts), batch_size)]
    embedded: dict[str, list[float]] = {}
    with ThreadPoolExecutor(workers) as pool:
        for part, result in zip(
            parts, pool.map(lambda part: embed(part, store="relationships"), parts), strict=True
        ):
            embedded.update(zip(part, result, strict=True))
    if not all(embedded.values()):
        raise RuntimeError("The embedding provider returned an empty vector.")
    return embedded


def _names(connection: Any) -> tuple[list[str], int]:
    with connection.cursor() as cursor:
        cursor.execute(
            f"SELECT r.rel_type, count(*) FROM kg_relationships r WHERE {CANDIDATES} "
            "GROUP BY r.rel_type ORDER BY r.rel_type"
        )
        rows = cursor.fetchall()
    return [row[0] for row in rows], sum(row[1] for row in rows)


def _find(connection: Any, table: str, names: dict[str, list[float]]) -> tuple[list[Affected], int]:
    found: dict[int, set[tuple[str, str]]] = {}
    ordered = list(names)
    with connection.cursor() as cursor:
        for start in range(0, len(ordered), NAME_BATCH):
            part = ordered[start : start + NAME_BATCH]
            cursor.execute(
                f"""
                SELECT x.id, r.rel_type, r.data->'properties'->>'description'
                FROM unnest(%s::text[], %s::text[]) AS name(rel_type, embedding)
                JOIN kg_relationships r ON r.rel_type = name.rel_type
                JOIN {table} x ON x.id = (r.data->>'v_id')::bigint
                WHERE {CANDIDATES} AND (x.embeddings <=> name.embedding::vector) < %s
                """,
                (part, [_literal(names[name]) for name in part], MAX_DISTANCE),
            )
            for vector_id, name, description in cursor.fetchall():
                text = relationship_embed_text(name, None, {"description": description})
                found.setdefault(vector_id, set()).add((name, text))
    single = [
        Affected(vector_id, *next(iter(uses))) for vector_id, uses in found.items() if len(uses) == 1
    ]
    return sorted(single, key=lambda item: (item.text, item.vector_id)), len(found) - len(single)


def _replace(
    connection: Any,
    table: str,
    batch: list[Affected],
    names: dict[str, list[float]],
    texts: dict[str, list[float]],
) -> int:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            UPDATE {table} AS x SET embeddings = fresh.embedding::vector
            FROM unnest(%s::bigint[], %s::text[], %s::text[]) AS fresh(id, embedding, name)
            WHERE x.id = fresh.id AND (x.embeddings <=> fresh.name::vector) < %s
            """,
            (
                [item.vector_id for item in batch],
                [_literal(texts[item.text]) for item in batch],
                [_literal(names[item.name]) for item in batch],
                MAX_DISTANCE,
            ),
        )
        return cursor.rowcount


def repair_brain(
    brain_id: str,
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
    vectors._ensure_store("relationships", brain_id)
    table = vectors._store_table("relationships")
    with graph._connection(brain_id) as connection:
        names, checked = _names(connection)
        connection.rollback()
    if not names:
        return RepairCounts(0, 0, 0, 0, 0)
    name_vectors = _embed_all(embed, names, batch_size, workers)
    with graph._connection(brain_id) as connection:
        affected, shared = _find(connection, table, name_vectors)
        connection.rollback()
    counts = RepairCounts(
        checked, len(affected), 0, shared, len({item.text for item in affected})
    )
    if dry_run:
        return counts

    repaired = 0
    size = batch_size * workers
    for start in range(0, len(affected), size):
        batch = affected[start : start + size]
        texts = _embed_all(
            embed, list(dict.fromkeys(item.text for item in batch)), batch_size, workers
        )
        with vectors._connection(brain_id) as connection:
            repaired += _replace(connection, table, batch, name_vectors, texts)
            connection.commit()
    return counts._replace(repaired=repaired)


def main(argv: list[str] | None = None) -> int:
    from src.scripts.reembed import _brain_ids

    parser = argparse.ArgumentParser(
        description="Embed relationships again whose embedding was made from their name "
        "although they have a description. PostgreSQL storage only."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--brain", help="Brain to repair")
    target.add_argument("--all", action="store_true", dest="all_brains", help="Repair every brain")
    parser.add_argument("--batch", type=int, default=100, help="Texts per embedding call")
    parser.add_argument("--workers", type=int, default=1, help="Parallel embedding calls")
    parser.add_argument("--dry-run", action="store_true", help="Count without changing anything")
    options = parser.parse_args(argv)
    if options.batch < 1 or options.workers < 1:
        parser.error("--batch and --workers must be at least 1")
    failed = 0
    for brain_id in _brain_ids(options.brain, options.all_brains):
        try:
            counts = repair_brain(
                brain_id,
                batch_size=options.batch,
                workers=options.workers,
                dry_run=options.dry_run,
            )
        except Exception:
            logger.exception("repair_failed brain_id=%s", brain_id)
            failed += 1
            continue
        if counts.affected or counts.shared:
            print(json.dumps({"brain_id": brain_id, **counts._asdict()}), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
