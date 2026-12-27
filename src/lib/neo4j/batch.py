"""Cypher and row preparation for resolved, per-unit graph operations only."""

from collections import defaultdict
from collections.abc import Iterator
from typing import Any

from src.core.saving.identity import merge_source_chunk_ids
from src.lib.cypher_safety import quote_identifier

MAX_ROWS = 500


def chunks(values: list) -> Iterator[list]:
    for offset in range(0, len(values), MAX_ROWS):
        yield values[offset : offset + MAX_ROWS]


def grouped_rows(
    rows: list[tuple[tuple[str, ...], dict[str, Any]]],
) -> Iterator[tuple[tuple[str, ...], list[dict[str, Any]]]]:
    """One ledger touch per UUID per operation. Validate *before* any writes."""
    groups = defaultdict(list)
    seen = set()
    for labels, row in rows:
        uuid = row["uuid"]
        if not labels or not uuid or uuid in seen:
            raise ValueError("A batch requires labels and unique non-empty UUIDs")
        seen.add(uuid)
        groups[labels].append(row)
    for labels in sorted(groups):
        for part in chunks(sorted(groups[labels], key=lambda row: row["uuid"])):
            yield labels, part


def split_provenance(props: dict[str, Any]) -> list[str]:
    return merge_source_chunk_ids(
        props.pop("source_chunk_ids", None), props.pop("source_chunk_id", None)
    )


def _union(target: str, key: str) -> str:
    # Only called with internal constants. Include legacy singular provenance;
    # [] + value also handles a legacy scalar. Deduplicate old *and* new IDs.
    old = f"[] + coalesce({target}.{key}, [])"
    if key == "source_chunk_ids":
        old += f" + coalesce({target}.source_chunk_id, [])"
    return (
        f"reduce(acc = [], item IN {old} + row.{key} | "
        "CASE WHEN item IS NULL OR item IN acc THEN acc ELSE acc + item END)"
    )


def node_query(labels: tuple[str, ...]) -> str:
    # Never include mutable labels in the identity match. Under the per-brain
    # lease an old node keeps its label set, even if a new unit infers another.
    names = ":".join(quote_identifier(label, kind="label") for label in labels)
    lists = ",\n".join(
        f"n.{key} = CASE WHEN size(row.{key}) > 0 THEN {_union('n', key)} ELSE n.{key} END"
        for key in ("source_chunk_ids", "aliases", "aliases_norm", "ingest_task_ids")
    )
    return (
        """
        UNWIND $rows AS row
        WITH row ORDER BY row.uuid
        MERGE (n {uuid: row.uuid})
        ON CREATE SET n:"""
        + names
        + """
        SET n += row.props,
            n.description = CASE
              WHEN row.description IS NULL OR row.description = '' THEN n.description
              WHEN n.description IS NULL OR n.description = '' THEN row.description
              WHEN toLower(n.description) CONTAINS toLower(row.description) THEN n.description
              WHEN toLower(row.description) CONTAINS toLower(n.description) THEN row.description
              ELSE n.description + ' | ' + row.description END,
            """
        + lists
        + """
        RETURN n.uuid AS uuid
        """
    )


def relationship_query(rel_type: str) -> str:
    name = quote_identifier(rel_type, kind="relationship type")
    return (
        """
        UNWIND $rows AS row
        WITH row ORDER BY row.uuid
        MATCH (a {uuid: row.subject_uuid}), (b {uuid: row.object_uuid})
        MERGE (a)-[r:"""
        + name
        + """ {uuid: row.uuid}]->(b)
        SET r += row.props, r.source_chunk_ids = """
        + _union("r", "source_chunk_ids")
        + """
        WITH r
        SET r.weight = size(r.source_chunk_ids), r.corroboration = size(r.source_chunk_ids)
        RETURN r.uuid AS uuid
        """
    )
