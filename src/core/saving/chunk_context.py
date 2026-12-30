"""Stamp section headings and chunk indexes onto ingested passages."""

from typing import Any, Callable, Optional

from src.core.search.context_passages import (
    chunk_index_of,
    document_key_of,
    extract_section_heading,
    last_section_heading,
    source_key_of,
)


def _copy_heading_from_previous(
    metadata: dict[str, Any],
    lookup_previous: Optional[Callable[[str, int], Any]],
) -> Optional[str]:
    document_key = document_key_of(metadata)
    index = chunk_index_of(metadata)
    if not document_key or index is None or index <= 0 or lookup_previous is None:
        return None
    previous = lookup_previous(document_key, index - 1)
    if previous is None:
        return None
    prev_meta = getattr(previous, "metadata", None) or {}
    carried = str(prev_meta.get("section_heading") or "").strip()
    if carried:
        return carried
    return last_section_heading(getattr(previous, "text", "") or "")


def stamp_ingest_chunk_metadata(
    text: str,
    metadata: Optional[dict[str, Any]],
    *,
    lookup_previous: Optional[Callable[[str, int], Any]] = None,
) -> dict[str, Any]:
    """Copy the active section heading onto a chunk and normalize index metadata."""
    stamped = dict(metadata or {})
    heading = extract_section_heading(text or "")
    if heading:
        stamped["section_heading"] = heading
    elif not str(stamped.get("section_heading") or "").strip():
        carried = _copy_heading_from_previous(stamped, lookup_previous)
        if carried:
            stamped["section_heading"] = carried
    source_key = source_key_of(stamped)
    if source_key and "source_key" not in stamped:
        stamped["source_key"] = source_key
    index = chunk_index_of(stamped)
    if index is not None:
        stamped["chunk_index"] = index
    return stamped
