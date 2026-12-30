"""Document-chunk identity for ingested passages."""

from typing import Any, Callable, Optional

from src.core.chunking.text_chunker import chunk_text
from src.core.search.context_passages import chunk_index_of


def split_ingest_passages(
    source_text: str, metadata: Optional[dict[str, Any]]
) -> list[tuple[int, str]]:
    """Split a document unless the caller already supplied a chunk index."""
    incoming = chunk_index_of(metadata)
    if incoming is not None:
        return [(incoming, source_text)]
    pieces = [piece for piece in (chunk_text(source_text) or []) if piece]
    if not pieces:
        pieces = [source_text]
    return list(enumerate(pieces))


def stamp_document_identity(
    metadata: Optional[dict[str, Any]],
    *,
    source_key: Optional[str],
    chunk_index: int,
) -> dict[str, Any]:
    """Stamp document_key and chunk_index onto passage metadata."""
    stamped = dict(metadata or {})
    key = str(source_key or stamped.get("source_key") or "").strip()
    if not key:
        return stamped
    document_key = str(stamped.get("document_key") or key).strip() or key
    stamped["document_key"] = document_key
    stamped["chunk_index"] = int(chunk_index)
    if "source_key" not in stamped:
        stamped["source_key"] = key
    return stamped


def same_revision_slot(left: Any, right: Any) -> bool:
    """Return True when two passages occupy the same revision slot."""
    left_index = chunk_index_of(left)
    right_index = chunk_index_of(right)
    if left_index is None or right_index is None:
        return True
    return left_index == right_index


def revision_scope_chunks(chunks: list[Any], metadata: Any) -> list[Any]:
    """Keep sibling slots live unless the incoming write targets one slot."""
    incoming = chunk_index_of(metadata)
    if incoming is None:
        return list(chunks)
    scoped: list[Any] = []
    for chunk in chunks:
        other = chunk_index_of(getattr(chunk, "metadata", None))
        if other is None or other == incoming:
            scoped.append(chunk)
    return scoped


def older_than_live_copy(
    chunk: Any,
    current: list[Any],
    inserted_time: Callable[[Any], float],
) -> bool:
    """Return True when a newer live copy replaced this passage."""
    chunk_id = str(getattr(chunk, "id", "") or "")
    chunk_meta = getattr(chunk, "metadata", None) or {}
    chunk_time = inserted_time(chunk)
    indexed = chunk_index_of(chunk_meta) is not None
    for other in current:
        if str(getattr(other, "id", "") or "") == chunk_id:
            continue
        if inserted_time(other) <= chunk_time:
            continue
        other_meta = getattr(other, "metadata", None) or {}
        if not indexed or same_revision_slot(chunk_meta, other_meta):
            return True
    return False
