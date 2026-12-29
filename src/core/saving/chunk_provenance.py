"""Map extracted facts and observations onto the chunks that hold their evidence."""

from typing import Any, Optional

from src.core.saving.grounding import find_span_offsets, normalize_span
from src.core.saving.identity import merge_source_chunk_ids
from src.core.search.context_passages import chunk_index_of


def created_chunk_ids(chunks: list[Any]) -> list[str]:
    """Return unique chunk ids in the order they were created."""
    ids: list[str] = []
    seen: set[str] = set()
    for chunk in chunks or []:
        chunk_id = str(getattr(chunk, "id", "") or "").strip()
        if chunk_id and chunk_id not in seen:
            seen.add(chunk_id)
            ids.append(chunk_id)
    return ids


def _chunk_sort_key(chunk: Any) -> tuple[int, str]:
    index = chunk_index_of(getattr(chunk, "metadata", None))
    return (index if index is not None else 0, str(getattr(chunk, "id", "") or ""))


def ordered_chunks(chunks: list[Any]) -> list[Any]:
    """Return chunks ordered by document chunk_index, then id."""
    return sorted(list(chunks or []), key=_chunk_sort_key)


def _locate_chunk_span(source_text: str, piece: str, cursor: int) -> Optional[tuple[int, int]]:
    text = source_text or ""
    body = piece or ""
    if not body:
        return None
    found = text.find(body, cursor)
    if found < 0:
        found = text.find(body)
    if found >= 0:
        return found, found + len(body)
    offsets = find_span_offsets(body, text)
    if offsets is None:
        return None
    return offsets


def chunk_document_spans(
    source_text: str, chunks: list[Any]
) -> list[tuple[str, Optional[int], Optional[int], str]]:
    """Locate each chunk body inside the original document text."""
    spans: list[tuple[str, Optional[int], Optional[int], str]] = []
    cursor = 0
    for chunk in ordered_chunks(chunks):
        chunk_id = str(getattr(chunk, "id", "") or "").strip()
        body = getattr(chunk, "text", "") or ""
        located = _locate_chunk_span(source_text, body, cursor)
        if located is None:
            spans.append((chunk_id, None, None, body))
            continue
        start, end = located
        spans.append((chunk_id, start, end, body))
        cursor = max(cursor, end)
    return spans


def _ids_overlapping_span(
    spans: list[tuple[str, Optional[int], Optional[int], str]],
    start: int,
    end: int,
) -> list[str]:
    hits: list[str] = []
    for chunk_id, chunk_start, chunk_end, _body in spans:
        if not chunk_id or chunk_start is None or chunk_end is None:
            continue
        if chunk_start < end and chunk_end > start:
            hits.append(chunk_id)
    return hits


def _ids_containing_quote(
    spans: list[tuple[str, Optional[int], Optional[int], str]], quote: str
) -> list[str]:
    needle = (quote or "").strip()
    if not needle:
        return []
    normalized = normalize_span(needle)
    hits: list[str] = []
    for chunk_id, _start, _end, body in spans:
        if not chunk_id:
            continue
        if needle in (body or "") or (
            normalized and normalized in normalize_span(body or "")
        ):
            hits.append(chunk_id)
    return hits


def _explicit_quote(item: Any) -> str:
    props = item if isinstance(item, dict) else (getattr(item, "properties", None) or {})
    if not isinstance(props, dict):
        props = {}
    nested = props.get("properties") if isinstance(props.get("properties"), dict) else {}
    for source in (props, nested):
        for key in ("source_span", "span", "evidence", "quote"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    explicit = getattr(item, "source_span", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    return ""


def _span_offsets(item: Any) -> tuple[Optional[int], Optional[int]]:
    props = item if isinstance(item, dict) else (getattr(item, "properties", None) or {})
    if not isinstance(props, dict):
        props = {}
    nested = props.get("properties") if isinstance(props.get("properties"), dict) else {}
    start = props.get(
        "span_start", nested.get("span_start", getattr(item, "span_start", None))
    )
    end = props.get(
        "span_end", nested.get("span_end", getattr(item, "span_end", None))
    )
    try:
        start_i = int(start) if start is not None else None
        end_i = int(end) if end is not None else None
    except (TypeError, ValueError):
        return None, None
    return start_i, end_i


def locate_evidence_chunk_ids(
    *,
    source_text: str,
    chunks: list[Any],
    quote: str = "",
    span_start: Optional[int] = None,
    span_end: Optional[int] = None,
    fallback_ids: Optional[list[str]] = None,
) -> list[str]:
    """Map a quote or character span onto the chunks that contain it."""
    if fallback_ids is None:
        fallback = created_chunk_ids(chunks)
    else:
        fallback = merge_source_chunk_ids(fallback_ids)
    spans = chunk_document_spans(source_text, chunks)
    if span_start is not None and span_end is not None and span_start < span_end:
        hits = _ids_overlapping_span(spans, span_start, span_end)
        if hits:
            return hits
    needle = (quote or "").strip()
    if needle:
        hits = _ids_containing_quote(spans, needle)
        if hits:
            return hits
        offsets = find_span_offsets(needle, source_text or "")
        if offsets is not None:
            hits = _ids_overlapping_span(spans, offsets[0], offsets[1])
            if hits:
                return hits
    return fallback


def fact_chunk_ids(
    fact: Any,
    source_text: str,
    chunks: list[Any],
    fallback_ids: Optional[list[str]] = None,
) -> list[str]:
    """Return the chunk ids that hold a fact's evidence."""
    start, end = _span_offsets(fact)
    quote = _explicit_quote(fact)
    if not quote:
        description = (
            fact.get("description")
            if isinstance(fact, dict)
            else getattr(fact, "description", None)
        )
        quote = str(description or "").strip()
    return locate_evidence_chunk_ids(
        source_text=source_text,
        chunks=chunks,
        quote=quote,
        span_start=start,
        span_end=end,
        fallback_ids=fallback_ids,
    )


def observation_chunk_ids(
    text: str,
    source_text: str,
    chunks: list[Any],
    fallback_ids: Optional[list[str]] = None,
) -> list[str]:
    """Return the chunk ids that contain an observation's text."""
    return locate_evidence_chunk_ids(
        source_text=source_text,
        chunks=chunks,
        quote=text or "",
        fallback_ids=fallback_ids,
    )


def replace_source_chunk_ids(properties: Optional[dict], chunk_ids: list[str]) -> dict:
    """Replace provenance ids instead of merging them with a prior chunk."""
    props = dict(properties or {})
    ids = merge_source_chunk_ids(chunk_ids)
    if ids:
        props["source_chunk_ids"] = ids
    props.pop("source_chunk_id", None)
    return props


def remap_enrichment_relationships(
    relationships: list[Any],
    source_text: str,
    chunks: list[Any],
    fallback_ids: Optional[list[str]] = None,
) -> list[Any]:
    """Rewrite fact and endpoint provenance to the chunks that hold the evidence."""
    fallback = merge_source_chunk_ids(fallback_ids or created_chunk_ids(chunks))
    if not relationships or not chunks:
        return relationships
    for rel in relationships:
        if not isinstance(rel, dict):
            continue
        fact_ids = fact_chunk_ids(rel, source_text, chunks, fallback)
        rel["properties"] = replace_source_chunk_ids(rel.get("properties"), fact_ids)
        for key in ("tail", "tip"):
            endpoint = rel.get(key)
            if not isinstance(endpoint, dict):
                continue
            endpoint["properties"] = replace_source_chunk_ids(
                endpoint.get("properties"), fact_ids
            )
            rel[key] = endpoint
    return relationships


def stamp_ids_or_fallback(properties: Optional[dict], fallback_id: Optional[str]) -> Optional[str]:
    """Keep already mapped chunk ids; otherwise stamp the ingest fallback id."""
    existing = merge_source_chunk_ids(
        (properties or {}).get("source_chunk_ids"),
        (properties or {}).get("source_chunk_id"),
    )
    if existing:
        return None
    return fallback_id
