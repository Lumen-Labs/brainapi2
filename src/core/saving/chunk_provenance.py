"""Map extracted facts and observations onto the chunks that hold their evidence."""

from typing import Any, Optional

from src.core.saving.grounding import align_span, find_span_offsets, normalize_span
from src.core.saving.identity import merge_source_chunk_ids
from src.core.search.context_passages import chunk_index_of

_ALIGN_MIN_SCORE = 0.45
_FALLBACK_CHUNK_CAP = 4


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


def _offsets_match_evidence(
    source_text: str,
    start: int,
    end: int,
    quote: str,
) -> bool:
    text = source_text or ""
    if start < 0 or end > len(text) or start >= end:
        return False
    sliced = normalize_span(text[start:end])
    needle = normalize_span(quote)
    if not sliced or not needle:
        return False
    return sliced == needle or needle in sliced


def _ids_aligned_to_quote(
    spans: list[tuple[str, Optional[int], Optional[int], str]],
    quote: str,
    *,
    min_score: float = _ALIGN_MIN_SCORE,
) -> list[str]:
    needle = (quote or "").strip()
    if not needle:
        return []
    scored: list[tuple[float, str]] = []
    for chunk_id, _start, _end, body in spans:
        if not chunk_id:
            continue
        score, _aligned = align_span(needle, body or "")
        if score >= min_score:
            scored.append((score, chunk_id))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk_id for _score, chunk_id in scored]


def _ranked_chunk_scores(
    spans: list[tuple[str, Optional[int], Optional[int], str]], quote: str
) -> list[tuple[float, str]]:
    needle = (quote or "").strip()
    scored: list[tuple[float, str]] = []
    if not needle:
        return scored
    for chunk_id, _start, _end, body in spans:
        if not chunk_id:
            continue
        score, _aligned = align_span(needle, body or "")
        scored.append((score, chunk_id))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def bounded_fallback_chunk_ids(
    quote: str,
    source_text: str,
    chunks: list[Any],
    fallback_ids: Optional[list[str]] = None,
    *,
    cap: int = _FALLBACK_CHUNK_CAP,
) -> list[str]:
    """Return a short list of best-matching chunks for unlocated evidence."""
    limit = max(1, int(cap or _FALLBACK_CHUNK_CAP))
    spans = chunk_document_spans(source_text, chunks)
    positive = [
        chunk_id
        for score, chunk_id in _ranked_chunk_scores(spans, quote)
        if score > 0.0
    ]
    if positive:
        return positive[:limit]
    ids = merge_source_chunk_ids(fallback_ids or created_chunk_ids(chunks))
    return ids[:limit]


def locate_piece_start(document_text: str, piece: str, cursor: int = 0) -> int:
    """Return the document offset where an architect piece begins."""
    text = document_text or ""
    body = piece or ""
    if not body:
        return max(0, cursor)
    found = text.find(body, max(0, cursor))
    if found < 0:
        found = text.find(body)
    return found if found >= 0 else max(0, cursor)


def document_span_from_piece(
    span_start: Optional[int],
    span_end: Optional[int],
    *,
    unit_text: str,
    piece_text: str,
    document_text: str,
    piece_start: int,
) -> tuple[Optional[int], Optional[int]]:
    """Translate piece-relative offsets, including a summary prefix, to the document."""
    if span_start is None or span_end is None:
        return None, None
    try:
        start = int(span_start)
        end = int(span_end)
    except (TypeError, ValueError):
        return None, None
    unit = unit_text or ""
    piece = piece_text or ""
    prefix = 0
    if piece and unit.endswith(piece):
        prefix = len(unit) - len(piece)
    elif piece and piece in unit:
        prefix = unit.rfind(piece)
    if start < prefix or end <= start:
        return None, None
    doc_start = int(piece_start) + (start - prefix)
    doc_end = int(piece_start) + (end - prefix)
    document = document_text or ""
    if doc_start < 0 or doc_end > len(document) or doc_start >= doc_end:
        return None, None
    return doc_start, doc_end


def translate_relationship_spans(
    relationships: list[Any],
    *,
    unit_text: str,
    piece_text: str,
    document_text: str,
    piece_start: int,
) -> None:
    """Rewrite stored span offsets from the architect unit onto the document."""
    for rel in relationships or []:
        props = getattr(rel, "properties", None)
        if not isinstance(props, dict):
            continue
        if props.get("span_start") is None or props.get("span_end") is None:
            continue
        start, end = document_span_from_piece(
            props.get("span_start"),
            props.get("span_end"),
            unit_text=unit_text,
            piece_text=piece_text,
            document_text=document_text,
            piece_start=piece_start,
        )
        updated = dict(props)
        if start is None or end is None:
            updated.pop("span_start", None)
            updated.pop("span_end", None)
        else:
            updated["span_start"] = start
            updated["span_end"] = end
        rel.properties = updated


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
    needle = (quote or "").strip()
    if (
        span_start is not None
        and span_end is not None
        and span_start < span_end
        and _offsets_match_evidence(source_text, span_start, span_end, needle)
    ):
        hits = _ids_overlapping_span(spans, span_start, span_end)
        if hits:
            return hits
    if needle:
        hits = _ids_containing_quote(spans, needle)
        if hits:
            return hits
        offsets = find_span_offsets(needle, source_text or "")
        if offsets is not None:
            hits = _ids_overlapping_span(spans, offsets[0], offsets[1])
            if hits:
                return hits
        hits = _ids_aligned_to_quote(spans, needle)
        if hits:
            return hits[:_FALLBACK_CHUNK_CAP]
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
    bounded = bounded_fallback_chunk_ids(
        quote, source_text, chunks, fallback_ids
    )
    return locate_evidence_chunk_ids(
        source_text=source_text,
        chunks=chunks,
        quote=quote,
        span_start=start,
        span_end=end,
        fallback_ids=bounded,
    )


def observation_chunk_ids(
    text: str,
    source_text: str,
    chunks: list[Any],
    fallback_ids: Optional[list[str]] = None,
) -> list[str]:
    """Return the chunk ids that contain an observation's text."""
    located = locate_evidence_chunk_ids(
        source_text=source_text,
        chunks=chunks,
        quote=text or "",
        fallback_ids=[],
    )
    if located:
        return located
    bounded = bounded_fallback_chunk_ids(
        text or "", source_text, chunks, fallback_ids, cap=1
    )
    return bounded[:1]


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
