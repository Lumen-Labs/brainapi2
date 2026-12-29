"""Opt-in source identity for passages.

Chunks without ``source_key`` are never read or rewritten by this module.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from collections.abc import Callable
from typing import Any, Literal
from uuid import uuid4

from src.constants.data import TextChunk
from src.core.saving.document_chunks import (
    older_than_live_copy,
    revision_scope_chunks,
)
from src.core.saving.history_intent import cosine
from src.core.saving.validity import (
    RECORDED_AT,
    VALID_FROM,
    VALIDITY_UNKNOWN,
    VALIDITY_VALID,
    chunk_is_valid_at,
    chunk_validity_status,
    format_instant,
    parse_instant,
    stamp_valid_from,
    utc_now,
)

Revision = Literal["plain", "insert", "unchanged", "skipped_stale", "skipped_ambiguous"]
_REVISION_RECEIVED_AT = "source_revision_received_at"
_PUBLICATION_WATERMARK = "source_revision_latest_publication"
SHARED_PASTE_KEY = "text:paste"
UNTITLED_KEY_PREFIX = "text:untitled:"
_PAGE = 100
_LOOKUP_PAGE = 80
_MAX_CHUNKS = 500
_EMBED_CANDIDATE_FACTOR = 3
_FETCH_BUFFER = 16


def source_content_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def identity_scoped_filename_key(
    filename: str | None,
    brain_id: str | None = None,
) -> str | None:
    name = str(filename or "").strip().replace("\\", "/")
    brain = str(brain_id or "").strip()
    if not name or not brain:
        return None
    if "/" not in name.strip("/"):
        return None
    return f"text:{brain}:{name.lstrip('/')}"


def unique_untitled_source_key() -> str:
    return f"{UNTITLED_KEY_PREFIX}{uuid4().hex}"


def default_text_source_key(
    text: str,
    filename: str | None = None,
    source_id: str | None = None,
    *,
    brain_id: str | None = None,
) -> str | None:
    """Revision-stream key for a text ingest, or None if none should be shared.

    Caller-supplied ``source_id`` starts a revision stream. A filename is used
    only when it is identity-scoped with ``brain_id`` and a path that cannot
    collide with another basename in the same brain. Untitled pastes and
    basename-only uploads do not share ``text:paste``. Content hashing lives
    on ``source_content_hash``, not in this key.
    """
    del text
    supplied = str(source_id or "").strip()
    if supplied:
        return supplied
    return identity_scoped_filename_key(filename, brain_id)


def assign_revision_source_key(
    meta_keys: dict | None,
    text: str,
    *,
    brain_id: str | None = None,
    filename: str | None = None,
    source_id: str | None = None,
) -> str | None:
    """Set ``source_key`` on ``meta_keys`` when a revision stream is justified.

    Untitled ingests get a unique key so they never supersede each other.
    The shared fallback ``text:paste`` is not reused unless it is the
    explicit ``source_id``.
    """
    if not isinstance(meta_keys, dict):
        return None
    supplied = str(source_id or meta_keys.get("source_id") or "").strip() or None
    name = (
        filename
        or meta_keys.get("filename")
        or meta_keys.get("source_filename")
        or meta_keys.get("source_file")
    )
    existing = source_key_from_meta(meta_keys)
    if existing and existing != SHARED_PASTE_KEY:
        return existing
    if existing == SHARED_PASTE_KEY and supplied == SHARED_PASTE_KEY:
        return existing
    key = default_text_source_key(
        text, name, source_id=supplied, brain_id=brain_id
    )
    if not key:
        key = unique_untitled_source_key()
    meta_keys["source_key"] = key
    return key


def source_key_from_meta(meta: dict | None) -> str | None:
    if not isinstance(meta, dict):
        return None
    value = meta.get("source_key")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def shared_source_key(meta: dict | None) -> str | None:
    key = source_key_from_meta(meta)
    return key if key and (
        not key.startswith(UNTITLED_KEY_PREFIX) or (meta or {}).get("source_id")
    ) else None


def current_revision_ids(adapter, brain_id, source_key) -> list[str]:
    return sorted(_chunk_ids(_current_chunks(adapter, brain_id, source_key)))


def visible_passage_body(
    metadata: dict | None,
    text: str | None,
    *,
    include_history: bool,
    as_of: datetime.datetime | None = None,
) -> str | None:
    body = (text or "").strip()
    if not body:
        return None
    if as_of is not None:
        if not chunk_is_valid_at(
            type("Chunk", (), {"metadata": metadata, "inserted_at": None})(),
            as_of,
        ):
            return None
        return body
    superseded = None
    if isinstance(metadata, dict):
        superseded = metadata.get("superseded_at") or metadata.get("valid_to")
    if not superseded:
        return body
    if not include_history:
        return None
    if body.startswith("[superseded] "):
        return body
    return f"[superseded] {body}"


def _stamp(source_timestamp: str | None) -> str:
    if source_timestamp and str(source_timestamp).strip():
        return str(source_timestamp).strip()
    return format_instant(utc_now())


def _current_chunks(adapter: Any, brain_id: str, source_key: str) -> list[TextChunk]:
    found: list[TextChunk] = []
    skip = 0
    total = None
    while skip < _MAX_CHUNKS:
        chunks, total = adapter.get_text_chunks(
            brain_id=brain_id,
            limit=_PAGE,
            skip=skip,
            metadata_eq={"source_key": source_key},
        )
        if not chunks:
            break
        for chunk in chunks:
            meta = getattr(chunk, "metadata", None) or {}
            if not meta.get("superseded_at"):
                found.append(chunk)
        skip += len(chunks)
        if total is not None and skip >= int(total):
            break
    return found


def prepare_source_revision(
    adapter: Any,
    *,
    brain_id: str,
    source_text: str,
    meta_keys: dict | None,
    source_timestamp: str | None,
    recorded_at: str | None = None,
    effective_close_at: str | None = None,
    order_by_publication: bool = False,
    revision_override: bool = False,
    crawl_revision: bool = False,
    on_revision_basis: Callable[[str, list[str]], None] | None = None,
    out_superseded: list[str] | None = None,
) -> Revision:
    """Collect older current chunk ids for this key, or report an unchanged hash.

    Inserts do not mark the previous copy superseded. The caller marks those
    ids after the new revision is extracted and written. Unchanged re-pastes
    still close leftover stale copies immediately.

    When opted in, publication timestamps order revisions; the stable ingest
    acceptance time breaks ties or orders revisions lacking a publication date.
    The effective boundary is used only for validity, never for ordering.

    Mutates ``meta_keys`` to record ``source_content_hash`` when a new copy will be stored.
    """
    source_key = source_key_from_meta(meta_keys)
    if source_key is None or not isinstance(meta_keys, dict):
        return "plain"
    digest = source_content_hash(source_text)
    received = parse_instant(recorded_at) or utc_now()
    ingest_at = format_instant(received)
    publication = parse_instant(source_timestamp)
    if order_by_publication:
        meta_keys[_REVISION_RECEIVED_AT] = _order_timestamp(received)
        if publication is not None:
            meta_keys["source_timestamp"] = _order_timestamp(publication)
        else:
            meta_keys.pop("source_timestamp", None)
    try:
        current = _current_chunks(adapter, brain_id, source_key)
    except Exception as exc:
        if order_by_publication or on_revision_basis:
            raise
        print(f"[!] source revision lookup failed for {source_key}: {exc}")
        meta_keys["source_content_hash"] = digest
        return "insert"
    current = revision_scope_chunks(current, meta_keys)
    same_ids = {
        str(chunk.id)
        for chunk in current
        if (getattr(chunk, "metadata", None) or {}).get("source_content_hash") == digest
    }
    stale = [chunk for chunk in current if str(chunk.id) not in same_ids]
    same = [chunk for chunk in current if str(chunk.id) in same_ids]
    closed_at = effective_close_at or (_stamp(source_timestamp) if source_timestamp else ingest_at)
    if order_by_publication:
        from src.core.saving.effective_dates import COARSE_PRECISIONS

        # Do not let a caller-supplied metadata key masquerade as an override.
        meta_keys.pop("revision_override_applied", None)
        orders = [_publication_order(chunk, publication, received) for chunk in stale]
        if -1 in orders:
            return "skipped_stale"
        if stale and not crawl_revision and meta_keys.get("valid_at_precision") in COARSE_PRECISIONS:
            return "skipped_ambiguous"
        if 0 in orders or None in orders:
            if not (revision_override or crawl_revision):
                return "skipped_ambiguous"
            meta_keys["revision_override_applied"] = True
        candidates = [publication, *(_publication_watermark(chunk) for chunk in current)]
        watermark = max((value for value in candidates if value is not None), default=None)
        if watermark is not None:
            meta_keys[_PUBLICATION_WATERMARK] = _order_timestamp(watermark)
        else:
            meta_keys.pop(_PUBLICATION_WATERMARK, None)
    elif publication is not None and _current_is_newer(current, publication):
        return "unchanged"
    if on_revision_basis and (not same or stale):
        on_revision_basis(source_key, sorted(_chunk_ids(current)))
    if same:
        if order_by_publication:
            from src.core.saving.source_revision_lock import source_revision_checkpoint

            source_revision_checkpoint()
        _record_superseded(
            out_superseded,
            _mark(adapter, brain_id, stale, closed_at),
        )
        return "unchanged"
    _record_superseded(out_superseded, _chunk_ids(current))
    meta_keys["source_content_hash"] = digest
    stamped = stamp_valid_from(
        meta_keys, source_timestamp, recorded_at=ingest_at
    )
    if stamped.get(VALID_FROM):
        meta_keys[VALID_FROM] = stamped[VALID_FROM]
    if stamped.get(RECORDED_AT):
        meta_keys[RECORDED_AT] = stamped[RECORDED_AT]
    return "insert"


def close_source_document(
    adapter: Any,
    *,
    brain_id: str,
    source_key: str,
    closed_at: str | None = None,
) -> list[str]:
    """Close current passages for a deleted source document.

    Sets ``valid_to`` / ``superseded_at`` to ``closed_at`` (or now). Chunks
    without ``source_key`` are not touched.
    """
    key = (source_key or "").strip()
    if not key:
        return []
    try:
        current = _current_chunks(adapter, brain_id, key)
    except Exception as exc:
        print(f"[!] source delete lookup failed for {key}: {exc}")
        raise
    if not current:
        return []
    return _mark(adapter, brain_id, current, _stamp(closed_at))


def _chunk_ids(chunks: list[TextChunk]) -> list[str]:
    return [str(chunk.id) for chunk in chunks if getattr(chunk, "id", None)]


def _record_superseded(out_superseded: list[str] | None, ids: list[str]) -> None:
    if out_superseded is None:
        return
    out_superseded.extend(ids)


def _mark(
    adapter: Any,
    brain_id: str,
    chunks: list[TextChunk],
    superseded_at: str,
    superseded_by: str | None = None,
) -> list[str]:
    ids = [str(chunk.id) for chunk in chunks if getattr(chunk, "id", None)]
    if not ids:
        return []
    valid_to = format_instant(parse_instant(superseded_at) or utc_now())
    adapter.mark_text_chunks_superseded(
        ids,
        superseded_at,
        brain_id,
        superseded_by=superseded_by,
        valid_to=valid_to,
    )
    for chunk in chunks:
        meta = getattr(chunk, "metadata", None)
        if not isinstance(meta, dict):
            continue
        meta["superseded_at"] = superseded_at
        meta["valid_to"] = valid_to
        if superseded_by:
            meta["superseded_by"] = superseded_by
    return ids


def _order_timestamp(value: datetime.datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _publication_watermark(chunk: TextChunk) -> datetime.datetime | None:
    meta = getattr(chunk, "metadata", None) or {}
    return max(
        (
            instant for field in (_PUBLICATION_WATERMARK, "source_timestamp")
            if (instant := parse_instant(meta.get(field))) is not None
        ),
        default=None,
    )


def _publication_order(
    chunk: TextChunk, published: datetime.datetime | None, received: datetime.datetime,
) -> int | None:
    """Compare incoming vs stored order without reading either effective date."""
    meta = getattr(chunk, "metadata", None) or {}
    previous_publication = parse_instant(meta.get("source_timestamp"))
    watermark = _publication_watermark(chunk)
    if published is not None and watermark is not None:
        if published < watermark:
            return -1
        if published == watermark and previous_publication is None:
            # This date is not evidence that the dated input postdates the
            # current undated revision. Preserve it and report the tie.
            return 0
    if published is not None and previous_publication is not None and published != previous_publication:
        return 1 if published > previous_publication else -1
    previous_received = (
        parse_instant(meta.get(_REVISION_RECEIVED_AT))
        or parse_instant(meta.get(RECORDED_AT))
        or parse_instant(getattr(chunk, "inserted_at", None))
    )
    if previous_received is None:
        return None
    return (received > previous_received) - (received < previous_received)


def _current_is_newer(chunks: list[TextChunk], incoming_at) -> bool:
    newest = None
    for chunk in chunks:
        meta = getattr(chunk, "metadata", None) or {}
        existing = parse_instant(meta.get("valid_from") or meta.get("source_timestamp"))
        if existing is None:
            continue
        if newest is None or existing > newest:
            newest = existing
    return newest is not None and incoming_at < newest


def _inserted_time(chunk: TextChunk) -> float:
    value = getattr(chunk, "inserted_at", None)
    if isinstance(value, datetime.datetime):
        try:
            return value.timestamp()
        except Exception:
            return 0.0
    return 0.0


def _current_copies(
    adapter: Any, brain_id: str, source_key: str
) -> list[TextChunk] | None:
    """Load live copies for a source key, or None when lookup fails."""
    try:
        return _current_chunks(adapter, brain_id, source_key)
    except Exception:
        return None


def _older_copy(
    adapter: Any,
    brain_id: str,
    chunk: TextChunk,
    cache: dict[str, list[TextChunk] | None],
) -> bool:
    meta = getattr(chunk, "metadata", None) or {}
    if meta.get("superseded_at"):
        return True
    source_key = source_key_from_meta(meta)
    if not source_key:
        return False
    if source_key not in cache:
        cache[source_key] = _current_copies(adapter, brain_id, source_key)
    current = cache[source_key]
    if current is None:
        return False
    return older_than_live_copy(chunk, current, _inserted_time)


def _chunks_from_lookup(result: Any) -> list[Any]:
    if isinstance(result, tuple):
        return list(result[0] or [])
    return list(result or [])


def _load_chunks_by_ids(adapter: Any, ids: list[str], brain_id: str) -> dict[str, Any]:
    unique = list(dict.fromkeys(ids))
    loaded: dict[str, Any] = {}
    for start in range(0, len(unique), _LOOKUP_PAGE):
        batch = unique[start : start + _LOOKUP_PAGE]
        chunks = _chunks_from_lookup(
            adapter.get_text_chunks_by_ids(batch, False, brain_id)
        )
        for chunk in chunks:
            loaded[str(chunk.id)] = chunk
    return loaded


def current_fact_candidates(
    adapter: Any,
    brain_id: str,
    candidates: list[dict],
    *,
    include_history: bool,
    as_of: datetime.datetime | None = None,
) -> list[dict]:
    """Drop facts whose source chunks are all older copies.

    Facts with no chunk id stay. A fact stays when any of its chunks is current
    or missing. The newest chunk for a source key is current until an older one
    is stamped superseded.
    """
    if (include_history and as_of is None) or not candidates:
        return candidates
    ids: list[str] = []
    for candidate in candidates:
        ids.extend(str(item) for item in (candidate.get("chunk_ids") or []) if item)
    if not ids:
        return candidates
    try:
        loaded = _load_chunks_by_ids(adapter, ids, brain_id)
    except Exception:
        return [] if as_of is not None else candidates
    cache: dict[str, list[TextChunk] | None] = {}
    kept: list[dict] = []
    for candidate in candidates:
        chunk_ids = [str(item) for item in (candidate.get("chunk_ids") or []) if item]
        if not chunk_ids:
            kept.append(candidate)
            continue
        if any(chunk_id not in loaded for chunk_id in chunk_ids):
            if as_of is None:
                kept.append(candidate)
            continue
        loaded_chunks = [loaded[chunk_id] for chunk_id in chunk_ids]
        if as_of is not None:
            if any(chunk_is_valid_at(chunk, as_of) for chunk in loaded_chunks):
                kept.append(candidate)
            continue
        if all(_older_copy(adapter, brain_id, chunk, cache) for chunk in loaded_chunks):
            continue
        kept.append(candidate)
    return kept


def screen_passage_hits(
    adapter: Any,
    brain_id: str,
    hits: list[tuple[str, float, str]],
    *,
    include_history: bool,
    as_of: datetime.datetime | None = None,
    unknown_out: list | None = None,
) -> list[tuple[str, float, str]]:
    ids = [str(chunk_id) for chunk_id, _, _ in hits if chunk_id]
    if not ids:
        return hits
    try:
        by_id = _load_chunks_by_ids(adapter, ids, brain_id)
    except Exception:
        return [] if as_of is not None else hits
    cache: dict[str, list[TextChunk] | None] = {}
    screened: list[tuple[str, float, str]] = []
    for chunk_id, score, body in hits:
        chunk = by_id.get(str(chunk_id))
        if chunk is None:
            if as_of is None:
                screened.append((chunk_id, score, body))
            continue
        if as_of is not None:
            status = chunk_validity_status(chunk, as_of)
            if status == VALIDITY_UNKNOWN:
                if unknown_out is not None:
                    unknown_out.append((chunk_id, score, body, chunk))
                continue
            if status != VALIDITY_VALID:
                continue
            screened.append((chunk_id, score, body or getattr(chunk, "text", None) or ""))
            continue
        if not include_history and _older_copy(adapter, brain_id, chunk, cache):
            continue
        meta = getattr(chunk, "metadata", None) or {}
        if not meta.get("superseded_at") and not meta.get("valid_to"):
            screened.append((chunk_id, score, body))
            continue
        visible = visible_passage_body(
            getattr(chunk, "metadata", None),
            body or getattr(chunk, "text", None),
            include_history=include_history,
            as_of=as_of,
        )
        if visible is None:
            continue
        screened.append((chunk_id, score, visible))
    return screened


def embed_candidate_cap(limit: int) -> int:
    return min(_MAX_CHUNKS, max(0, limit) * _EMBED_CANDIDATE_FACTOR)


def _as_vector(value: Any) -> list[float] | None:
    if value is None:
        return None
    embeddings = getattr(value, "embeddings", None)
    if embeddings is not None:
        value = embeddings
    if not isinstance(value, (list, tuple)) or not value:
        return None
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError):
        return None


def _stored_embedding(chunk: Any) -> list[float] | None:
    for attr in ("embeddings", "embedding", "vector"):
        found = _as_vector(getattr(chunk, attr, None))
        if found:
            return found
    meta = getattr(chunk, "metadata", None) or {}
    if not isinstance(meta, dict):
        return None
    for key in ("embeddings", "embedding", "vector"):
        found = _as_vector(meta.get(key))
        if found:
            return found
    return None


def _compatible_vector(
    value: list[float] | None, query_vector: list[float] | None
) -> list[float] | None:
    if not value or not query_vector or len(value) != len(query_vector):
        return None
    return value


def _recency_sort_key(value: str) -> tuple[float, str]:
    parsed = parse_instant(value)
    if parsed is not None:
        return (parsed.timestamp(), value)
    return (float("-inf"), value)


def _lexical_overlap(query_text: str | None, body: str) -> float:
    if not query_text:
        return 0.0
    query_terms = set(query_text.lower().split())
    if not query_terms:
        return 0.0
    return float(len(query_terms & set(body.lower().split())))


def _batch_embed(
    texts: list[str],
    embed: Callable[[str], list[float]] | None,
    embed_many: Callable[[list[str]], list[list[float]]] | None,
) -> tuple[list[list[float] | None] | None, bool]:
    if not texts:
        return [], False
    batchers = [
        batch
        for batch in (embed_many, getattr(embed, "embed_texts", None))
        if callable(batch)
    ]
    if not batchers:
        return None, False
    for batch in batchers:
        try:
            vectors = batch(texts)
        except Exception:
            continue
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            continue
        return [_as_vector(item) for item in vectors], True
    return [None] * len(texts), True


def _candidate_vectors(
    bodies: list[str],
    stored: list[list[float] | None],
    embed: Callable[[str], list[float]] | None,
    embed_many: Callable[[list[str]], list[list[float]]] | None,
    query_vector: list[float] | None,
) -> list[list[float] | None]:
    if not query_vector:
        return [None] * len(bodies)
    vectors = [_compatible_vector(item, query_vector) for item in stored]
    missing = [index for index, item in enumerate(vectors) if not item]
    if not missing:
        return vectors
    batched, attempted = _batch_embed(
        [bodies[index] for index in missing], embed, embed_many
    )
    if batched is not None:
        for index, vector in zip(missing, batched):
            compatible = _compatible_vector(vector, query_vector)
            if compatible:
                vectors[index] = compatible
        if attempted:
            return vectors
    missing = [index for index, item in enumerate(vectors) if not item]
    if missing and callable(embed):
        for index in missing:
            try:
                vectors[index] = _compatible_vector(
                    _as_vector(embed(bodies[index])), query_vector
                )
            except Exception:
                vectors[index] = None
    return vectors


def _chunk_identity(chunk: Any) -> str:
    chunk_id = getattr(chunk, "id", None)
    if chunk_id:
        return str(chunk_id)
    meta = getattr(chunk, "metadata", None) or {}
    recency = str(meta.get("superseded_at") or "") if isinstance(meta, dict) else ""
    return f"{getattr(chunk, 'text', None) or ''}|{recency}"


def _superseded_page(
    adapter: Any,
    brain_id: str,
    key: str,
    needed: int,
    *,
    order: str,
) -> list:
    collected: list = []
    skip = 0
    page = min(_PAGE, max(needed + _FETCH_BUFFER, needed, 1))
    while len(collected) < needed and skip < _MAX_CHUNKS:
        limit = min(page, _MAX_CHUNKS - skip)
        kwargs = {
            "brain_id": brain_id,
            "limit": limit,
            "skip": skip,
            "metadata_eq": {"source_key": key},
        }
        try:
            stored, total = adapter.get_text_chunks(**kwargs, order=order)
        except TypeError:
            try:
                stored, total = adapter.get_text_chunks(**kwargs)
            except Exception:
                break
        except Exception:
            break
        if not stored:
            break
        skip += len(stored)
        for chunk in stored:
            if (getattr(chunk, "metadata", None) or {}).get("superseded_at"):
                collected.append(chunk)
                if len(collected) >= needed:
                    break
        if skip >= int(total or 0):
            break
    return collected


def _superseded_chunks_for_key(adapter: Any, brain_id: str, key: str, needed: int) -> list:
    if needed <= 0:
        return []
    newest = _superseded_page(adapter, brain_id, key, needed, order="desc")
    earliest = _superseded_page(adapter, brain_id, key, 1, order="asc")
    pinned = earliest[0] if earliest else None
    merged: list = []
    seen: set[str] = set()
    if pinned is not None:
        merged.append(pinned)
        seen.add(_chunk_identity(pinned))
    for chunk in newest:
        identity = _chunk_identity(chunk)
        if identity in seen:
            continue
        seen.add(identity)
        merged.append(chunk)
        if len(merged) >= needed:
            break
    return merged


def _select_revision_candidates(
    collected: list[tuple[tuple[float, str], str, str, list[float] | None, str]],
    embed_cap: int,
) -> list[tuple[tuple[float, str], str, str, list[float] | None, str]]:
    if embed_cap <= 0 or not collected:
        return []
    newest_of_body: dict[str, tuple[tuple[float, str], str, str, list[float] | None, str]] = {}
    earliest_when: dict[str, tuple[float, str]] = {}
    earliest_body_by_key: dict[str, str] = {}
    for item in collected:
        body = item[2]
        current = newest_of_body.get(body)
        if current is None or item[0] > current[0]:
            newest_of_body[body] = item
        key = item[4]
        if key not in earliest_when or item[0] < earliest_when[key]:
            earliest_when[key] = item[0]
            earliest_body_by_key[key] = body
    pinned: list[tuple[tuple[float, str], str, str, list[float] | None, str]] = []
    seen: set[str] = set()
    for body in earliest_body_by_key.values():
        if body in seen:
            continue
        seen.add(body)
        pinned.append(newest_of_body[body])
    newest_first = sorted(newest_of_body.values(), key=lambda item: item[0], reverse=True)
    selected: list[tuple[tuple[float, str], str, str, list[float] | None, str]] = []
    selected_bodies: set[str] = set()
    for item in pinned + newest_first:
        body = item[2]
        if body in selected_bodies:
            continue
        selected_bodies.add(body)
        selected.append(item)
        if len(selected) >= embed_cap:
            break
    return selected


def prior_revision_texts(
    adapter: Any,
    brain_id: str,
    hits: list[tuple[str, float, str]],
    *,
    limit: int,
    query_text: str | None = None,
    query_vector: list[float] | None = None,
    embed: Callable[[str], list[float]] | None = None,
    embed_many: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[str]:
    """Load superseded copies for the source keys already in these hits.

    Search does not have to rank the older copy. The key on a current hit is enough.
    When a query is provided, older copies are ordered by relevance, then recency.
    Embedding is capped to the earliest copy per source_key plus the newest
    remaining copies, and prefers stored vectors.
    """
    cap = max(0, limit)
    if cap == 0:
        return []
    ids = [str(chunk_id) for chunk_id, _, _ in hits if chunk_id]
    if not ids:
        return []
    try:
        chunks, _ = adapter.get_text_chunks_by_ids(ids, False, brain_id)
    except Exception:
        return []
    keys: list[str] = []
    for chunk in chunks:
        key = source_key_from_meta(getattr(chunk, "metadata", None))
        if key and key not in keys:
            keys.append(key)
    embed_cap = embed_candidate_cap(cap)
    collected: list[tuple[tuple[float, str], str, str, list[float] | None, str]] = []
    for key in keys:
        older = _superseded_chunks_for_key(adapter, brain_id, key, embed_cap)
        for chunk in older:
            meta = getattr(chunk, "metadata", None) or {}
            body = visible_passage_body(
                meta,
                getattr(chunk, "text", None),
                include_history=True,
            )
            if not body:
                continue
            recency = str(meta.get("superseded_at") or "") if isinstance(meta, dict) else ""
            collected.append(
                (_recency_sort_key(recency), recency, body, _stored_embedding(chunk), key)
            )
    candidates = _select_revision_candidates(collected, embed_cap)
    bodies = [body for _key, _recency, body, _vector, _source in candidates]
    vectors = _candidate_vectors(
        bodies,
        [vector for _key, _recency, _body, vector, _source in candidates],
        embed,
        embed_many,
        query_vector,
    )
    use_cosine = bool(query_vector) and all(
        _compatible_vector(vector, query_vector) for vector in vectors
    )
    ranked = [
        (
            cosine(query_vector, vector)
            if use_cosine and query_vector and vector
            else _lexical_overlap(query_text, body),
            recency,
            body,
        )
        for (_key, recency, body, _stored, _source), vector in zip(candidates, vectors)
    ]
    ranked.sort(key=lambda item: _recency_sort_key(item[1]), reverse=True)
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [body for _score, _recency, body in ranked[:cap]]


def screened_passage_texts(
    adapter: Any,
    brain_id: str,
    passages: list[tuple[str, float, str]],
    *,
    include_history: bool,
    limit: int,
    as_of: datetime.datetime | None = None,
    unknown_out: list | None = None,
) -> list[str]:
    screened = screen_passage_hits(
        adapter,
        brain_id,
        passages,
        include_history=include_history,
        as_of=as_of,
        unknown_out=unknown_out,
    )
    return [text for _, _, text in screened if text][: max(0, limit)]


def current_record_texts(
    adapter: Any,
    brain_id: str,
    records: list,
    chunks: list[TextChunk],
    *,
    include_history: bool,
    as_of: datetime.datetime | None = None,
) -> list[str]:
    """JSON for structured records that are still a current passage.

    A record is left out when its text matches an older copy and no current
    copy. Records with other text stay. History keeps every record.
    """
    cache: dict[str, list[TextChunk] | None] = {}
    older: set[str] = set()
    current: set[str] = set()
    if as_of is not None:
        for chunk in chunks:
            body = (getattr(chunk, "text", None) or "").strip()
            if not body:
                continue
            if chunk_is_valid_at(chunk, as_of):
                current.add(body)
            else:
                older.add(body)
    elif not include_history:
        for chunk in chunks:
            body = (getattr(chunk, "text", None) or "").strip()
            if not body:
                continue
            if _older_copy(adapter, brain_id, chunk, cache):
                older.add(body)
            else:
                current.add(body)
    lines: list[str] = []
    for record in records:
        if as_of is not None:
            inserted = parse_instant(getattr(record, "inserted_at", None))
            if inserted is not None and inserted > as_of:
                continue
        data = getattr(record, "data", None)
        if not isinstance(data, dict) or not data:
            continue
        body = data.get("text")
        if (
            (as_of is not None or not include_history)
            and isinstance(body, str)
            and body.strip() in older
            and body.strip() not in current
        ):
            continue
        lines.append(json.dumps(data))
    return lines


def current_chunk_body(
    adapter: Any,
    brain_id: str,
    chunk: TextChunk,
    *,
    include_history: bool,
    cache: dict[str, list[TextChunk] | None],
    as_of: datetime.datetime | None = None,
) -> str | None:
    if as_of is not None:
        if not chunk_is_valid_at(chunk, as_of):
            return None
        return (getattr(chunk, "text", None) or "").strip() or None
    if not include_history and _older_copy(adapter, brain_id, chunk, cache):
        return None
    return visible_passage_body(
        getattr(chunk, "metadata", None),
        getattr(chunk, "text", None),
        include_history=include_history,
        as_of=as_of,
    )
