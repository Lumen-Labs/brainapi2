"""Opt-in source identity for passages.

Chunks without ``source_key`` are never read or rewritten by this module.
"""

from __future__ import annotations

import datetime
import hashlib
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from src.constants.data import TextChunk

Revision = Literal["plain", "insert", "unchanged"]
_PAGE = 100
_MAX_CHUNKS = 500


def source_content_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def page_source_key(url: str | None, canonical_url: str | None = None) -> str | None:
    raw = (canonical_url or "").strip() or (url or "").strip()
    if not raw:
        return None
    try:
        parts = urlsplit(raw)
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not parts.hostname:
        return None
    host = parts.hostname.lower()
    port = parts.port
    if port and not ((scheme == "https" and port == 443) or (scheme == "http" and port == 80)):
        host = f"{host}:{port}"
    path = parts.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    if path != "/":
        path = "/" + path.lstrip("/")
    location = urlunsplit((scheme, host, path, parts.query, ""))
    return f"web:{location}"


def cited_chunk_ids(properties: dict | None) -> list[str]:
    props = properties or {}
    cited = [str(item) for item in (props.get("source_chunk_ids") or []) if str(item or "").strip()]
    if cited:
        return cited
    single = str(props.get("source_chunk_id") or "").strip()
    return [single] if single else []


def exclusively_supported(cited: list[str], retired: set[str]) -> bool:
    return bool(cited) and all(item in retired for item in cited)


def relationship_is_current(predicate: Any) -> bool:
    props = getattr(predicate, "properties", None) or {}
    if props.get("invalid_at"):
        return False
    if getattr(predicate, "deprecated", False):
        return False
    return True


def retire_exclusive_relationships(graph: Any, brain_id: str, chunk_ids: list[str], at: str) -> None:
    retired = {str(item) for item in chunk_ids if str(item)}
    if graph is None or not retired:
        return
    _nodes, triples = graph.nodes_and_edges_citing(brain_id, list(retired), [])
    for triple in triples or []:
        if not isinstance(triple, tuple) or len(triple) < 2:
            continue
        predicate = triple[1]
        props = getattr(predicate, "properties", None) or {}
        cited = cited_chunk_ids(props)
        if not exclusively_supported(cited, retired) or not relationship_is_current(predicate):
            continue
        uuid = str(getattr(predicate, "uuid", "") or props.get("uuid") or "").strip()
        if not uuid:
            continue
        graph.update_properties(
            uuid,
            "relationship",
            brain_id=brain_id,
            new_properties={"invalid_at": at, "deprecated": True},
        )


def source_key_from_meta(meta: dict | None) -> str | None:
    if not isinstance(meta, dict):
        return None
    value = meta.get("source_key")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def visible_passage_body(
    metadata: dict | None,
    text: str | None,
    *,
    include_history: bool,
) -> str | None:
    body = (text or "").strip()
    if not body:
        return None
    superseded = None
    if isinstance(metadata, dict):
        superseded = metadata.get("superseded_at")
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
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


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
    graph: Any = None,
) -> Revision:
    """Mark older current chunks for this key, or report that the hash is unchanged.

    Mutates ``meta_keys`` to record ``source_content_hash`` when a new copy will be stored.
    """
    source_key = source_key_from_meta(meta_keys)
    if source_key is None or not isinstance(meta_keys, dict):
        return "plain"
    digest = source_content_hash(source_text)
    try:
        current = _current_chunks(adapter, brain_id, source_key)
    except Exception as exc:
        print(f"[!] source revision lookup failed for {source_key}: {exc}")
        meta_keys["source_content_hash"] = digest
        return "insert"
    same_ids = {
        str(chunk.id)
        for chunk in current
        if (getattr(chunk, "metadata", None) or {}).get("source_content_hash") == digest
    }
    stale = [chunk for chunk in current if str(chunk.id) not in same_ids]
    same = [chunk for chunk in current if str(chunk.id) in same_ids]
    stamp = _stamp(source_timestamp)
    if same:
        _retire_marked(graph, brain_id, _mark(adapter, brain_id, stale, stamp), stamp)
        return "unchanged"
    _retire_marked(graph, brain_id, _mark(adapter, brain_id, current, stamp), stamp)
    meta_keys["source_content_hash"] = digest
    return "insert"


def _mark(adapter: Any, brain_id: str, chunks: list[TextChunk], superseded_at: str) -> list[str]:
    ids = [str(chunk.id) for chunk in chunks if getattr(chunk, "id", None)]
    if not ids:
        return []
    adapter.mark_text_chunks_superseded(ids, superseded_at, brain_id)
    return ids


def _retire_marked(graph: Any, brain_id: str, chunk_ids: list[str], at: str) -> None:
    if not chunk_ids or graph is None:
        return
    try:
        retire_exclusive_relationships(graph, brain_id, chunk_ids, at)
    except Exception as exc:
        print(f"[!] source fact retirement failed: {exc}")


def screen_passage_hits(
    adapter: Any,
    brain_id: str,
    hits: list[tuple[str, float, str]],
    *,
    include_history: bool,
) -> list[tuple[str, float, str]]:
    ids = [str(chunk_id) for chunk_id, _, _ in hits if chunk_id]
    if not ids:
        return hits
    try:
        chunks, _ = adapter.get_text_chunks_by_ids(ids, False, brain_id)
    except Exception:
        return hits
    by_id = {str(chunk.id): chunk for chunk in chunks}
    screened: list[tuple[str, float, str]] = []
    for chunk_id, score, body in hits:
        chunk = by_id.get(str(chunk_id))
        if chunk is None:
            screened.append((chunk_id, score, body))
            continue
        meta = getattr(chunk, "metadata", None) or {}
        if not meta.get("superseded_at"):
            screened.append((chunk_id, score, body))
            continue
        visible = visible_passage_body(
            getattr(chunk, "metadata", None),
            body or getattr(chunk, "text", None),
            include_history=include_history,
        )
        if visible is None:
            continue
        screened.append((chunk_id, score, visible))
    return screened
