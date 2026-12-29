"""Helpers for /retrieve/context lexical matching, pooling, and neighbors."""

import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

CONTEXT_POOL_K = 24
CONTEXT_SECTION_CAP = 3
CONTEXT_NEIGHBOR_HIT_K = 3
CONTEXT_NEIGHBOR_CAP = 2
CONTEXT_NEIGHBOR_SCORE_SLACK = 0.15

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "from",
        "with",
        "by",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "must",
        "shall",
        "should",
        "may",
        "might",
        "can",
        "could",
        "will",
        "would",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "before",
        "after",
        "into",
        "about",
        "than",
        "then",
        "so",
        "not",
        "no",
        "nor",
        "too",
        "very",
        "just",
        "also",
        "under",
        "over",
        "per",
        "via",
    }
)
_CITATION_RE = re.compile(
    r"(?:§{1,4}[ \t]{0,4})?(\d{1,4}(?:\.\d{1,6}){1,6}(?:\([A-Za-z0-9]{1,8}\)){0,4})",
    re.IGNORECASE,
)
_DEFINITION_PATTERNS = (
    re.compile(
        r"what counts as\s+['\"]([^'\"]+)['\"]",
        re.IGNORECASE,
    ),
    re.compile(
        r"what counts as\s+([A-Za-z][\w\-]*(?:\s+[A-Za-z][\w\-]*){0,4})"
        r"(?:\s+under|\s+in|\s+for|\s+of|\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdefine\s+['\"]([^'\"]+)['\"]",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdefine\s+([A-Za-z][\w\-]*(?:\s+[A-Za-z][\w\-]*){0,4})(?:\?|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"definition of\s+['\"]([^'\"]+)['\"]",
        re.IGNORECASE,
    ),
    re.compile(
        r"definition of\s+([A-Za-z][\w\-]*(?:\s+[A-Za-z][\w\-]*){0,4})"
        r"(?:\s+under|\s+in|\s+for|\?|$)",
        re.IGNORECASE,
    ),
)
_HEADING_LINE_RE = re.compile(
    r"(?m)^(?:#{1,6}[ \t]{0,4})?(?:§{1,4}[ \t]{0,4})?"
    r"\d{1,4}(?:\.\d{1,6}){1,6}(?:\([^)\n]{1,24}\))?\.?[ \t]+\S.*$"
)
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+\S.*$")
_SOURCE_KEYS = (
    "source_file",
    "source_filename",
    "filename",
    "source_key",
    "source_id",
)


def content_tokens(text: str) -> list[str]:
    """Return unique non-stopword tokens from a query or passage."""
    found: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(text or ""):
        token = raw.lower()
        if len(token) < 2 or token in _STOPWORDS or token in seen:
            continue
        seen.add(token)
        found.append(token)
    return found


def prepare_context_bm25_query(text: str) -> str:
    """Drop stopwords so context BM25 can OR remaining content tokens."""
    tokens = content_tokens(text)
    if not tokens:
        return (text or "").strip()
    return " ".join(tokens)


def minimum_should_match(token_count: int) -> int:
    """Require one content token on short queries and two otherwise."""
    if token_count <= 2:
        return 1
    return 2


def extract_citation_ids(query: str) -> list[str]:
    """Return dotted section identifiers found in a query."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _CITATION_RE.finditer(query or ""):
        ident = match.group(1)
        key = ident.lower()
        if key in seen:
            continue
        seen.add(key)
        found.append(ident)
    return found


def citation_boundary_pattern(identifier: str) -> re.Pattern[str]:
    """Match a citation only when it is not a prefix of a longer identifier."""
    escaped = re.escape(identifier)
    return re.compile(rf"(?<![\d.]){escaped}(?![\d\w])", re.IGNORECASE)


def text_has_citation(text: str, identifier: str) -> bool:
    """Return True when chunk text contains the citation as a whole token."""
    if not text or not identifier:
        return False
    return citation_boundary_pattern(identifier).search(text) is not None


def heading_has_citation(text: str, identifier: str) -> bool:
    """Prefer citation matches that appear on a heading line."""
    if not text or not identifier:
        return False
    pattern = citation_boundary_pattern(identifier)
    for line in (text or "").splitlines()[:12]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#") or stripped.startswith("§") or "§" in stripped[:8]:
            if pattern.search(stripped):
                return True
        if pattern.search(stripped) and (
            stripped.lower().startswith(identifier.lower())
            or stripped.lower().startswith("§")
        ):
            return True
    return False


def extract_definition_term(query: str) -> Optional[str]:
    """Extract the target term from define / definition / counts-as queries."""
    blob = (query or "").strip()
    if not blob:
        return None
    for pattern in _DEFINITION_PATTERNS:
        match = pattern.search(blob)
        if not match:
            continue
        term = " ".join(match.group(1).split()).strip(" .,;:!?")
        if term:
            return term
    return None


def definition_entry_pattern(term: str) -> re.Pattern[str]:
    """Match a definition entry that opens with '<term> means'."""
    escaped = re.escape(term.strip())
    return re.compile(
        rf"(?im)^(?:\s*[-*]\s*)?{escaped}\s+means\b",
    )


def text_opens_definition(text: str, term: str) -> bool:
    """Return True when a chunk opens a definition entry for the term."""
    if not text or not term:
        return False
    return definition_entry_pattern(term).search(text) is not None


def extract_section_heading(text: str) -> Optional[str]:
    """Return the first section heading found in chunk text."""
    blob = text or ""
    match = _HEADING_LINE_RE.search(blob)
    if match:
        return " ".join(match.group(0).split())
    match = _MD_HEADING_RE.search(blob)
    if match:
        return " ".join(match.group(0).split())
    return None


def last_section_heading(text: str) -> Optional[str]:
    """Return the last section heading found in chunk text."""
    blob = text or ""
    found = list(_HEADING_LINE_RE.finditer(blob))
    if not found:
        found = list(_MD_HEADING_RE.finditer(blob))
    if not found:
        return None
    return " ".join(found[-1].group(0).split())


def chunk_index_of(metadata: Any) -> Optional[int]:
    """Read chunk_index from metadata when it is an integer."""
    if not isinstance(metadata, dict):
        return None
    raw = metadata.get("chunk_index")
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def source_key_of(metadata: Any) -> Optional[str]:
    """Read source_key or source_id from chunk metadata."""
    if not isinstance(metadata, dict):
        return None
    for key in ("source_key", "source_id"):
        value = str(metadata.get(key) or "").strip()
        if value:
            return value
    return None


def source_file_of(metadata: Any, fallback: str = "") -> str:
    """Read a source file identifier from metadata, else fallback."""
    if isinstance(metadata, dict):
        for key in _SOURCE_KEYS:
            value = str(metadata.get(key) or "").strip()
            if value:
                return value
    return fallback


def section_label_of(text: str, metadata: Any) -> str:
    """Resolve the section label used for diversity capping."""
    if isinstance(metadata, dict):
        stored = str(metadata.get("section_heading") or "").strip()
        if stored:
            return stored
        clause = str(metadata.get("clause_id") or "").strip()
        if clause:
            return clause
    heading = extract_section_heading(text or "")
    return heading or ""


def passage_section_key(
    chunk_id: str,
    text: str,
    metadata: Any,
) -> tuple[str, str]:
    """Return the (source, section) key used by the diversity cap."""
    source = source_file_of(metadata, fallback=chunk_id)
    section = section_label_of(text, metadata) or chunk_id
    return source, section


def top_candidates_redundant(
    ranked_ids: list[str],
    texts: dict[str, str],
    metadata_by_id: dict[str, Any],
    *,
    cut: int = 8,
    cap: int = CONTEXT_SECTION_CAP,
) -> bool:
    """Return True when the top cut repeats the same source section."""
    counts: dict[tuple[str, str], int] = {}
    for chunk_id in ranked_ids[: max(int(cut), 0)]:
        key = passage_section_key(
            chunk_id,
            texts.get(chunk_id, ""),
            metadata_by_id.get(chunk_id),
        )
        counts[key] = counts.get(key, 0) + 1
    return any(value > cap or value >= 3 for value in counts.values())


def apply_conditional_section_cap(
    ranked_ids: list[str],
    texts: dict[str, str],
    metadata_by_id: dict[str, Any],
    *,
    cut: int = 8,
    cap: int = CONTEXT_SECTION_CAP,
) -> list[str]:
    """Cap repeated sections only when the current top cut is redundant."""
    ranked = [item for item in ranked_ids if item]
    if not ranked:
        return []
    if not top_candidates_redundant(
        ranked, texts, metadata_by_id, cut=cut, cap=cap
    ):
        return ranked
    kept: list[str] = []
    deferred: list[str] = []
    counts: dict[tuple[str, str], int] = {}
    for chunk_id in ranked:
        key = passage_section_key(
            chunk_id,
            texts.get(chunk_id, ""),
            metadata_by_id.get(chunk_id),
        )
        used = counts.get(key, 0)
        if used >= cap:
            deferred.append(chunk_id)
            continue
        counts[key] = used + 1
        kept.append(chunk_id)
    return kept + deferred


def merge_precut_pool(
    ranked_ids: list[str],
    extra_id_lists: Optional[list[list[str]]] = None,
    *,
    pool_k: int = CONTEXT_POOL_K,
) -> list[str]:
    """Merge ranked hits with extras and keep extras inside the pre-cut pool."""
    extras: list[str] = []
    extra_seen: set[str] = set()
    for extra in extra_id_lists or []:
        for chunk_id in extra:
            key = str(chunk_id or "")
            if not key or key in extra_seen:
                continue
            extra_seen.add(key)
            extras.append(key)
    ranked: list[str] = []
    seen: set[str] = set()
    for chunk_id in ranked_ids:
        key = str(chunk_id or "")
        if not key or key in seen:
            continue
        seen.add(key)
        ranked.append(key)
    merged = list(ranked)
    for key in extras:
        if key in seen:
            continue
        seen.add(key)
        merged.append(key)
    limit = max(int(pool_k), 0)
    if len(merged) <= limit:
        return merged
    ranked_set = set(ranked)
    kept_extras = [key for key in extras if key not in ranked_set]
    budget = max(limit - len(kept_extras), 0)
    return (ranked[:budget] + kept_extras)[:limit]


def citation_boost_ids(
    query: str,
    texts_by_id: dict[str, str],
) -> list[str]:
    """Return chunk ids whose text matches a query citation on a token boundary."""
    identifiers = extract_citation_ids(query)
    if not identifiers or not texts_by_id:
        return []
    heading_hits: list[str] = []
    body_hits: list[str] = []
    for chunk_id, body in texts_by_id.items():
        matched_heading = False
        matched_body = False
        for ident in identifiers:
            if heading_has_citation(body, ident):
                matched_heading = True
                break
            if text_has_citation(body, ident):
                matched_body = True
        if matched_heading:
            heading_hits.append(chunk_id)
        elif matched_body:
            body_hits.append(chunk_id)
    return heading_hits + body_hits


def definition_boost_ids(
    query: str,
    texts_by_id: dict[str, str],
) -> list[str]:
    """Return chunk ids that open a definition entry for the query term."""
    term = extract_definition_term(query)
    if not term:
        return []
    hits: list[str] = []
    for chunk_id, body in texts_by_id.items():
        if text_opens_definition(body, term):
            hits.append(chunk_id)
    return hits


def neighbor_targets(
    ranked_ids: list[str],
    metadata_by_id: dict[str, Any],
    *,
    hit_k: int = CONTEXT_NEIGHBOR_HIT_K,
) -> list[tuple[str, str, int]]:
    """Return top hits that have both source_key and chunk_index metadata."""
    targets: list[tuple[str, str, int]] = []
    for chunk_id in ranked_ids[: max(int(hit_k), 0)]:
        meta = metadata_by_id.get(chunk_id)
        source_key = source_key_of(meta)
        index = chunk_index_of(meta)
        if source_key is None or index is None:
            continue
        targets.append((chunk_id, source_key, index))
    return targets


def _neighbor_continues_hit(
    sibling: Any,
    hit_id: str,
    hit_index: int,
    *,
    hit_section: str,
    hit_score: float,
    scores: dict[str, float],
) -> Optional[str]:
    """Return the sibling id when it continues the hit or scores nearby."""
    sibling_id = str(getattr(sibling, "id", "") or "")
    if not sibling_id or sibling_id == hit_id:
        return None
    meta = getattr(sibling, "metadata", None)
    index = chunk_index_of(meta)
    if index is None or abs(index - hit_index) != 1:
        return None
    body = getattr(sibling, "text", "") or ""
    sibling_section = section_label_of(body, meta)
    same_section = bool(hit_section) and sibling_section == hit_section
    sibling_score = scores.get(sibling_id)
    close_score = (
        sibling_score is not None
        and abs(float(sibling_score) - float(hit_score))
        <= CONTEXT_NEIGHBOR_SCORE_SLACK
    )
    continues = (not extract_section_heading(body)) and bool(hit_section)
    if same_section or close_score or continues:
        return sibling_id
    return None


def select_neighbor_ids(
    hit_id: str,
    hit_index: int,
    siblings: list[Any],
    *,
    hit_score: float,
    scores: dict[str, float],
    texts: dict[str, str],
    metadata_by_id: dict[str, Any],
) -> list[str]:
    """Keep ±1 siblings that continue the hit section or score nearby."""
    hit_section = section_label_of(
        texts.get(hit_id, ""), metadata_by_id.get(hit_id)
    )
    chosen: list[str] = []
    for sibling in siblings:
        neighbor_id = _neighbor_continues_hit(
            sibling,
            hit_id,
            hit_index,
            hit_section=hit_section,
            hit_score=hit_score,
            scores=scores,
        )
        if neighbor_id:
            chosen.append(neighbor_id)
    return chosen


def log_context_stage(stage: str, **payload: Any) -> None:
    """Emit a debug log for one retrieval stage when debug logging is on."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
    logger.debug("context retrieve %s %s", stage, payload)


def _chunks_from_lookup(data_adapter: Any, brain_id: str, query_text: str) -> list[Any]:
    """Look up chunks by text and ignore backends that do not return a list."""
    getter = getattr(data_adapter, "get_text_chunks", None)
    if getter is None or not query_text:
        return []
    try:
        result = getter(
            brain_id, limit=40, skip=0, query_text=query_text
        )
    except TypeError:
        try:
            result = getter(brain_id, 40, 0, query_text)
        except Exception:  # pylint: disable=broad-exception-caught
            return []
    except Exception:  # pylint: disable=broad-exception-caught
        return []
    if not isinstance(result, tuple) or not result:
        return []
    chunks = result[0]
    if not isinstance(chunks, list):
        return []
    return chunks


def collect_lexical_boost_hits(
    data_adapter: Any,
    query: str,
    brain_id: str,
    texts_by_id: dict[str, str],
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """Find citation and definition boosts, updating text and metadata maps."""
    texts = dict(texts_by_id)
    metadata_by_id: dict[str, Any] = {}
    probes: list[str] = []
    probes.extend(extract_citation_ids(query))
    term = extract_definition_term(query)
    if term:
        probes.append(term)
    for probe in probes:
        for chunk in _chunks_from_lookup(data_adapter, brain_id, probe):
            chunk_id = str(getattr(chunk, "id", "") or "")
            if not chunk_id:
                continue
            texts[chunk_id] = getattr(chunk, "text", "") or texts.get(chunk_id, "")
            metadata_by_id[chunk_id] = getattr(chunk, "metadata", None)
    boosted = citation_boost_ids(query, texts) + definition_boost_ids(query, texts)
    ordered: list[str] = []
    seen: set[str] = set()
    for chunk_id in boosted:
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        ordered.append(chunk_id)
    return ordered, texts, metadata_by_id


def load_chunk_metadata(
    data_adapter: Any,
    brain_id: str,
    chunk_ids: list[str],
    metadata_by_id: dict[str, Any],
    texts_by_id: dict[str, str],
) -> None:
    """Fill missing chunk metadata and text for the current candidate ids."""
    missing = [cid for cid in chunk_ids if cid and cid not in metadata_by_id]
    getter = getattr(data_adapter, "get_text_chunks_by_ids", None)
    if not missing or getter is None:
        return
    try:
        result = getter(missing, False, brain_id)
    except Exception:  # pylint: disable=broad-exception-caught
        return
    if not isinstance(result, tuple) or not result:
        return
    chunks = result[0]
    if not isinstance(chunks, list):
        return
    for chunk in chunks:
        chunk_id = str(getattr(chunk, "id", "") or "")
        if not chunk_id:
            continue
        metadata_by_id[chunk_id] = getattr(chunk, "metadata", None)
        if chunk_id not in texts_by_id:
            texts_by_id[chunk_id] = getattr(chunk, "text", "") or ""


def _source_siblings(
    data_adapter: Any, brain_id: str, source_key: str
) -> list[Any]:
    """Load sibling chunks for a source_key, or an empty list on lookup failure."""
    getter = getattr(data_adapter, "get_text_chunks", None)
    if getter is None:
        return []
    try:
        result = getter(
            brain_id=brain_id,
            limit=80,
            skip=0,
            metadata_eq={"source_key": source_key},
        )
    except Exception:  # pylint: disable=broad-exception-caught
        return []
    if not isinstance(result, tuple) or not result:
        return []
    siblings = result[0]
    if not isinstance(siblings, list):
        return []
    return siblings


def _remember_siblings(
    siblings: list[Any],
    texts_by_id: dict[str, str],
    metadata_by_id: dict[str, Any],
) -> None:
    """Cache sibling text and metadata for later pooling."""
    for sibling in siblings:
        sibling_id = str(getattr(sibling, "id", "") or "")
        if not sibling_id:
            continue
        texts_by_id.setdefault(sibling_id, getattr(sibling, "text", "") or "")
        metadata_by_id.setdefault(sibling_id, getattr(sibling, "metadata", None))


def collect_neighbor_hits(
    data_adapter: Any,
    brain_id: str,
    ranked_ids: list[str],
    *,
    texts_by_id: dict[str, str],
    metadata_by_id: dict[str, Any],
    scores: dict[str, float],
) -> list[str]:
    """Pull at most two ±1 neighbors for top hits that carry chunk indexes."""
    if getattr(data_adapter, "get_text_chunks", None) is None:
        return []
    added: list[str] = []
    seen = set(ranked_ids)
    for hit_id, source_key, hit_index in neighbor_targets(
        ranked_ids, metadata_by_id
    ):
        if len(added) >= CONTEXT_NEIGHBOR_CAP:
            break
        siblings = _source_siblings(data_adapter, brain_id, source_key)
        _remember_siblings(siblings, texts_by_id, metadata_by_id)
        for neighbor_id in select_neighbor_ids(
            hit_id,
            hit_index,
            siblings,
            hit_score=float(scores.get(hit_id, 0.0)),
            scores=scores,
            texts=texts_by_id,
            metadata_by_id=metadata_by_id,
        ):
            if neighbor_id in seen:
                continue
            seen.add(neighbor_id)
            added.append(neighbor_id)
            if len(added) >= CONTEXT_NEIGHBOR_CAP:
                break
    return added


def finalize_context_pool(
    ranked_ids: list[str],
    texts_by_id: dict[str, str],
    metadata_by_id: dict[str, Any],
    extra_id_lists: Optional[list[list[str]]] = None,
    *,
    limit: int,
    pool_k: int = CONTEXT_POOL_K,
) -> list[str]:
    """Build the pre-cut pool, apply the conditional section cap, then cut."""
    pool = merge_precut_pool(
        ranked_ids, extra_id_lists, pool_k=max(int(pool_k), int(limit), 1)
    )
    diversified = apply_conditional_section_cap(
        pool, texts_by_id, metadata_by_id, cut=min(8, max(int(limit), 1))
    )
    return diversified[: max(int(limit), 0)]
