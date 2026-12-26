from __future__ import annotations

import math
import re
from collections.abc import Iterable
from contextlib import nullcontext
from datetime import datetime
from typing import Any

from src.core.intent.models import IntentFact
from src.core.intent.parse import lexical_score
from src.core.intent.recall_numeric import (
    NUMBER,
    constraint_state,
    lexical_query,
    number_anchors,
    strip_template,
    without_as_of,
)
from src.core.intent.status import intent_fact_from_chunk, intent_fact_from_row
from src.core.saving.validity import (
    SUPERSEDED_BY,
    VALID_FROM,
    VALID_TO,
    chunk_is_valid_at,
    is_valid_at,
)
from src.core.verification.facts import (
    chunk_ids_with_only_rejected_support,
    verification_scope,
    verified_rank_boost,
)

_QUERY_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "with",
    }
)


_RECALL_STOPWORDS = _QUERY_STOPWORDS | {
    "we", "our", "my", "me", "it", "about", "know", "have", "versus", "vs",
}
_CLOSE_RECALL_DISTANCE = 0.12
# Validated on a controlled distance proxy, not a cross-provider score guarantee.
# The expanded tier requires independent evidence from the text.
_SUPPORTED_RECALL_DISTANCE = 0.16
_RECALL_ALIASES = {
    "cost": "price", "costs": "price", "priced": "price", "pricing": "price",
    "salary": "payroll", "salaries": "payroll", "payroll": "payroll",
}
_SPELLING = {
    "licence": "license", "licences": "licenses",
    "colour": "color", "colours": "colors",
    "organisation": "organization", "organisations": "organizations",
    "organise": "organize", "organised": "organized", "organising": "organizing",
    "authorise": "authorize", "authorised": "authorized", "authorising": "authorizing",
    "recognise": "recognize", "recognised": "recognized", "recognising": "recognizing",
    "favour": "favor", "favours": "favors", "favourite": "favorite",
    "centre": "center", "centres": "centers",
    "defence": "defense", "catalogue": "catalog", "catalogues": "catalogs",
    "honour": "honor", "labour": "labor", "behaviour": "behavior",
    "neighbour": "neighbor", "neighbours": "neighbors",
}
_LICENSE_FAMILY = frozenset({
    "licence", "license", "licensed", "licensing",
    "relicence", "relicense", "relicensed", "relicensing",
})
_FACET_COMMA = re.compile(r",\s+(?:and\s+)?(?!\d)")
_FACET_AND = re.compile(r"\s+and\s+", re.I)
_FACET_VERSUS = re.compile(r"\s+(?:versus|vs\.?)\s+", re.I)
_FACET_QUESTION = re.compile(
    r"(?<=\S)\s+(?=(?:what|when|where|who|whom|which|how|why)\b)",
    re.I,
)
_QUALIFIER_NOUN = (
    r"series|type|phase|plan|tier|version|part|stage|round|class|"
    r"grade|level|option|group|section|appendix|volume|chapter|model"
)
_QUALIFIER_PAIR = re.compile(
    rf"\b({_QUALIFIER_NOUN})\s+([a-z]|\d{{1,3}})\b",
    re.I,
)
_PRESEED_STAGE = re.compile(r"\bpre[-\s]?seed(?:ed)?\b", re.I)
_SERIES_LETTER = re.compile(r"\bseries\s+([a-z])\b", re.I)
_SEED_STAGE = re.compile(
    r"(?<![\w-])seed\s+(?:round|funding|valuation|investment|raise)s?\b|"
    r"\b(?:round|funding|valuation|investment|raise)s?\b(?:\W+\w+){0,3}\W+(?<![\w-])seed\b",
    re.I,
)
_CANONICAL_QUALIFIER = {"serie": "series"}
_HYPHEN = re.compile(r"[-–—]")
_MAX_RECALL_FACETS = 4
_RECALL_LOOKUP_ANCHORS = 8


def _stem_recall(token: str) -> str:
    if len(token) > 5 and token.endswith("ly"):
        stem = token[:-2]
        if len(stem) >= 4:
            token = stem
    suffix = ""
    if len(token) > 5 and token.endswith("ing"):
        suffix = "ing"
    elif len(token) > 4 and token.endswith("ed"):
        suffix = "ed"
    if not suffix:
        return token
    stem = token[: -len(suffix)]
    if len(stem) < 4:
        return token
    if stem.endswith(("c", "s", "z", "v")):
        stem += "e"
    elif stem[-1] == stem[-2] and stem[-1] not in "aeiou":
        stem = stem[:-1]
    return stem


def _recall_token(token: str) -> str:
    token = _SPELLING.get(token, token)
    if token in _RECALL_ALIASES:
        return _RECALL_ALIASES[token]
    if token in _LICENSE_FAMILY:
        return "license"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
        token = _SPELLING.get(token, token)
        if token in _RECALL_ALIASES:
            return _RECALL_ALIASES[token]
        if token in _LICENSE_FAMILY:
            return "license"
    stemmed = _stem_recall(token)
    stemmed = _SPELLING.get(stemmed, stemmed)
    if stemmed in _LICENSE_FAMILY:
        return "license"
    return _RECALL_ALIASES.get(stemmed, stemmed)


def split_recall_facets(query: str) -> list[str]:
    text = " ".join((query or "").split())
    if not text:
        return []
    parts = [text]
    for pattern in (_FACET_COMMA, _FACET_AND, _FACET_VERSUS, _FACET_QUESTION):
        nxt: list[str] = []
        for part in parts:
            nxt.extend(
                piece.strip(" ?!.")
                for piece in pattern.split(part)
                if piece.strip(" ?!.")
            )
        parts = nxt or parts
    facets: list[str] = []
    seen: set[str] = set()
    for part in parts:
        key = part.casefold()
        if key in seen or not _anchors(lexical_query(part)):
            continue
        seen.add(key)
        facets.append(part)
        if len(facets) >= _MAX_RECALL_FACETS:
            break
    return facets if len(facets) > 1 else [text]


def _lookup_terms(text: str) -> list[str]:
    terms = [
        term
        for term in _anchors(lexical_query(text))
        if "-" not in term and len(term) > 1
    ]
    return sorted(terms, key=lambda term: (-len(term), term))


def _recall_lookup_anchors(query: str) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for facet in split_recall_facets(query):
        for term in _lookup_terms(facet):
            if term in seen:
                continue
            seen.add(term)
            ordered.append(term)
            if len(ordered) >= _RECALL_LOOKUP_ANCHORS:
                return ordered
    return ordered or _lookup_terms(query)[:3]


def _record_recall_partial(stage: str, brain_id: str, exc: Exception) -> None:
    from src.services.api.controllers import retrieve as retrieve_mod

    if retrieve_mod._health() is not None:
        retrieve_mod._note_degraded(stage, brain_id, exc)


def _lexical_tokens(text: str) -> list[str]:
    split_tokens = re.findall(r"[^\W_]+", text)
    joined = re.findall(r"[^\W_]+", _HYPHEN.sub("", text))
    return list(dict.fromkeys([*split_tokens, *joined]))


def query_terms(text: str, *, recall: bool = False) -> list[str]:
    stopwords = _RECALL_STOPWORDS if recall else _QUERY_STOPWORDS
    if recall:
        text = lexical_query(text)
    terms: list[str] = []
    seen: set[str] = set()
    tokens = (
        _lexical_tokens(text.casefold())
        if recall
        else list(dict.fromkeys(re.findall(r"[^\W_]+", text.casefold())))
    )
    for token in tokens:
        if len(token) < 2 and not token.isdecimal():
            continue
        variants = [token, _recall_token(token)] if recall else [token]
        if not recall and len(token) > 3 and token.endswith("s"):
            variants.append(token[:-1])
        for item in variants:
            if item in stopwords or item in seen:
                continue
            seen.add(item)
            terms.append(item)
    return terms


def _search_rows(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "results"):
        return list(value.results or [])
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _properties_map(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        nested = value.get("properties")
        if isinstance(nested, dict):
            merged = dict(nested)
            merged.update({k: v for k, v in value.items() if k != "properties"})
            return merged
        return dict(value)
    props = getattr(value, "properties", None)
    return dict(props) if isinstance(props, dict) else {}


def _row_from_triple(triple: Any) -> dict[str, Any]:
    subject = getattr(triple, "subject", None)
    predicate = getattr(triple, "predicate", None)
    obj = getattr(triple, "object", None)
    if isinstance(triple, (list, tuple)) and len(triple) >= 3:
        subject, predicate, obj = triple[0], triple[1], triple[2]
    props = _properties_map(predicate)
    fact_id = str(
        getattr(predicate, "uuid", None)
        or props.get("uuid")
        or ""
    )
    props.setdefault("uuid", fact_id)
    return {
        "kind": "relationship",
        "uuid": fact_id,
        "name": str(getattr(predicate, "name", None) or props.get("name") or ""),
        "description": str(
            getattr(predicate, "description", None) or props.get("description") or ""
        ),
        "properties": props,
        "subject_uuid": str(getattr(subject, "uuid", None) or ""),
        "subject_name": str(getattr(subject, "name", None) or props.get("subject_name") or ""),
        "subject_labels": list(getattr(subject, "labels", None) or []),
        "object_uuid": str(getattr(obj, "uuid", None) or ""),
        "object_name": str(getattr(obj, "name", None) or props.get("object_name") or ""),
        "object_labels": list(getattr(obj, "labels", None) or []),
        "labels": [],
    }


def fact_in_window(fact: IntentFact, as_of: datetime | None) -> bool:
    fields = {
        VALID_FROM: fact.valid_at,
        VALID_TO: fact.invalid_at,
        "invalid_at": fact.invalid_at,
        SUPERSEDED_BY: fact.superseded_by,
    }
    return is_valid_at(fields, as_of, deprecated=False)


def _open_conflicts(data: Any, brain_id: str, fact_ids: list[str]) -> dict[str, list[str]]:
    getter = getattr(data, "get_open_conflicts_for_facts", None)
    if not callable(getter) or not fact_ids:
        return {}
    try:
        from src.core.saving.conflicts import open_conflicts_by_fact_ids

        mapping = open_conflicts_by_fact_ids(data, brain_id, fact_ids)
    except Exception:
        return {}
    out: dict[str, list[str]] = {}
    for fact_id, conflicts in mapping.items():
        others: list[str] = []
        for conflict in conflicts:
            for side in getattr(conflict, "sides", []) or []:
                other = getattr(side, "fact_id", None)
                if other and other != fact_id:
                    others.append(str(other))
        if others:
            out[fact_id] = list(dict.fromkeys(others))
    return out


def _annotate_conflicts(facts: list[IntentFact], data: Any, brain_id: str) -> None:
    if data is None:
        return
    contradicted = _open_conflicts(data, brain_id, [fact.fact_id for fact in facts if fact.fact_id])
    for fact in facts:
        extra = contradicted.get(fact.fact_id) or []
        if extra:
            fact.contradicted_by = list(dict.fromkeys([*fact.contradicted_by, *extra]))


def relevance_score(query: str, fact: IntentFact) -> float:
    blob = " ".join((fact.text, fact.subject, fact.object, fact.predicate, fact.natural_id()))
    score = lexical_score(query, blob)
    if query and query.lower() in (fact.text or "").lower():
        score = max(score, 1.0)
    return score


def rank_key(fact: IntentFact, query: str, distances: dict[str, float] | None = None) -> tuple:
    score = relevance_score(query, fact)
    boost = verified_rank_boost() if fact.status == "verified" else 0.0
    current = 0 if fact.status in {"verified", "unverified"} else 1
    distance = (distances or {}).get(fact.fact_id, 1.0)
    return (distance, -(score + boost), current, fact.fact_id)


def _prepared_recall_text(text: str) -> str:
    text = without_as_of(text)
    return re.sub(r"(\w)[’']s\b", r"\1", text)


def _qualifier_values(text: str) -> set[str]:
    return {
        match.group(2).casefold()
        for match in _QUALIFIER_PAIR.finditer(text)
        if match.group(2).isalpha()
    }


def _qualifier_compounds(text: str) -> set[str]:
    compounds: set[str] = set()
    for match in _QUALIFIER_PAIR.finditer(text):
        value = match.group(2).casefold()
        if not value.isalpha():
            continue
        noun = _CANONICAL_QUALIFIER.get(
            _recall_token(match.group(1).casefold()),
            match.group(1).casefold(),
        )
        compounds.add(f"{noun}-{value}")
    return compounds


def qualifier_slots(text: str) -> dict[str, set[str]]:
    prepared = _prepared_recall_text(text)
    slots: dict[str, set[str]] = {}
    for match in _QUALIFIER_PAIR.finditer(prepared):
        noun = _CANONICAL_QUALIFIER.get(
            _recall_token(match.group(1).casefold()),
            match.group(1).casefold(),
        )
        slots.setdefault(f"qualifier:{noun}", set()).add(match.group(2).casefold())
    stages: set[str] = set()
    if _PRESEED_STAGE.search(prepared):
        stages.add("pre-seed")
    for match in _SERIES_LETTER.finditer(prepared):
        stages.add(f"series-{match.group(1).casefold()}")
    if "pre-seed" not in stages and _SEED_STAGE.search(prepared):
        stages.add("seed")
    if stages:
        slots["stage:round"] = stages
    return slots


def _anchors(text: str) -> set[str]:
    prepared = _prepared_recall_text(text)
    letters = _qualifier_values(prepared)
    stripped = NUMBER.sub(" ", prepared)
    terms = {
        _recall_token(token)
        for token in _lexical_tokens(stripped)
        if (len(token) > 1 or token in letters)
        and (token not in _RECALL_STOPWORDS or token in letters)
    }
    terms.update(letters)
    terms.update(_qualifier_compounds(prepared))
    return terms


def _keyword_queries(query: str, *, recall: bool = False) -> list[str]:
    terms = query_terms(query, recall=recall)
    ordered = [query.strip()] if query.strip() else []
    if recall:
        for facet in split_recall_facets(query):
            if facet.casefold() not in {item.casefold() for item in ordered}:
                ordered.append(facet)
    for term in terms:
        if term not in {item.lower() for item in ordered}:
            ordered.append(term)
    return ordered[:16] if recall else ordered[:8]


def _keyword_graph_hits(
    graph: Any,
    brain_id: str,
    query: str,
    *,
    as_of: datetime | None,
    recall: bool = False,
) -> tuple[list[dict[str, Any]], list[str], dict[str, float]]:
    rows: dict[str, dict[str, Any]] = {}
    seeds: list[str] = []
    distances: dict[str, float] = {}
    search_rel = getattr(graph, "search_relationships", None)
    search_ent = getattr(graph, "search_entities", None)
    search_bm25 = getattr(graph, "search_nodes_bm25", None)
    for text in _keyword_queries(query, recall=recall):
        if callable(search_rel):
            try:
                found = search_rel(
                    brain_id=brain_id,
                    limit=40,
                    skip=0,
                    query_text=text,
                )
            except TypeError:
                try:
                    found = search_rel(brain_id, 40, 0, None, None, None, text)
                except Exception as exc:
                    _record_recall_partial("recall.backend", brain_id, exc)
                    found = []
            except Exception as exc:
                _record_recall_partial("recall.backend", brain_id, exc)
                found = []
            for item in _search_rows(found):
                row = _row_from_triple(item) if not isinstance(item, dict) else item
                fact_id = str(row.get("uuid") or "")
                if not fact_id:
                    continue
                rows[fact_id] = row
                distances.setdefault(fact_id, 0.35)
                subject_uuid = str(row.get("subject_uuid") or "")
                object_uuid = str(row.get("object_uuid") or "")
                if subject_uuid:
                    seeds.append(subject_uuid)
                if object_uuid:
                    seeds.append(object_uuid)
        if callable(search_ent):
            try:
                found = search_ent(brain_id=brain_id, limit=20, skip=0, query_text=text)
            except TypeError:
                try:
                    found = search_ent(brain_id, 20, 0, None, text)
                except Exception as exc:
                    _record_recall_partial("recall.backend", brain_id, exc)
                    found = []
            except Exception as exc:
                _record_recall_partial("recall.backend", brain_id, exc)
                found = []
            for node in _search_rows(found):
                uid = str(getattr(node, "uuid", None) or (node.get("uuid") if isinstance(node, dict) else "") or "")
                if uid:
                    seeds.append(uid)
        if callable(search_bm25) and text:
            try:
                hits = search_bm25(text, brain_id, limit=20) or []
            except Exception as exc:
                _record_recall_partial("recall.backend", brain_id, exc)
                hits = []
            for hit in hits:
                uid = str(getattr(hit, "uuid", None) or (hit.get("uuid") if isinstance(hit, dict) else "") or "")
                if uid:
                    seeds.append(uid)
    return list(rows.values()), list(dict.fromkeys(seeds)), distances


def _vector_graph_hits(
    query: str,
    brain_id: str,
    graph: Any,
    *,
    as_of: datetime | None,
) -> tuple[list[str], dict[str, float]]:
    seeds: list[str] = []
    distances: dict[str, float] = {}
    try:
        from src.services.api.controllers import retrieve as retrieve_mod

        hits = retrieve_mod._seed_nodes_for_text(query, brain_id)
    except Exception as exc:
        _record_recall_partial("recall.backend", brain_id, exc)
        return [], {}
    as_of_stamp = None
    if as_of is not None:
        from src.core.saving.validity import format_instant

        as_of_stamp = format_instant(as_of)
    for uuid, distance, _name in hits or []:
        if not uuid:
            continue
        seeds.append(str(uuid))
        prev = distances.get(str(uuid))
        dist = float(distance) if distance is not None else 1.0
        if prev is None or dist < prev:
            distances[str(uuid)] = dist
    expander = getattr(graph, "get_event_centric_neighbors", None)
    if callable(expander) and seeds:
        try:
            triples = expander(seeds, brain_id=brain_id, as_of=as_of_stamp)
        except TypeError:
            try:
                triples = expander(seeds, brain_id)
            except Exception as exc:
                _record_recall_partial("recall.backend", brain_id, exc)
                triples = []
        except Exception as exc:
            _record_recall_partial("recall.backend", brain_id, exc)
            triples = []
        for triple in triples or []:
            if isinstance(triple, (list, tuple)) and len(triple) >= 5:
                predicates = (triple[1], triple[3])
            else:
                predicates = (getattr(triple, "predicate", None),)
            for predicate in predicates:
                fact_id = str(getattr(predicate, "uuid", None) or "")
                if fact_id:
                    node_ids = [
                        str(getattr(item, "uuid", None) or "")
                        for item in (
                            triple[0] if isinstance(triple, (list, tuple)) else None,
                            triple[2] if isinstance(triple, (list, tuple)) and len(triple) > 2 else None,
                            triple[4] if isinstance(triple, (list, tuple)) and len(triple) > 4 else None,
                        )
                        if item is not None
                    ]
                    seed_distances = [distances[uid] for uid in node_ids if uid in distances]
                    distances.setdefault(
                        fact_id,
                        min(seed_distances) if seed_distances else 0.5,
                    )
    return list(dict.fromkeys(seeds)), distances


def _expand_neighbors(
    graph: Any,
    brain_id: str,
    seeds: Iterable[str],
) -> list[dict[str, Any]]:
    getter = getattr(graph, "get_neighbors", None)
    if not callable(getter):
        return []
    seed_list = [item for item in dict.fromkeys(seeds) if item]
    if not seed_list:
        return []
    try:
        neighbors = getter(seed_list, brain_id=brain_id)
    except TypeError:
        try:
            neighbors = getter(seed_list, brain_id)
        except Exception as exc:
            _record_recall_partial("recall.backend", brain_id, exc)
            return []
    except Exception as exc:
        _record_recall_partial("recall.backend", brain_id, exc)
        return []
    rows: list[dict[str, Any]] = []
    for subject_uuid, pairs in (neighbors or {}).items():
        for predicate, neighbor in pairs or []:
            direction = (getattr(predicate, "direction", None) or "").strip().lower()
            if direction == "in":
                continue
            props = _properties_map(predicate)
            fact_id = str(getattr(predicate, "uuid", None) or props.get("uuid") or "")
            if not fact_id:
                continue
            props.setdefault("uuid", fact_id)
            rows.append(
                {
                    "kind": "relationship",
                    "uuid": fact_id,
                    "name": str(getattr(predicate, "name", None) or ""),
                    "description": str(getattr(predicate, "description", None) or ""),
                    "properties": props,
                    "subject_uuid": str(subject_uuid),
                    "subject_name": str(props.get("subject_name") or ""),
                    "subject_labels": [],
                    "object_uuid": str(getattr(neighbor, "uuid", None) or ""),
                    "object_name": str(
                        getattr(neighbor, "name", None) or props.get("object_name") or ""
                    ),
                    "object_labels": list(getattr(neighbor, "labels", None) or []),
                    "labels": [],
                }
            )
    return rows


def _hydrate_rows(graph: Any, brain_id: str, rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        fact_id = str(row.get("uuid") or "")
        if fact_id:
            unique.setdefault(fact_id, row)
    if not unique:
        return []
    batch_getter = getattr(graph, "get_fact_records", None)
    if callable(batch_getter):
        try:
            records = batch_getter(list(unique), brain_id)
        except Exception as exc:  # noqa: BLE001 - report backend-specific failures as degraded
            _record_recall_partial("recall.backend", brain_id, exc)
            return list(unique.values())
        if isinstance(records, dict):
            return [records.get(fact_id) or row for fact_id, row in unique.items()]

    hydrated: list[dict[str, Any]] = []
    getter = getattr(graph, "get_fact_record", None)
    for fact_id, row in unique.items():
        full = None
        if callable(getter):
            try:
                full = getter(fact_id, brain_id)
            except Exception as exc:
                _record_recall_partial("recall.backend", brain_id, exc)
        hydrated.append(full or row)
    return hydrated


def _passage_facts(
    data: Any,
    graph: Any,
    brain_id: str,
    query: str,
    *,
    include_rejected: bool,
    as_of: datetime | None,
    dense_fact_distances: dict[str, float] | None = None,
) -> list[IntentFact]:
    # A vector index supplies candidates, never authoritative text or validity.
    # Hydrate using the resolved brain, including candidates the exact-string
    # lookup misses when a question paraphrases the source.
    chunks_by_id: dict[str, Any] = {}
    getter = getattr(data, "get_text_chunks", None)
    if callable(getter):
        # Both ILIKE and regex-backed adapters accept these literals. Search
        # individual anchors: a full question almost never occurs verbatim.
        # Cap lookups and candidates even on an installation without embeddings.
        recall_lookup = dense_fact_distances is not None
        anchors = (
            _recall_lookup_anchors(query)
            if recall_lookup
            else sorted(query_terms(query), key=lambda t: (-len(t), t))[:3]
        )
        for anchor in anchors:
            chunks, _ = getter(brain_id=brain_id, limit=25, skip=0, query_text=anchor)
            chunks_by_id.update({str(c.id): c for c in chunks})
    # Use the configured retrieval pipeline for dense/BM25; don't call a
    # Postgres-only index separately on installations where it's disabled.
    dense_by_chunk: dict[str, float] = {}
    try:
        from src.services.api.controllers import retrieve as retrieve_mod

        hits = retrieve_mod._retrieve_passages(
            query, brain_id, limit=40,
            **({"dense_distances_out": dense_by_chunk} if dense_fact_distances is not None else {}),
        )
    except Exception as exc:
        _record_recall_partial("recall.passages", brain_id, exc)
        # Keep the independent, brain-scoped lexical channel if dense lookup fails.
        hits = []
    missing = list(dict.fromkeys(str(cid) for cid, _, _ in hits if str(cid) not in chunks_by_id))
    fetch = getattr(data, "get_text_chunks_by_ids", None)
    if missing and callable(fetch):
        chunks, _ = fetch(missing, False, brain_id)
        wanted = set(missing)
        chunks_by_id.update({str(c.id): c for c in chunks if str(c.id) in wanted})

    rejected = set()
    lookup = getattr(graph, "nodes_and_edges_citing", None)
    if chunks_by_id and not include_rejected and callable(lookup):
        support = lookup(brain_id, list(chunks_by_id), [])
        if isinstance(support, (tuple, list)) and len(support) >= 2:
            rejected = chunk_ids_with_only_rejected_support(support[0], support[1])
    facts = []
    for cid, chunk in chunks_by_id.items():
        if cid in rejected or not chunk_is_valid_at(chunk, as_of):
            continue
        fact = intent_fact_from_chunk(chunk, as_of=as_of)
        if fact.status != "rejected" or include_rejected:
            facts.append(fact)
            distance = dense_by_chunk.get(cid)
            if dense_fact_distances is not None and distance is not None:
                dense_fact_distances[fact.fact_id] = min(
                    distance, dense_fact_distances.get(fact.fact_id, math.inf)
                )
    return facts


def _merge_facts(*groups: Iterable[IntentFact]) -> list[IntentFact]:
    merged: dict[str, IntentFact] = {}
    for group in groups:
        for fact in group:
            key = fact.fact_id or f"{fact.kind}:{fact.natural_id()}"
            previous = merged.get(key)
            if previous is None or (previous.kind == "passage" and fact.kind != "passage"):
                merged[key] = fact
    return list(merged.values())


def _score_recall_candidate(
    query: str,
    fact: IntentFact,
    *,
    distances: dict[str, float],
    passage_distances: dict[str, float] | None,
    graph_dense: dict[str, float],
) -> tuple[tuple[int, float, float, str], float] | None:
    query_content = strip_template(query)
    terms = _anchors(lexical_query(query))
    hard_numbers, soft_numbers = number_anchors(query_content)
    min_overlap = min(len(terms), 2) if query_content != query.casefold() else 1
    blob = f"{fact.text} {fact.subject} {fact.predicate} {fact.object}"
    fact_hard, fact_soft = number_anchors(blob)
    numeric_state = constraint_state(hard_numbers, fact_hard)
    if numeric_state == "conflict":
        return None
    if constraint_state(qualifier_slots(query), qualifier_slots(blob)) == "conflict":
        return None
    evidence_numbers = fact_soft.union(*fact_hard.values())
    fact_terms = _anchors(blob)
    if "price" in terms and "price" not in fact_terms and not any(
        slot.startswith("currency:") or slot == "attribute:price" for slot in fact_hard
    ):
        return None
    if "license" in terms and "license" not in fact_terms:
        return None
    aligned = terms & fact_terms
    overlap = len(aligned)
    coverage = overlap / max(len(terms), 1)
    lexical_match = coverage >= 0.45 and overlap >= min_overlap
    distance = distances.get(fact.fact_id, math.inf)
    if fact.kind == "passage":
        distance = (passage_distances or {}).get(fact.fact_id, math.inf)
        if math.isfinite(distance):
            distances[fact.fact_id] = distance
        dense_distance = distance
    else:
        dense_distance = graph_dense.get(fact.fact_id, math.inf)
    supported = overlap >= 2 or bool(aligned & {"price", "payroll"})
    close = dense_distance <= _CLOSE_RECALL_DISTANCE or (
        dense_distance <= _SUPPORTED_RECALL_DISTANCE and supported
    )
    if not lexical_match and not close:
        return None
    tier = 0 if lexical_match else 1
    verification = verified_rank_boost() if fact.status == "verified" else 0.0
    numeric_boost = 0.05 * len(soft_numbers & evidence_numbers) / max(len(soft_numbers), 1)
    if numeric_state == "match":
        numeric_boost += 0.05
    rank = (tier, -(coverage + verification + numeric_boost), distance, fact.fact_id)
    return rank, coverage


def _rank_recall_facts(
    query: str,
    filtered: list[IntentFact],
    *,
    distances: dict[str, float],
    passage_distances: dict[str, float] | None,
    rows: list[dict[str, Any]],
    vector_distances: dict[str, float],
) -> list[IntentFact]:
    graph_dense = {
        str(row.get("uuid")): min(
            vector_distances.get(str(row.get(key)), math.inf)
            for key in ("uuid", "subject_uuid", "object_uuid")
        )
        for row in rows
    }
    facets = split_recall_facets(query)
    scored: dict[str, tuple[tuple[int, float, float, str], IntentFact]] = {}
    facet_hits: list[list[IntentFact]] = [[] for _ in facets]
    for fact in filtered:
        best: tuple[tuple[int, float, float, str], IntentFact] | None = None
        for index, facet in enumerate(facets):
            hit = _score_recall_candidate(
                facet,
                fact,
                distances=distances,
                passage_distances=passage_distances,
                graph_dense=graph_dense,
            )
            if hit is None:
                continue
            rank, _coverage = hit
            facet_hits[index].append(fact)
            if best is None:
                best = (rank, fact)
            elif rank < best[0]:
                best = (rank, fact)
        if best is not None:
            previous = scored.get(fact.fact_id)
            if previous is None or best[0] < previous[0]:
                scored[fact.fact_id] = best
    fallback_rank = (9, 0.0, math.inf, "")
    for hits in facet_hits:
        hits.sort(
            key=lambda item: scored.get(
                item.fact_id, (fallback_rank, item)
            )[0]
        )
    ranked = [fact for _, fact in sorted(scored.values(), key=lambda item: item[0])]
    if len(facets) <= 1:
        return ranked
    return _round_robin_facets(facet_hits, ranked)


def _round_robin_facets(
    facet_hits: list[list[IntentFact]], ranked: list[IntentFact]
) -> list[IntentFact]:
    fused: list[IntentFact] = []
    seen: set[str] = set()
    depth = 0
    while True:
        progressed = False
        for hits in facet_hits:
            if depth >= len(hits):
                continue
            progressed = True
            fact = hits[depth]
            if fact.fact_id in seen:
                continue
            seen.add(fact.fact_id)
            fused.append(fact)
        if not progressed:
            break
        depth += 1
    fused.extend(fact for fact in ranked if fact.fact_id not in seen)
    return fused


def collect_intent_facts(
    *,
    query: str,
    brain_id: str,
    graph: Any,
    data: Any | None = None,
    as_of: datetime | None = None,
    include_rejected: bool = False,
    recall: bool = False,
) -> tuple[list[IntentFact], dict[str, float]]:
    """Hybrid recall/check retrieval: keyword + vector + neighbor expand as available."""
    passage_distances: dict[str, float] | None = {} if recall else None
    scope = getattr(graph, "read_scope", None)
    graph_scope = scope(brain_id) if recall and callable(scope) else nullcontext()
    with graph_scope, verification_scope(include_rejected=True):
        keyword_rows, keyword_seeds, keyword_distances = _keyword_graph_hits(
            graph, brain_id, query, as_of=as_of, recall=recall
        )
        vector_seeds, vector_distances = _vector_graph_hits(
            query, brain_id, graph, as_of=as_of
        )
        neighbor_rows = _expand_neighbors(
            graph, brain_id, [*keyword_seeds, *vector_seeds]
        )
        rows = _hydrate_rows(graph, brain_id, [*keyword_rows, *neighbor_rows])
        seed_distances = {**{uid: 0.35 for uid in keyword_seeds}, **vector_distances}
        for row in rows:
            fact_id = str(row.get("uuid") or "")
            subject_uuid = str(row.get("subject_uuid") or "")
            object_uuid = str(row.get("object_uuid") or "")
            for uid in (subject_uuid, object_uuid, fact_id):
                if uid and uid in seed_distances:
                    keyword_distances.setdefault(fact_id, seed_distances[uid])
        graph_facts = [
            intent_fact_from_row(row, as_of=as_of)
            for row in rows
            if row
        ]
        passages = _passage_facts(
            data,
            graph,
            brain_id,
            query,
            include_rejected=include_rejected,
            as_of=as_of,
            dense_fact_distances=passage_distances,
        ) if data is not None else []
    merged = _merge_facts(graph_facts, passages)
    rejected_ids = {fact.fact_id for fact in [*graph_facts, *passages] if fact.status == "rejected"}
    filtered = [
        fact
        for fact in merged
        if (fact.fact_id not in rejected_ids or include_rejected)
        and (fact.status != "rejected" or include_rejected)
        and fact_in_window(fact, as_of)
    ]
    _annotate_conflicts(filtered, data, brain_id)
    distances = dict(keyword_distances)
    distances.update({f.fact_id: vector_distances[f.fact_id] for f in filtered if f.fact_id in vector_distances})
    if recall:
        return _rank_recall_facts(
            query,
            filtered,
            distances=distances,
            passage_distances=passage_distances,
            rows=rows,
            vector_distances=vector_distances,
        ), distances
    relevant = [
        fact
        for fact in filtered
        if relevance_score(query, fact) > 0 or fact.fact_id in distances
    ]
    relevant.sort(key=lambda fact: rank_key(fact, query, distances))
    return relevant, distances
