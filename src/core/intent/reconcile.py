from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

from src.constants.embeddings import Vector
from src.core.intent.compare import Statement, compare, normalized_text, tokens
from src.core.intent.index import INDEX_PENDING, FactIndex
from src.core.intent.lock import WriteLockBusy, brain_save_lock
from src.core.intent.models import FactInput, IntentFact, SaveFactResult, SaveResult
from src.core.intent.parse import ParsedFact, parse_fact_text, parse_fact_text_regex
from src.core.intent.retrieve import _expand_neighbors, _hydrate_rows, _keyword_graph_hits
from src.core.intent.service import remember_fact, store_index, subject_uuid_for
from src.core.intent.status import intent_fact_from_row
from src.core.saving.validity import parse_instant
from src.core.verification.facts import verification_scope

logger = logging.getLogger("brainapi.intent.save")

_CURRENT = {"verified", "unverified"}
_MAX_RELATED = 5
_PARSE_WORKERS = 5

_REASON_TEXT = {
    "previously_rejected": "This was rejected before, so it was not saved again.",
    "verified_conflict": "This conflicts with a verified fact, which only a person can replace.",
    "similar": "Similar or conflicting facts already exist. Nothing was saved.",
}


@dataclass
class _Candidate:
    fact: IntentFact
    row: dict[str, Any]
    relation: str


@dataclass
class _Prepared:
    entry: FactInput
    parsed: ParsedFact
    vector: Vector | None


def _parse(text: str) -> ParsedFact:
    parsed = parse_fact_text(text)
    if parsed.predicate != "STATES" and not tokens(parsed.subject) <= tokens(text):
        return parse_fact_text_regex(text)
    return parsed


def _prepare(entries: list[FactInput], index: FactIndex | None) -> list[_Prepared]:
    def run(entry: FactInput) -> _Prepared:
        parsed = _parse(entry.text)
        vector = index.embed(entry.text) if index is not None else None
        if index is not None and vector is not None:
            index.embed(parsed.subject)
            index.embed(parsed.object)
        return _Prepared(entry=entry, parsed=parsed, vector=vector)

    if len(entries) == 1:
        return [run(entries[0])]
    with ThreadPoolExecutor(max_workers=_PARSE_WORKERS) as pool:
        return list(pool.map(run, entries))


def _candidate_rows(
    graph: Any,
    brain_id: str,
    item: _Prepared,
    index: FactIndex | None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    distances = index.nearest(item.vector, brain_id) if index is not None else {}
    rows, seeds, _scores = _keyword_graph_hits(graph, brain_id, item.entry.text, as_of=None)
    seeds = [
        subject_uuid_for(graph, item.parsed, brain_id),
        *seeds,
    ]
    neighbors = _expand_neighbors(graph, brain_id, seeds)
    nearest = [{"uuid": fact_id} for fact_id in distances]
    hydrated = _hydrate_rows(graph, brain_id, [*rows, *neighbors, *nearest])
    return [row for row in hydrated if row.get("name") or row.get("properties")], distances


def _source_key(value: str | None) -> str:
    return (value or "").strip()


def _starts_before(entry: FactInput, fact: IntentFact) -> bool:
    incoming = parse_instant(entry.valid_from) if entry.valid_from else None
    existing = parse_instant(fact.valid_at) if fact.valid_at else None
    return bool(incoming and existing and incoming < existing)


def _relation(item: _Prepared, fact: IntentFact, distance: float | None) -> str:
    new, old = Statement.from_parsed(item.parsed), Statement.from_fact(fact)
    relation = compare(new, old, distance)
    key = _source_key(item.entry.source_key)
    if relation != "same" and key and key == _source_key(fact.source.source_key):
        return "replace" if new.subject_words == old.subject_words else "related"
    return relation


def _candidates(
    graph: Any, brain_id: str, item: _Prepared, index: FactIndex | None
) -> tuple[list[_Candidate], set[str]]:
    with verification_scope(include_rejected=True):
        rows, distances = _candidate_rows(graph, brain_id, item, index)
    found: list[_Candidate] = []
    current_ids: set[str] = set()
    for row in rows:
        if (row.get("kind") or "relationship") != "relationship":
            continue
        fact = intent_fact_from_row(row)
        if fact.status == "superseded" or not fact.fact_id:
            continue
        if fact.status in _CURRENT:
            current_ids.add(fact.fact_id)
        relation = _relation(item, fact, distances.get(fact.fact_id))
        if relation == "none" or (fact.status == "rejected" and relation != "same"):
            continue
        found.append(_Candidate(fact=fact, row=row, relation=relation))
    return found, current_ids


def _decision(reason: str, found: list[_Candidate]) -> SaveFactResult:
    ordered = sorted(
        found, key=lambda item: (item.fact.status != "verified", item.relation != "replace")
    )
    return SaveFactResult(
        outcome="needs_decision",
        reason=reason,
        text=_REASON_TEXT[reason],
        related=[item.fact for item in ordered[:_MAX_RELATED]],
    )


def _known(
    graph: Any, brain_id: str, match: _Candidate, index: FactIndex | None
) -> SaveFactResult:
    indexed: bool | None = None
    if index is not None:
        pending = (match.row.get("properties") or {}).get(INDEX_PENDING)
        indexed = store_index(graph, index, match.row, brain_id) if pending else True
    return SaveFactResult(
        outcome="already_known",
        text="Already in this brain. Nothing was saved.",
        fact=match.fact,
        indexed=indexed,
    )


def _save_one(
    item: _Prepared,
    *,
    brain_id: str,
    token: str | None,
    writer: str | None,
    graph: Any,
    data: Any | None,
    index: FactIndex | None,
) -> SaveFactResult:
    found, current_ids = _candidates(graph, brain_id, item, index)
    same = [match for match in found if match.relation == "same"]
    current = [match for match in same if match.fact.status in _CURRENT]
    if current:
        exact = [
            match
            for match in current
            if normalized_text(match.fact.text) == normalized_text(item.entry.text)
        ]
        return _known(graph, brain_id, (exact or current)[0], index)
    if same:
        return _decision("previously_rejected", same)

    separate = set(item.entry.separate_from)
    open_matches = [match for match in found if match.fact.fact_id not in separate]
    history = [
        match
        for match in open_matches
        if match.relation == "replace" and _starts_before(item.entry, match.fact)
    ]
    history_ids = {match.fact.fact_id for match in history}
    unresolved = [match for match in open_matches if match.fact.fact_id not in history_ids]
    replace = [match for match in unresolved if match.relation == "replace"]
    if any(match.fact.status == "verified" for match in replace):
        return _decision("verified_conflict", unresolved)
    if len(replace) != len(unresolved):
        return _decision("similar", unresolved)

    replaces = {match.fact.fact_id for match in replace}
    saved = remember_fact(
        fact=item.entry.text,
        parsed=item.parsed,
        source=item.entry.source,
        source_key=_source_key(item.entry.source_key) or None,
        valid_from=item.entry.valid_from or None,
        brain_id=brain_id,
        token=token,
        writer=writer,
        graph=graph,
        data=data,
        index=index,
        vector=item.vector,
        replaces=sorted(replaces),
        keep_open=sorted(current_ids - replaces),
    )
    if not saved.created:
        return SaveFactResult(
            outcome="already_known", text=saved.text, fact=saved.fact, indexed=saved.indexed
        )
    note = "" if saved.indexed is not False else " It is not searchable by meaning yet."
    if saved.fact is not None and saved.fact.status == "superseded":
        return SaveFactResult(
            outcome="added",
            text=f"Saved as history. A newer value stays current.{note}",
            fact=saved.fact,
            indexed=saved.indexed,
        )
    return SaveFactResult(
        outcome="updated" if saved.superseded else "added",
        text=f"{'Replaced the previous value.' if saved.superseded else 'Saved as unverified.'}{note}",
        fact=saved.fact,
        previous=[
            match.fact for match in replace if match.fact.fact_id in set(saved.superseded)
        ],
        indexed=saved.indexed,
    )


def _check_entries(entries: list[FactInput]) -> None:
    from src.core.saving.validity import optional_instant

    keys = [_source_key(entry.source_key) for entry in entries if _source_key(entry.source_key)]
    if len(keys) != len(set(keys)):
        raise ValueError("each source_key must identify one fact; it was repeated in this request")
    for entry in entries:
        if not entry.text.strip():
            raise ValueError("fact text is required")
        if not entry.source.strip():
            raise ValueError("source is required (document name or URL)")
        if entry.valid_from:
            optional_instant(entry.valid_from, name="valid_from")


def save_facts(
    facts: list[FactInput],
    *,
    brain_id: str,
    token: str | None = None,
    writer: str | None = None,
    graph: Any,
    data: Any | None = None,
    index: FactIndex | None = None,
    lock: Callable[[str], Any] = brain_save_lock,
) -> SaveResult:
    _check_entries(facts)
    results: list[SaveFactResult] = []
    stored = 0
    for item in _prepare(facts, index):
        try:
            with lock(brain_id):
                result = _save_one(
                    item,
                    brain_id=brain_id,
                    token=token,
                    writer=writer,
                    graph=graph,
                    data=data,
                    index=index,
                )
        except WriteLockBusy:
            result = SaveFactResult(
                outcome="failed",
                reason="busy",
                text="Another save is still running. Send this fact again.",
            )
        except Exception:
            logger.exception("Saving a fact failed")
            result = SaveFactResult(
                outcome="failed",
                reason="save_failed",
                text="This fact could not be saved. Send it again.",
            )
        if result.outcome in {"added", "updated"}:
            stored += len(item.entry.text)
        results.append(result)
    return SaveResult(brain_id=brain_id, results=results, stored_chars=stored)
