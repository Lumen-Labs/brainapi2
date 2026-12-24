"""Rank small, contiguous source excerpts for the opt-in evidence search.

The database narrows the search by indexed lexemes. Rerank locally so a
definition near the end of a long chunk can beat boilerplate at its start.
No query or document data is cached across requests.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

_WORD = re.compile(r"[^\W_]+(?:\.\d+)*", re.UNICODE)
_STOP_WORDS = """
a an and are as at be been before between by can could did do does for from give
has have how i in into is it its may me of on one or please should so than that
the their there these this those to was were what when where which who why will
with would you your about according also any example describe explain different
difference differ distinguish compare mean means definition define term text
recommend doing say
"""
_STOP = frozenset(_STOP_WORDS.split())
_DEFINITION = re.compile(
    r"""^["'”’)*\s,:.-]{0,12}(?:means?\b|refers? to\b|is defined as\b|\([A-Z]{2,6}\)\s*[—–:-])""",
    re.IGNORECASE,
)
_HEADER = re.compile(r"^\s*\[Source:[^\]\n]{1,900}\]\s*", re.IGNORECASE)
_MAX_TERMS = 32
_WIDTH = 560
_SNIPPET = 2150


def search_terms(query: str) -> list[str]:
    """Distinct terms for a bounded, parameterized full-text search."""
    # In "how does X distinguish A from B?", X attributes the comparison.
    # Ranking the attribution first tends to return the author or title page.
    focus = re.split(
        r"\b(?:distinguish(?:es)?|differentiate(?:s)?|compare(?:s)?)\b",
        query,
        flags=re.IGNORECASE,
    )
    subject = focus[-1] if len(focus) > 1 and len(focus[-1].split()) >= 3 else query
    words = [
        w
        for w in _WORD.findall(subject.casefold())
        if len(w) <= 64 and (len(w) > 1 or w.isdigit())
    ]
    useful = [w for w in words if w not in _STOP]
    return list(dict.fromkeys(useful or words))[:_MAX_TERMS]


def _root(word: str) -> str:
    # Match common inflections without a model, keeping short names intact.
    if word.endswith("ization") and len(word) > 9:
        return word[:-5]
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    for suffix in ("ing", "ers", "er", "ed", "es", "s"):
        if suffix in ("er", "ers") and len(word) < 8:
            continue
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            if suffix == "es" and not word.endswith(("ses", "ches", "xes", "shes")):
                continue
            word = word[: -len(suffix)]
            break
    return word.removesuffix("e") if len(word) > 4 else word


@dataclass
class _Window:
    start: int
    end: int
    terms: Counter[str]
    pairs: set[tuple[str, str]]
    definitions: set[str]


def _windows(
    text: str, pattern: re.Pattern, roots: set[str], pairs: set[tuple[str, str]]
):
    # Overlap windows by half. Only allocate a window when a term matches.
    windows: dict[int, _Window] = {}
    last = None
    for hit in pattern.finditer(text):
        term = _root(hit.group().casefold())
        if term not in roots:
            continue
        pos, end = hit.span()
        # A run of the same word does not provide independent support.
        repetition = last is not None and last[0] == term and pos - last[1] < 4
        bucket = pos // (_WIDTH // 2)
        definition = _DEFINITION.match(text[end : end + 36])
        for key in (bucket - 1, bucket):
            window = windows.get(key)
            if window is None:
                window = windows[key] = _Window(pos, end, Counter(), set(), set())
            window.end = end
            if not repetition or term not in window.terms:
                window.terms[term] += 1
            if definition:
                window.definitions.add(term)
            if last:
                prev, offset = last
                if pos - offset <= 16 and (prev, term) in pairs:
                    window.pairs.add((prev, term))
        last = term, end
    return windows.values()


def _excerpt(text: str, w: _Window) -> str:
    if len(text) <= _SNIPPET:
        return text.strip()
    # Leave more room for the rest of the definition, list, or procedure.
    margin = 320 if w.definitions else 650
    start = max(0, min(w.start - margin, len(text) - _SNIPPET))
    if start:
        space = text.find(" ", start, w.start)
        if space >= 0:
            start = space + 1
    end = start + _SNIPPET
    if end < len(text):
        cut = text.rfind(" ", max(w.end, end - 80), end)
        if cut > 0:
            end = cut
    return text[start:end].strip()


def rank_evidence(
    query: str, rows: list[tuple[str, str]], k: int
) -> list[tuple[str, float, str]]:
    """Combine local term coverage, ordered phrases, definitions and diversity."""
    terms = search_terms(query)
    if not terms or not rows or k <= 0:
        return []
    ordered = [_root(w) for w in _WORD.findall(query.casefold()) if w in terms]
    roots = set(ordered)
    pairs = set(pairwise(ordered))
    # Restrict the regex to literal query prefixes and a small set of endings.
    prefixes = {t[:-1] if t.endswith("y") and len(t) >= 4 else t for t in roots}
    pattern = re.compile(
        r"\b(?:" + "|".join(map(re.escape, sorted(prefixes))) + r")\w{0,6}\b",
        re.IGNORECASE,
    )
    documents = []
    frequency: Counter[str] = Counter()
    for chunk_id, raw in rows:
        text = _HEADER.sub("", raw, count=1)
        windows = _windows(text, pattern, roots, pairs)
        if windows:
            for window in windows:
                frequency.update(window.terms.keys())
            documents.append((chunk_id, text, windows))

    count = sum(len(windows) for _, _, windows in documents)
    weights = {
        t: 0.6 if t.isdigit() else 1 + 0.6 * math.log((count + 1) / (frequency[t] + 1))
        for t in roots
    }

    definition_intent = re.search(
        r"\b(define|defined|distinguish|types?|meaning|means?|definition|purpose|what is a)\b",
        query,
        re.IGNORECASE,
    )

    def score(w: _Window) -> float:
        # Saturate repeated terms. Two nearby uses are useful, but a long
        # keyword list cannot outweigh coverage of the whole question.
        unique = math.fsum(weights[t] + 0.8 * min(n - 1, 2) for t, n in w.terms.items())
        phrase = math.fsum(weights[a] + weights[b] for a, b in w.pairs)
        # Give direct definitions priority over scattered references.
        defining = sum(1 for a, b in w.pairs if b in w.definitions)
        define = 14 if definition_intent else 1
        return unique + 0.55 * phrase + define * len(w.definitions) + 5 * defining

    candidates = []
    for chunk_id, text, windows in documents:
        # Long chapters frequently appear in overlapping uploads. Keep
        # alternative windows so a duplicate need not waste a result slot.
        for window in sorted(windows, key=score, reverse=True)[:12]:
            candidates.append((score(window), chunk_id, text, window))
    candidates.sort(key=lambda c: (-c[0], c[1]))
    answers = []
    seen = []
    selected = set()
    for value, chunk_id, text, best in candidates:
        if chunk_id in selected:
            continue
        snippet = _excerpt(text, best)
        words = snippet.casefold().split()
        key = set(zip(words, words[1:], words[2:])) or {tuple(words)}
        if not any(
            len(key & prior) > 0.7 * min(len(key), len(prior)) for prior in seen
        ):
            answers.append((chunk_id, value, snippet))
            selected.add(chunk_id)
            seen.append(key)
            if len(answers) == k:
                break
    return answers
