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
difference differ distinguish compare mean means definition define term
recommend doing say itself themselves myself ourselves yourself himself herself them
using someone somebody our we us get tell refers whether never after
"""
_STOP = frozenset(_STOP_WORDS.split())
# Glossaries often put a parenthesized abbreviation between the name and
# definition, or start the definition with a capitalized indefinite article.
_DEFINITION = re.compile(
    r"""^[\s"”’'*,:.-]{0,12}(?:\([^()\n]{1,34}\)\s*)?"""
    r"""(?:\n\[[^\]\n]{1,48}\]\n|(?i:means?\b|refers? to\b|is defined as\b|is an?\b)|[—–:]\s|An? [a-z])"""
)
_DEFINE_QUERY = re.compile(
    r"\b(?:define|defined|distinguish|types?|meaning|means?|definition|purpose|"
    r"counts? as|what (?:is|are)|who is|become)\b",
    re.IGNORECASE,
)
# Paragraph captions such as "(a) Treatment. (1) ..." are also section headings.
_HEADING = re.compile(
    r"(?m)^[ \t]*(?:(?:#{1,6}[ \t]+|§[ \t]*)[^\n]{1,150}"
    r"|\([a-z]\) [^\n.]{1,90}\.(?= \(1\)))"
)
_REFERENCE = re.compile(r"(?:\d{2,}\.\d+|\d+(?:\.\d+){2,})")
_HEADER = re.compile(r"^\s*\[Source:[^\]\n]{1,900}\]\s*", re.IGNORECASE)
_MAX_TERMS = 32
_WIDTH = 560
_SNIPPET = 2150
# Evaluate the same Hub shortlist even for clients requesting only its first hit.
_SHORTLIST = 8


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
    subject = re.sub(r"\bcounts? as\b", "", subject, flags=re.IGNORECASE)
    words = [
        w
        for w in _WORD.findall(subject.casefold())
        if len(w) <= 64 and (len(w) > 1 or w.isdigit())
    ]
    useful = [w for w in words if w not in _STOP]
    return list(dict.fromkeys(useful))[:_MAX_TERMS]


def _root(word: str) -> str:
    # Match common inflections without a model, keeping short names intact.
    if word in (
        "notify",
        "notification",
        "notifications",
        "notified",
        "notices",
        "notice",
    ):
        return "noti"
    if word in (
        "register",
        "registering",
        "registered",
        "registration",
        "registrations",
    ):
        return "regist"
    if word.endswith("osures") and len(word) >= 8:
        return word[:-4]
    if word.endswith("osure") and len(word) >= 7:
        return word[:-3]
    if word.endswith("ability") and len(word) >= 10:
        return word[:-5]
    if word.endswith("able") and len(word) >= 7:
        return word[:-2]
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
    headings: set[str]
    section: bool = False
    anchor: int | None = None
    lead: bool = False
    introduction: bool = False


def _windows(
    text: str, pattern: re.Pattern, roots: set[str], pairs: set[tuple[str, str]]
):
    # Overlap windows by half. Only allocate a window when a term matches.
    windows: dict[int, _Window] = {}
    headings = iter(_HEADING.finditer(text))
    heading = next(headings, None)
    previous_heading = None
    last = None
    run_start = 0
    for hit in pattern.finditer(text):
        term = _root(hit.group().casefold())
        if term not in roots:
            continue
        pos, end = hit.span()
        # A run of the same word does not provide independent support.
        repetition = last is not None and last[0] == term and pos - last[1] < 4
        bucket = pos // (_WIDTH // 2)
        if not last or pos - last[1] > 16 or (last[0], term) not in pairs:
            run_start = pos
        definition = _DEFINITION.match(text[end : end + 72])
        while heading and heading.end() <= pos:
            previous_heading = heading
            heading = next(headings, None)
        in_title = heading is not None and heading.start() <= pos
        for key in (bucket - 1, bucket):
            window = windows.get(key)
            if window is None:
                window = windows[key] = _Window(
                    pos, end, Counter(), set(), set(), set()
                )
            if previous_heading and pos - previous_heading.start() <= _WIDTH:
                window.introduction = True
            window.end = end
            if not repetition or term not in window.terms:
                window.terms[term] += 1
            if definition:
                window.definitions.add(term)
                prefix = text[max(0, run_start - 28) : run_start]
                if not prefix or re.search(r"(?:^|[.!?] |\n)[ *#‘“'\"]*$", prefix):
                    window.lead = True
                    window.anchor = pos
                elif window.anchor is None:
                    window.anchor = pos
            if in_title:
                window.headings.add(term)
                if _REFERENCE.fullmatch(term):
                    window.section = True
                    window.anchor = pos
            if last:
                prev, offset = last
                if pos - offset <= 16 and (prev, term) in pairs:
                    window.pairs.add((prev, term))
        last = term, end
    return windows.values()


def _excerpt(text: str, w: _Window) -> str:
    # Preserve contiguous source text. Leave room for complete requirements
    # and enumerated lists in sections while respecting the Hub excerpt cap.
    size = 2950 if w.headings else _SNIPPET
    # Leave more room for the rest of the definition, list, or procedure.
    margin = 320 if w.definitions or w.headings else 805
    focus = w.anchor if w.anchor is not None else w.start
    start = max(0, min(w.start, focus - margin, len(text) - size))
    # Do not cut through a short heading immediately before the first hit.
    if start and w.headings and w.start - start < 150:
        line = text.rfind("\n", 0, w.start) + 1
        if w.start - line <= 150:
            start = min(line, start)
    if start and text[start - 1] != "\n":
        space = text.find(" ", start, w.start)
        if space >= 0:
            start = space + 1
    end = start + size
    if end < len(text):
        cut = text.rfind(" ", max(w.end, end - 80), end)
        if cut > 0:
            end = cut
    snippet = text[start:end]
    # The Hub counts UTF-16 code units. For supplementary characters, trim
    # either side of the match without splitting a pair or losing the anchor.
    if len(snippet) > 1500 and not snippet.isascii():
        encoded = snippet.encode("utf-16-le")
        if len(encoded) > 6000:
            left = len(text[start : w.start].encode("utf-16-le"))
            offset = min(max(0, left - 1200), len(encoded) - 6000)
            snippet = encoded[offset : offset + 6000].decode(
                "utf-16-le", errors="ignore"
            )
    return snippet.strip()


# Keep the stronger "means" cue separate from broad glossary patterns like
# punctuation and "a". The latter often occur in references and lists.
_EXPLICIT_DEFINITION = re.compile(
    r"""[”"'*\s.:,]{0,8}(?:\([^()\n]{1,34}\)\s*)?"""
    r"""(?:means?\b|refers? to\b|is defined as\b)""",
    re.IGNORECASE,
)
_CLAUSE = re.compile(
    r"(?:\b(?:section|chapter|part|criterion|rule|standard|cfr)\s+|§\s*)(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
_MEASUREMENT_QUERY = re.compile(
    r"\b(?:how (?:many|much|long|often|far|high)|limit|threshold|temperature|"
    r"maximum|minimum|amount|distance|percentage)\b",
    re.IGNORECASE,
)
_MEASURED_VALUE = re.compile(
    r"\d\s*(?:°|%|(?:or )?(?:more|less|below|above)\b)|[$€£]\d", re.IGNORECASE
)
_REQUIREMENT = re.compile(
    r"\b(?:shall|must|required|may not|no later than)\b", re.IGNORECASE
)
_INDEX_ENTRY = re.compile(r"\b[A-Za-z]{3,}, \d{1,3}\b")
_APPLICATION_FORM = re.compile(
    r"\b(?:apply (?:now|here)|submit (?:your )?resume|job description|cover letter|candidate requirements)\b",
    re.IGNORECASE,
)
_HOW_TO = re.compile(r"\bhow (?:do|can|should)\b", re.IGNORECASE)


def _rerank_excerpts(
    answers: list[tuple[str, float, str]],
    query: str,
    pattern: re.Pattern,
    ordered: list[str],
    weights: dict[str, float],
    definitions: bool,
    comparison: bool,
) -> list[tuple[str, float, str]]:
    """Evaluate the actual excerpts after local matching and deduplication.

    Qualifications and examples may fall outside the best window. Keep this
    pass bounded to the shortlist and use the incoming order to break ties.
    """
    clause = _CLAUSE.search(query)
    requested = clause[1] if clause else None
    heading = (
        re.compile(r"(?m)^[#§* \t]*" + re.escape(requested) + r"(?!\.\d)\b")
        if requested
        else None
    )
    job_query = re.search(
        r"\b(?:job|apply|hiring|application|resume)\b", query, re.IGNORECASE
    )
    numeric = _MEASUREMENT_QUERY.search(query)
    procedural = _HOW_TO.search(query)
    focus = re.search(
        r"\b(?:purpose|function|role|meaning|definition) of (?:the )?([\w-]+)",
        query,
        re.IGNORECASE,
    )
    focus_term = _root(focus[1].casefold()) if focus else None
    acronyms = {
        _root(w.casefold()) for w in _WORD.findall(query) if w.isupper() and len(w) >= 2
    }

    def rescore(item: tuple[str, float, str]) -> tuple[str, float, str]:
        chunk_id, local, snippet = item
        hits = [
            (term, h)
            for h in pattern.finditer(snippet)
            if (term := _root(h.group().casefold())) in weights
        ]
        # As in the window scorer, consecutive copies are one mention.
        counts: Counter[str] = Counter()
        previous = None
        for term, hit in hits:
            if (
                previous is None
                or previous[0] != term
                or hit.start() - previous[1] >= 4
            ):
                counts[term] += 1
            previous = term, hit.end()
        # Cover the subject as well as the final qualifier. Saturate repeated
        # mentions, favoring discussion of multiple terms over keyword lists.
        score = 0.75 * local + math.fsum(
            min(n, 5) * 0.5 + 0.8 * weights[t] for t, n in counts.items()
        )
        if len(ordered) > 2:
            if sum(n >= 5 for n in counts.values()) >= 2:
                score += 3
            # Instructions may use a shorter verb-object phrase or a path.
            if procedural and any(
                a == ordered[0] and b in ordered[1:3] and hb.start() - ha.end() <= 3
                for (a, ha), (b, hb) in pairwise(hits)
            ):
                score += 6
            score += min(counts[ordered[-1]], 3)

        if focus_term and focus_term in counts:
            score += 4 * min(counts[focus_term], 3)
        if requested and requested in counts:
            score += 12
            if heading and heading.search(snippet):
                score += 10
        if comparison or (definitions and (len(weights) == 1 or len(counts) >= 2)):
            defined = {
                t for t, h in hits if _EXPLICIT_DEFINITION.match(snippet, h.end())
            }
            if defined:
                score += 14 + 4 * len(defined)
        if numeric and _MEASURED_VALUE.search(snippet):
            score += 6
        if _REQUIREMENT.search(snippet):
            score += 2
        # When several acronyms compete, distinguish a sustained discussion
        # of the specific identifier from a single citation to the series.
        if len(acronyms) > 1:
            score += sum(min(counts[t], 4) for t in acronyms)
        # Back matter and unrelated hiring forms often repeat an exact title.
        if (
            snippet.count("doi.org/") >= 3
            or snippet.count("http") >= 12
            or len(_INDEX_ENTRY.findall(snippet)) >= 8
            or (not job_query and _APPLICATION_FORM.search(snippet))
        ):
            score *= 0.65
        return chunk_id, score, snippet

    return sorted(map(rescore, answers), key=lambda x: -x[1])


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
    # Instructions often omit qualifiers between a verb and its object.
    if (
        re.match(r"how (?:do|can|should) (?:I|we)\b", query, re.IGNORECASE)
        and len(ordered) >= 3
    ):
        pairs.add((ordered[0], ordered[2]))
    # Restrict the regex to literal query prefixes and a small set of endings.
    prefixes = {t[:-1] if t.endswith("y") and len(t) >= 4 else t for t in roots}
    # A title number such as 2 can also start a dotted clause such as
    # 241.3. Match the complete identifier before a shorter prefix can
    # consume the integer part and discard the match at the root check.
    alternatives = sorted(prefixes, key=lambda term: (-len(term), term))
    pattern = re.compile(
        r"\b(?:" + "|".join(map(re.escape, alternatives)) + r")\w{0,9}\b",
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

    # A lone incidental term should not establish relevance for a compound
    # subject. Require a local conjunction before scoring secondary evidence.
    comparison = re.search(
        r"\b(?:compare|distinguish|differentiate|difference)\b", query, re.IGNORECASE
    )
    reference = re.search(
        r"§|\b(?:section|clause|rule|standard|regulation|criterion|cfr|part)\b",
        query,
        re.IGNORECASE,
    )
    minimum = min(3, 1 + len(roots) // 2)
    if not any(
        len(w.terms) >= minimum or (reference and w.section)
        for _, _, windows in documents
        for w in windows
    ):
        # A comparison may need two entries in separate glossaries. Neither
        # entry alone is enough to answer a question about both subjects.
        if len(roots) != 2 or not comparison:
            return []
        defined = {
            root
            for _, _, windows in documents
            for w in windows
            if w.lead
            for root in w.definitions
        }
        if defined != roots:
            return []

    definition_intent = bool(_DEFINE_QUERY.search(query)) and not re.search(
        r"\bwhat is the (?:name|title|number) of\b", query, re.IGNORECASE
    )
    subject_pair = tuple(ordered[:2])
    timing = re.search(
        r"\b(?:when|deadline|due|how long|time limit|how often)\b", query, re.IGNORECASE
    )
    duration = re.compile(
        r"\b(?:within|every|preceding|later than|at least|after|before|maximum of|minimum of)\s+(?:the\s+)?"
        r"(?:\d+|one|two|three|six|twelve)\s+(?:(?:calendar|business)\s+)?"
        r"(?:hours?|days?|weeks?|months?|years?)\b",
        re.IGNORECASE,
    )

    # For negative constraints the named term may appear in a later
    # example under the heading which explains the alternative.
    constraint = re.search(
        r"\b(?:without|instead of|alternative to)\s+(?:(?:a|an|the)\s+)?(\w+)",
        query,
        re.IGNORECASE,
    )
    focus = _root(constraint[1].casefold()) if constraint else None

    def score(w: _Window, text: str) -> float:
        # Saturate repeated terms. Two nearby uses are useful, but a long
        # keyword list cannot outweigh coverage of the whole question.
        unique = math.fsum(weights[t] + 0.8 * min(n - 1, 2) for t, n in w.terms.items())
        phrase = math.fsum(weights[a] + weights[b] for a, b in w.pairs)
        # A question often leads with the subject before adding qualifications.
        if subject_pair in w.pairs:
            phrase += weights[ordered[0]] + weights[ordered[1]]
        # Exact phrases and standalone definitions can supply one side of a
        # comparison even when the remaining terms occur in another chapter.
        defining = sum(1 for _, term in w.pairs if term in w.definitions)
        definition = 5 * defining
        if w.definitions:
            if definition_intent and (
                defining
                or (w.lead and (comparison or reference))
                or len(w.terms) >= minimum
            ):
                definition += 21 if w.lead else 12
            else:
                definition += 1

        # A heading matched by number identifies the main clause, whereas
        # ordinary title words are weaker evidence, especially in glossaries.
        title = 0.6 * len(w.headings) + (
            32 if w.section and (reference or len(w.terms) >= minimum) else 0
        )
        if w.headings and len(roots) >= 3 and not definition_intent:
            title += max(weights[t] for t in w.headings)
            if len(w.headings) >= 2 and len(w.terms) >= 3:
                title += 5
        if w.start < _WIDTH:
            if w.pairs:
                title += 3
            elif w.headings and len(w.terms) >= 2:
                title += 4
        if w.introduction and len(w.terms) >= 2:
            title += 3

        intent = 3 * weights[focus] if focus and focus in w.terms else 0
        if timing and not definition_intent and (w.pairs or len(w.terms) >= minimum):
            nearby = text[max(0, w.start - 250) : w.end + 1250]
            if duration.search(nearby):
                intent += 14
        return unique + 0.55 * phrase + definition + title + intent

    candidates = []
    for chunk_id, text, windows in documents:
        # Long chapters frequently appear in overlapping uploads. Keep
        # alternative windows so a duplicate need not waste a result slot.
        scored = [(score(w, text), w) for w in windows]
        for value, window in sorted(scored, key=lambda x: -x[0])[:12]:
            candidates.append((value, chunk_id, text, window))
    candidates.sort(key=lambda c: (-c[0], c[1]))
    answers = []
    seen = []
    selected: dict[str, list[int]] = {}
    for value, chunk_id, text, best in candidates:
        previous = selected.get(chunk_id, [])
        # Distinct clauses can be thousands of words apart in the same chapter.
        # Allow one additional, non-adjacent match for a phrase or section opening.
        if previous and (
            len(previous) >= 2
            or not (best.pairs or (best.introduction and len(best.terms) >= 2))
            or abs(previous[0] - best.start) < 3000
        ):
            continue
        snippet = _excerpt(text, best)
        words = snippet.casefold().split()
        key = set(zip(words, words[1:], words[2:])) or {tuple(words)}
        if not any(
            len(key & prior) > 0.7 * min(len(key), len(prior)) for prior in seen
        ):
            answers.append((chunk_id, value, snippet))
            selected.setdefault(chunk_id, []).append(best.start)
            seen.append(key)
            if len(answers) == max(k, _SHORTLIST):
                break
    return _rerank_excerpts(
        answers, query, pattern, ordered, weights, definition_intent, bool(comparison)
    )[:k]
