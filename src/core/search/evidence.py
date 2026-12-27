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
from functools import lru_cache
from itertools import pairwise

from src.core.search.health import mark_partial

_WORD = re.compile(r"[^\W_]+(?:\.\d+)*", re.UNICODE)
_STOP_WORDS = """
a an and are as at be been before between by can could did do does for from give
has have how i in into is it its may me of on one or please should so than that
the their there these this those to was were what when where which who why will
with would you your about according also any example describe explain different
difference differ distinguish compare mean means definition define term
recommend doing say itself themselves myself ourselves yourself himself herself them
using someone somebody our we us get tell refers whether never after my they re had want wants already own applies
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
    r"counts? as|what (?:is|are)|who (?:is|are)|become)\b",
    re.IGNORECASE,
)
# Paragraph captions such as "(a) Treatment. (1) ..." are also section headings.
_HEADING = re.compile(
    r"(?m)^[ \t]*(?:(?:#{1,6}[ \t]+|§[ \t]*)[^\n]{1,150}"
    r"|\([a-z]\) [^\n.]{1,90}\.(?= [—–]?\(1\)))"
)
_REFERENCE = re.compile(r"(?:\d{2,}\.\d+|\d+(?:\.\d+){2,})")
_HEADER = re.compile(r"^\s*\[Source:[^\]\n]{1,900}\]\s*", re.IGNORECASE)
_MAX_TERMS = 32
_WIDTH = 560
_SNIPPET = 2150
# Evaluate the same Hub shortlist even for clients requesting only its first hit.
_SHORTLIST = 16
# Byte bounds alone do not bound matching work on dense numeric tables.
_MAX_MATCHES = 75_000


def _subject_words(query: str) -> list[str]:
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
    if re.search(r"\btab(?:bing)? through\b", subject, re.IGNORECASE):
        subject += " keyboard focus"
    subject = re.sub(r"\bmoney back\b", "refund", subject, flags=re.IGNORECASE)
    subject = re.sub(
        r"\bdifferent (address|location|means)\b",
        r"alternative \1",
        subject,
        flags=re.IGNORECASE,
    )
    words = [
        w
        for w in _WORD.findall(subject.casefold())
        if len(w) <= 64 and (len(w) > 1 or w.isdigit())
    ]
    useful = [w for w in words if w not in _STOP]
    return useful


def _subject_terms(query: str) -> list[str]:
    return list(dict.fromkeys(_subject_words(query)))[:_MAX_TERMS]


# Query expansion is one-way. An alternative may stand in for its literal
# term, but matching both never counts twice toward the relevance gate.
_EXPANSIONS = {
    "guarantee": ("promise",),
    "expense": ("cost",),
    "salary": ("wage",),
    "hospital": ("facility",),
    "wine": ("alcohol", "alcoholic"),
    "beer": ("alcohol", "alcoholic"),
    "historical": ("temporal",),
    "date": ("datetime",),
    "customer": ("client",),
    "refund": ("reimburse",),
}


def _alternatives(terms: list[str]) -> dict[str, str]:
    roots = {_root(w) for w in terms}
    # A short subject needs its literal wording. Related vocabulary can
    # broaden a longer description but should not redefine a single noun.
    if len(roots) < 3:
        return {}
    return {
        alias: _root(word)
        for word, aliases in _EXPANSIONS.items()
        if _root(word) in roots
        for alias in aliases
        if _root(alias) not in roots
    }


def search_terms(query: str) -> list[str]:
    """Keep the original lexemes first within the candidate query budget."""
    terms = _subject_terms(query)
    return (terms + list(_alternatives(terms)))[:_MAX_TERMS]


def _root(word: str) -> str:
    # Match common inflections without a model, keeping short names intact.
    # Preserve the plural noun instead of matching the preposition "like".
    if word == "likes":
        return word
    if word in ("salary", "salaries"):
        return "salar"
    if word in ("inspected", "inspect", "inspects", "inspections", "inspection"):
        return "inspect"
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
    if word in (
        "authorize",
        "authorizes",
        "authorization",
        "authorizations",
        "authorized",
    ):
        return "authoriz"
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
    title_start: int | None = None
    adjacent: bool = False


def _windows(
    text: str,
    pattern: re.Pattern,
    roots: set[str],
    pairs: set[tuple[str, str]],
    aliases: dict[str, str],
    remaining: int,
    normalize,
):
    # Overlap windows by half. Only allocate a window when a term matches.
    windows: dict[int, _Window] = {}
    headings = iter(_HEADING.finditer(text))
    heading = next(headings, None)
    previous_heading = None
    last = None
    run_start = 0
    for hit in pattern.finditer(text):
        if not remaining:
            return windows.values(), -1
        remaining -= 1
        term = normalize(hit.group().casefold())
        term = aliases.get(term, term)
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
                if window.title_start is None:
                    window.title_start = previous_heading.start()
            if in_title and window.title_start is None:
                window.title_start = heading.start()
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
                    if pos - offset <= 3:
                        window.adjacent = True
        last = term, end
    return windows.values(), remaining


def _excerpt(text: str, w: _Window) -> str:
    # Preserve contiguous source text. Leave room for complete requirements
    # and enumerated lists in sections while respecting the Hub excerpt cap.
    # A match in a subparagraph may be several sentences past its caption.
    # Work backwards to the start of the list, retaining the matched clause.
    left = max(0, w.start - 1650)
    opening = w.title_start
    structured = re.search(
        r"(?:\([a-z0-9]{1,3}\)|\b[A-Z]\.)\s+\S",
        text[left : w.end + 600],
    )
    nested = False
    if structured:
        for caption in re.finditer(
            r"(?m)^(?:#{1,6}\s+|§\s*)|\([a-z]\) [A-Z][^.\n]{1,105}\. [—–]?\(1\)|"
            r"^(?P<nested>\([a-z]\)\(1\) [A-Z][^.\n]{1,105}\.[ \t\n]{0,4}[—–]?\(i\))|"
            r"(?i:\b(?:following|must include|shall include|must contain)\b)[^:.\n]{0,80}:",
            text[left : w.start],
        ):
            opening = left + caption.start()
            nested = caption.lastgroup == "nested"
    size = 2980 if opening is not None or structured or w.headings else _SNIPPET
    # Leave more room for the rest of the definition, list, or procedure.
    margin = 320 if w.definitions or w.headings else 805
    focus = w.anchor if w.anchor is not None else w.start
    start = max(0, min(w.start, focus - margin, len(text) - size))
    if opening is not None:
        start = min(opening, w.start, max(0, len(text) - size))
        # A compact paragraph heading scopes the first sibling as well as
        # the matching one. Keep both when the window still fits.
        if not w.headings and opening < w.start - 1050 and not nested:
            start = min(w.start - 950, max(0, len(text) - size))
    # When a long preamble leaves only the first few entries at the
    # right edge, reclaim space from the preamble up to the first match.
    if structured and opening is None and start + size < len(text):
        tail = start + size
        listing = re.search(r":\s+(?:A\.|\((?:1|i|a|A)\))\s+", text[tail - 720 : tail])
        if listing:
            start = max(start, min(w.start, start + 800, len(text) - size))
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
        boundary = max(w.end, end - 140)
        cut = max(text.rfind(". ", boundary, end), text.rfind("\n", boundary, end))
        if cut > 0:
            end = cut + 1
        else:
            cut = text.rfind(" ", boundary, end)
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
    r"maximum|minimum|amount|distance|percentage|height|how hot)\b",
    re.IGNORECASE,
)
_MEASURED_VALUE = re.compile(
    r"\d\s*(?:°|[oº][CF]\b|%|feet\b|(?:or )?(?:more|less|below|above)\b)|[$€£]\d",
    re.IGNORECASE,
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
_LIST_INTRO = re.compile(r"\bfollowing[ \t]+([^:\n]{1,60}):", re.IGNORECASE)
_SOCIAL_METRICS = re.compile(r"\b(?:likes|views|followers|engagement)\b", re.IGNORECASE)
_OUTCOME = re.compile(
    r"\b(?:conversions?|sales|revenue|profits?|acquisition|customers?)\b", re.IGNORECASE
)
_METRIC_CONTRAST = re.compile(
    _SOCIAL_METRICS.pattern
    + r"\s+(?:(?:(?:do|does|are|is|will|can)\s+)?(?:not|never)|doesn['’]t|don['’]t)"
    + r"\s+(?:(?:always|necessarily)\s+)?(?:equal|guarantee|predict|mean|translate into|lead to)\s+"
    + r"(?:(?:more|higher|new|paying)\s+)?(?:money|income|sales|conversions?|revenue|profits?|customers?)\b",
    re.IGNORECASE,
)
_DEADLINE = re.compile(r"\b(?:when|deadline|due|how long|time limit)\b", re.IGNORECASE)
_HISTORICAL = re.compile(
    r"\b(?:19\d\d|20\d\d|previous\w*|formerly|historical\w*|used to|old|prior|was|were)\b",
    re.IGNORECASE,
)
_CODIFIED = re.compile(
    r"\b(?:CFR annual edition|code of federal regulations)\b", re.IGNORECASE
)


def _evaluates_metrics(query: str) -> bool:
    return bool(
        _SOCIAL_METRICS.search(query)
        and re.search(
            r"\b(?:performance|metrics?|measur\w*|business)\b", query, re.IGNORECASE
        )
    )


def _rerank_excerpts(
    answers: list[tuple[str, float, str]],
    query: str,
    pattern: re.Pattern,
    ordered: list[str],
    weights: dict[str, float],
    definitions: bool,
    comparison: bool,
    aliases: dict[str, str],
    codified: set[str],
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
    # A short conversational question can otherwise be dominated by a
    # verb and a generic plural noun. Ignore sentence-initial capitalization.
    names = {
        _root(w.casefold())
        for w in _WORD.findall(query)[1:]
        if w.istitle() and len(w) >= 4
    }
    short_named_query = len(weights) <= 4 and len(names) == 1
    personal = re.search(r"\b(?:my|me|myself)\b", query, re.IGNORECASE)
    asks_list = re.match(r"\s*(?:which|what|list)\b", query, re.IGNORECASE)
    evaluates_metrics = _evaluates_metrics(query)

    rights = re.search(
        r"\b(?:entitled|rights?|requests?|wants?)\b", query, re.IGNORECASE
    )

    def rescore(item: tuple[str, float, str]) -> tuple[str, float, str]:
        chunk_id, local, snippet = item
        hits = [
            (aliases.get(term, term), h)
            for h in pattern.finditer(snippet)
            if (term := _root(h.group().casefold())) in weights or term in aliases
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

        if procedural and re.search(
            r"(?im)^#+\s*(?:quick\s?start|tutorial|getting started|step \d+)\b", snippet
        ):
            score += 5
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
        # Support literal identifiers, clauses and rare vocabulary even
        # when surrounding words are paraphrased.
        if len(weights) > 3:
            score += sum(2 * weights[t] for t in counts if weights[t] >= 4)
        if procedural and re.search(r"/\w+[/_-]\w+", snippet) and counts[ordered[0]]:
            score += 6
        if _REQUIREMENT.search(snippet):
            score += 2
        # A list that explicitly names the requested subject is stronger
        # evidence than a checklist asking about it or an unrelated list.
        if (
            asks_list
            and len(counts) >= 2
            and any(
                _root(w.casefold()) == ordered[0]
                for m in _LIST_INTRO.finditer(snippet)
                for w in _WORD.findall(m[1])
            )
        ):
            score += 12
        if short_named_query and counts.keys() & names:
            score += 6
            if personal and re.search(r"\b(?:yourself|self-)", snippet, re.IGNORECASE):
                score += 2
        # Reward discussion of a metric alongside its outcome. Neither
        # feature is allowed to introduce a candidate or satisfy support.
        if evaluates_metrics and any(
            _OUTCOME.search(snippet, max(0, m.start() - 85), m.end() + 85)
            for m in _SOCIAL_METRICS.finditer(snippet)
        ):
            score += 7
        if chunk_id in codified and _REQUIREMENT.search(snippet):
            score += 6
        if (
            rights
            and len(counts) >= 2
            and re.search(
                r"\b(?:has|have) (?:a |the )?right (?:of|to)\b", snippet, re.IGNORECASE
            )
        ):
            score += 10
        if len(weights) == 2 and counts[ordered[-1]] and len(counts) == 1:
            score += min(counts[ordered[-1]], 4)
        if (
            re.search(
                r"\b(?:we call (?:them|it)|known as|referred to as)\b",
                snippet,
                re.IGNORECASE,
            )
            and definitions
        ):
            score += 8
        # When several acronyms compete, distinguish a sustained discussion
        # of the specific identifier from a single citation to the series.
        if len(acronyms) > 1:
            score += sum(min(counts[t], 4) for t in acronyms)
            # Indexed controls, forms and rule families use short codes.
            # Prefer several distinct numbered members to a lone citation.
            codes = {
                (t, m[0])
                for t, h in hits
                if t in acronyms
                if (m := re.match(r"[-–]\d+\b", snippet[h.end() : h.end() + 12]))
            }
            score += min(5, len(codes))
        # Back matter and unrelated hiring forms often repeat an exact title.
        if (
            snippet.count("doi.org/") >= 3
            or snippet.count("http") >= 12
            or len(_INDEX_ENTRY.findall(snippet)) >= 6
            or (not job_query and _APPLICATION_FORM.search(snippet))
        ):
            score *= 0.35
        return chunk_id, score, snippet

    return sorted(map(rescore, answers), key=lambda x: -x[1])


def _matchers(
    query: str, rows: list[tuple[str, str]], terms: list[str], roots: set[str]
) -> tuple[re.Pattern, dict[str, str], re.Pattern | None]:
    """Build bounded lexical and literal matchers once per request."""
    aliases = {_root(a): root for a, root in _alternatives(terms).items()}
    # Restrict the regex to literal query prefixes and a small set of endings.
    prefixes = {
        t[:-1] if t.endswith("y") and len(t) >= 4 else t for t in roots | aliases.keys()
    }
    # A title number such as 2 can also start a dotted clause such as
    # 241.3. Match the complete identifier before a shorter prefix can
    # consume the integer part and discard the match at the root check.
    alternatives = sorted(prefixes, key=lambda term: (-len(term), term))
    # Resolve initialisms only when both the abbreviation and repeated
    # expansion occur in a source. Avoid guessing from arbitrary initials.
    for token in list(dict.fromkeys(re.findall(r"\b[A-Z]{3,5}\b", query)))[:4]:
        if _root(token.casefold()) not in roots:
            continue
        expansion = re.compile(
            r"\b" + r" ".join(ch + r"[a-z]{1,23}" for ch in token) + r"\b",
            re.IGNORECASE,
        )
        names: Counter[str] = Counter()
        abbreviation = re.compile(r"\b" + token + r"\b")
        for _, raw in rows:
            if token not in raw:
                continue
            body = _HEADER.sub("", raw, count=1)
            if not abbreviation.search(body):
                continue
            occurrences = Counter(m[0].casefold() for m in expansion.finditer(body))
            names.update({k: v for k, v in occurrences.items() if v >= 2})
        if names:
            name = min(names, key=lambda t: (-names[t], t))
            aliases[_root(name)] = _root(token.casefold())
            alternatives.insert(0, name)
    pattern = re.compile(
        r"(?<![^\W_])(?:"
        + "|".join(map(re.escape, alternatives))
        + r")[^\W_]{0,9}(?![^\W_])",
        re.IGNORECASE,
    )
    # Prefer identifiers as written, including hyphenated endpoints and
    # dotted section codes that the tokenizer splits at punctuation.
    identifiers = [
        token
        for token in re.findall(
            r"\b(?:[a-zA-Z]+\d+(?:\.\d+)+|[a-zA-Z]+(?:[-_][a-zA-Z0-9]+)+)\b", query
        )
        if len(token) <= 64
        and (
            "_" in token
            or any(ch.isdigit() for ch in token)
            or re.search(r"\b(?:route|endpoint|path|api)\b", query, re.IGNORECASE)
        )
    ][:8]
    identifier = (
        re.compile(
            r"(?<!\w)(?:"
            + "|".join(re.escape(t) for t in identifiers)
            + r")(?!\w|\.\d)",
            re.IGNORECASE,
        )
        if identifiers
        else None
    )
    return pattern, aliases, identifier


def _has_support(
    query: str,
    terms: list[str],
    documents,
    weights: dict[str, float],
    frequency: Counter[str],
    identifier: re.Pattern | None,
    reference: bool,
    comparison: bool,
) -> bool:
    """Require one coherent local match or both sides of a definition comparison."""
    roots = set(weights)
    minimum = min(3, 1 + len(roots) // 2)
    # Do not silently drop a named qualifier that is absent even from
    # the candidate set. Ignore sentence-initial capitalization.
    named = {
        _root(m[0].casefold())
        for m in _WORD.finditer(query)
        if m.start()
        and m[0].istitle()
        and len(m[0]) > 3
        and m[0].casefold() in terms
        and not query[: m.start()].rstrip().endswith((".", "!", "?"))
    }
    missing = roots - frequency.keys()
    asks_for_fields = re.search(
        r"\b(?:fields|elements|contents) of\b", query, re.IGNORECASE
    )
    asks_for_config = re.search(
        r"\b(?:configur\w*|settings?|switches)\b", query, re.IGNORECASE
    )

    def relevant(w: _Window, text: str) -> bool:
        if named & missing:
            return False
        if reference and w.section:
            return True
        if identifier and len(w.terms) >= 2 and identifier.search(text, w.start, w.end):
            return True
        if len(roots) < 4 or len(w.terms) >= 4:
            return len(w.terms) >= minimum
        if len(w.terms) >= 2:
            if (
                asks_for_fields
                and w.adjacent
                and re.search(
                    r"\b(?:must|shall) (?:include|contain)\b",
                    text[w.start : w.end + 90],
                    re.IGNORECASE,
                )
            ):
                return True
            if asks_for_config and re.search(
                r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\s*=", text[w.start : w.end + 90]
            ):
                return True
        # A weak local match in a long question needs an ordered phrase
        # or distinctive supporting vocabulary. Discount missing concepts.
        span = w.end - w.start
        rarity = [weights[t] for t in w.terms]
        if len(w.terms) == 3:
            if len(roots) == 4:
                return True
            if len(missing) > 1:
                return (bool(w.pairs) and min(rarity) > 1.5) or (
                    max(rarity) >= 3
                    and (span < 160 or sum(n >= 2 for n in w.terms.values()) >= 2)
                )
            return (
                bool(w.pairs)
                or (not missing and span < 160)
                or (max(rarity) > 3 and sum(rarity) > 6.5)
                or sum(rarity) > 8
            )
        if len(w.terms) == 2 and len(missing) <= 1:
            return (span < 45 and min(rarity) > 3) or (span < 200 and max(rarity) > 4)
        return False

    if not any(relevant(w, text) for _, text, windows in documents for w in windows):
        # A comparison may need two entries in separate glossaries. Neither
        # entry alone is enough to answer a question about both subjects.
        if len(roots) != 2 or not comparison:
            return False
        defined = {
            root
            for _, _, windows in documents
            for w in windows
            if w.lead
            for root in w.definitions
        }
        if defined != roots:
            return False

    return True


def _window_scorer(
    query: str,
    ordered: list[str],
    weights: dict[str, float],
    identifier: re.Pattern | None,
    reference: bool,
    comparison: bool,
    definition_intent: bool,
):
    """Compile request features before visiting the windows in each source."""
    roots = set(ordered)
    minimum = min(3, 1 + len(roots) // 2)
    subject_pair = tuple(ordered[:2])
    timing = re.search(
        r"\b(?:when|deadline|due|how long|time limit|how often|how quickly)\b",
        query,
        re.IGNORECASE,
    )
    duration = re.compile(
        r"\b(?:within|every|preceding|later than|at least|after|before|maximum of|minimum of)\s+(?:the\s+)?"
        r"(?:\d+|one|two|three|six|eight|twelve|twenty-four)(?: \(\d+\))?\s+(?:(?:calendar|business)\s+)?"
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

    measurement = _MEASUREMENT_QUERY.search(query)
    config_query = re.search(
        r"\b(?:switch(es)?|configur\w*|settings?|options?)\b", query, re.IGNORECASE
    )
    fields_query = re.search(
        r"\b(?:contain|include|elements?|fields?|what records|expenses?|qualify)\b",
        query,
        re.IGNORECASE,
    )
    initialisms = {
        _root(w.casefold()) for w in _WORD.findall(query) if w.isupper() and len(w) >= 3
    }
    category = re.search(
        r"\b(?:category|identifier|subcategory|code)\b", query, re.IGNORECASE
    )
    qualifier = ordered[-1]
    combine = re.search(
        r"\b(?:combin\w*|relationship between|interact\w*)\s+(\w+)\s+(?:with|and)\s+(\w+)",
        query,
        re.IGNORECASE,
    )
    related = {_root(w.casefold()) for w in combine.groups()} if combine else set()
    define_object = re.search(
        r"\b(?:defines?|definition of)\s+(?:(?:a|an|the) )?(.+)", query, re.IGNORECASE
    )
    target = (
        next((_root(t) for t in _subject_terms(define_object[1])), None)
        if define_object
        else None
    )

    evaluates_metrics = _evaluates_metrics(query)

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
        if w.adjacent:
            phrase += 6
        if len(w.terms) >= 2 and len(roots) >= 4:
            intent += 2 * max(0, max(weights[t] for t in w.terms) - 2)
        if (
            len(w.terms) >= 2
            and timing
            and duration.search(text[max(0, w.start - 60) : w.end + 100])
        ):
            intent += 6
        local = text[max(0, w.start - 140) : w.end + 230]
        # A nearby explanation of why a metric diverges from an outcome
        # can otherwise fall out of the shortlist before excerpt reranking.
        if evaluates_metrics and _METRIC_CONTRAST.search(
            text, max(0, w.start - _WIDTH), w.end + _WIDTH
        ):
            intent += 18
        if initialisms and len(roots) <= 4 and w.terms.keys() & initialisms:
            intent += 14
        if related and related <= w.terms.keys():
            intent += 22
        if target and target in w.definitions:
            definition += 35
        if identifier and identifier.search(text, w.start, w.end):
            intent += 22
            # A table of contents can have more matching terms than the
            # operative clause. Prefer the actual requirement and list.
            if _REQUIREMENT.search(local) and re.search(
                r"\bfollowing:\s+", local, re.IGNORECASE
            ):
                intent += 40
        if measurement and _MEASURED_VALUE.search(local):
            intent += 6
        if len(w.terms) >= 2 or w.adjacent:
            if re.search(
                r"\b(?:must|shall) (?:include|contain|be based on)",
                local,
                re.IGNORECASE,
            ):
                intent += 20 if fields_query and len(w.terms) >= 3 else 2
            if (
                w.adjacent
                and defining
                and fields_query
                and re.search(r"\bmeans\b", local, re.IGNORECASE)
            ):
                intent += 21
            if (
                w.headings
                and re.search(r"§\s*\d+\.\d+\s", local)
                and w.adjacent
                and fields_query
            ):
                intent += 9
            if qualifier in w.terms and len(roots) >= 4 and not qualifier.isdigit():
                intent += (
                    1.6 * weights[qualifier] if measurement or len(roots) > 5 else 0
                )
            if (
                measurement
                and qualifier in w.terms
                and re.search(
                    r"\d\s*[oº°][CF]\b.{0,80}\b" + re.escape(qualifier),
                    local,
                    re.IGNORECASE,
                )
            ):
                intent += 15

            if (
                category
                and w.adjacent
                and re.search(r"\([A-Z]{2,}\.[A-Z]{2,}\):", local)
            ):
                intent += 32
            if re.search(r"\b[A-Z]{2,}(?:_[A-Z0-9]+)+\s*=", local) and any(
                t.upper() in local for t in w.terms
            ):
                intent += 22 if config_query else 4
        return unique + 0.65 * phrase + definition + title + intent

    return score


def _shortlist(documents, score, k: int) -> list[tuple[str, float, str]]:
    """Deduplicate overlapping passages before rescoring the actual excerpts."""
    candidates = []
    for chunk_id, text, windows in documents:
        # Long chapters frequently appear in overlapping uploads. Keep
        # alternative windows so a duplicate need not waste a result slot.
        scored = [(score(w, text), w) for w in windows]
        # Half-overlapping windows from the same clause should not crowd
        # out later section openings before deduplication can consider them.
        blocks = set()
        for index, (value, window) in enumerate(sorted(scored, key=lambda x: -x[0])):
            block = window.start // _WIDTH
            if index >= 12 and block in blocks:
                continue
            blocks.add(block)
            candidates.append((value, chunk_id, text, window))
            if len(blocks) == 12:
                break
    candidates.sort(key=lambda c: (-c[0], c[1]))
    answers = []
    seen = []
    selected: dict[str, list[int]] = {}
    for value, chunk_id, text, best in candidates:
        previous = selected.get(chunk_id, [])
        # Distinct clauses can be thousands of words apart in the same chapter.
        # Reserve extra slots in long chapters for non-adjacent section openings.
        if previous and (
            len(previous) >= (3 if len(text) > 20000 else 2)
            or not (best.pairs or (best.introduction and len(best.terms) >= 2))
            or any(abs(pos - best.start) < 3000 for pos in previous)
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
    return answers


def rank_evidence(
    query: str, rows: list[tuple[str, str]], k: int
) -> list[tuple[str, float, str]]:
    """Combine local term coverage, ordered phrases, definitions and diversity."""
    terms = _subject_terms(query)
    if not terms or not rows or k <= 0:
        return []
    ordered = [_root(w) for w in _subject_words(query) if w in terms]
    roots = set(ordered)
    pairs = set(pairwise(ordered))
    # Instructions often omit qualifiers between a verb and its object.
    if (
        re.match(r"how (?:do|can|should) (?:I|we)\b", query, re.IGNORECASE)
        and len(ordered) >= 3
    ):
        pairs.add((ordered[0], ordered[2]))
    pattern, aliases, identifier = _matchers(query, rows, terms, roots)
    # A trailing place/tool qualifier must accompany the subject, not
    # merely occur somewhere in another document in the same brain.
    scoped = re.search(r"\b(?:in|from|using|with) ([A-Z][a-z]{3,})[.?!]*\s*$", query)
    required = (
        _root(scoped[1].casefold())
        if scoped and scoped[1].casefold() in terms
        else None
    )
    documents = []
    # For current deadlines prefer the text of the regulation over a
    # secondary checklist. Source labels alone never establish relevance.
    current_deadline = _DEADLINE.search(query) and not _HISTORICAL.search(query)
    codified: set[str] = set()
    frequency: Counter[str] = Counter()
    remaining = _MAX_MATCHES
    normalize = lru_cache(maxsize=256)(_root)
    for chunk_id, raw in rows:
        header = _HEADER.match(raw)
        if current_deadline and header and _CODIFIED.search(header[0]):
            codified.add(chunk_id)
        text = raw[header.end() :] if header else raw
        windows, remaining = _windows(
            text, pattern, roots, pairs, aliases, remaining, normalize
        )
        if required:
            windows = [
                w
                for w in windows
                if required in w.terms and (len(roots) == 1 or len(w.terms) > 1)
            ]
        if windows:
            for window in windows:
                frequency.update(window.terms.keys())
            documents.append((chunk_id, text, windows))
        if remaining < 0:
            # Preserve supported hits, but never report a truncated search
            # as a confirmed no-match.
            mark_partial()
            break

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

    if not _has_support(
        query,
        terms,
        documents,
        weights,
        frequency,
        identifier,
        bool(reference),
        bool(comparison),
    ):
        return []

    definition_intent = bool(_DEFINE_QUERY.search(query)) and not re.search(
        r"\bwhat is the (?:name|title|number) of\b|\bwhat are the (?:required|requirements)\b",
        query,
        re.IGNORECASE,
    )
    score = _window_scorer(
        query,
        ordered,
        weights,
        identifier,
        bool(reference),
        bool(comparison),
        bool(definition_intent),
    )
    answers = _shortlist(documents, score, k)
    return _rerank_excerpts(
        answers,
        query,
        pattern,
        ordered,
        weights,
        definition_intent,
        bool(comparison),
        aliases,
        codified,
    )[:k]
