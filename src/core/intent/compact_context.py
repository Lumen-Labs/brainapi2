"""Lossy display-only rendering for context retrieval. No retrieval or model calls."""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from heapq import heapify, heappop, heappush

import tiktoken

DEFAULT_TOKEN_BUDGET = 3000
_FACT_BUDGET = 600
_LIST_TARGET = 700
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+\S")
_LIST = re.compile(r"^(?P<indent>[ \t]*)(?:[-+*]|\d{1,9}[.)])[ \t]+\S")
_CFR_ITEM = re.compile(
    r"^[ \t]*(?P<markers>(?:\((?:[0-9]{1,6}|[A-Za-z]{1,6})\)){1,6})[ \t]+\S"
)
_CFR_HEADING = re.compile(r"^§{1,2}[ \t]*\d+[A-Za-z0-9.()–-]*[. \t]")
_EDITION_QUERY = re.compile(
    r"\b(?:edition|version|publication year|published|vintage)\b", re.IGNORECASE
)
_OVERVIEW_QUERY = re.compile(
    r"\b(?:categories|types|sections|parts|kinds|list|components)\b", re.IGNORECASE
)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_EDITION_LINE = re.compile(
    r"^(?:#{1,6}\s*)?(?:\*{1,2})?(?:edition(?: year)?|version|year|publication(?: date| year)?|revised(?: as of)?|title|source)"
    r"(?:\*{1,2})?(?:\s*[:=]|\s+as of\b)",
    re.IGNORECASE,
)
_IMPLEMENTATION = re.compile(r"^.{1,95}?\((?:addressable|required)\)", re.IGNORECASE)
_CFR_MARKER = re.compile(r"\(([A-Za-z0-9]+)\)")
_ROMAN = re.compile(r"[ivxlcdm]+")
_SOURCE_NOTE = re.compile(
    r"\[Source:[ \t]*(?P<label>[^|\]]{1,512})(?:\|[^\]]*)?\]", re.IGNORECASE
)
_FR_CITATION = re.compile(
    r"(?:Source:[ \t]*)?\d{1,3}[ \t]+FR[ \t]+[\d,]+(?:[ \t]*[,;].*)?\.?", re.IGNORECASE
)
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "both",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "may",
        "me",
        "might",
        "my",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)
# Keep constraint words (not, only, more, less, within, after, before, unless).
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\U00020000-\U000323af]+")
_TABLE_CELL = re.compile(r":?-{3,}:?")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_INTRO = re.compile(
    r"(?::|—|\b(?:as follows|the following|are listed below)\.?)[ \t]*$", re.IGNORECASE
)
_LABEL = re.compile(r"(^| \| )(Actor|Event|Target|Context): ")
# Ignore rendered support counters, not quantities, times, or dates in the fact.
_SUPPORT_COUNT = re.compile(
    r"(?:\d+\s*(?:sources?|mentions?|occurrences?)|x\d+)\)", re.IGNORECASE
)


@dataclass(frozen=True)
class PassageSource:
    key: str
    label: str = ""
    position: int | None = None
    edition: tuple[str, ...] = ()

    @classmethod
    def from_metadata(cls, chunk_id: str, metadata: object) -> "PassageSource":
        values = metadata if isinstance(metadata, dict) else {}

        def meta(*fields: str) -> str:
            for key in fields:
                val = values.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            return ""

        identity = meta("source_key", "source_url", "source_id")
        filename = meta("filename").replace("\\", "/").rsplit("/", 1)[-1]
        # Never put raw URL credentials, query strings, or storage keys in the output.
        label = " ".join((meta("source_title") or filename).split())[:120]
        position = values.get("chunk_index")
        edition = []
        for metadata_key in (
            "edition",
            "edition_year",
            "publication_year",
            "year",
            "version",
        ):
            value = values.get(metadata_key)
            if type(value) is int:
                value = str(value)
            if isinstance(value, str) and len(value) <= 80 and _YEAR.search(value):
                clean = " ".join(value.split())
                if re.fullmatch(r"[\w .(),/–-]+", clean):
                    edition.append(
                        f"{metadata_key.replace('_', ' ').capitalize()}: {clean}"
                    )
        return cls(
            f"source:{identity}" if identity else f"chunk:{chunk_id}",
            label,
            position if type(position) is int and position >= 0 else None,
            tuple(edition),
        )


@dataclass(frozen=True)
class _Span:
    source: int
    passage: int
    headings: tuple[str, ...]
    text: str
    intro: str
    items: tuple[str, ...]


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding | None:
    try:
        # The Docker build primes this cache; no text is sent to the tokenizer provider.
        return tiktoken.get_encoding("cl100k_base")
    except (OSError, ValueError):
        return None


def count_context_tokens(text: str) -> int:
    encoding = _encoding()
    # UTF-8 bytes conservatively bound ordinary cl100k tokens if its vocabulary
    # isn't available in an offline installation.
    return (
        len(encoding.encode_ordinary(text)) if encoding else len(text.encode("utf-8"))
    )


def _words(text: str) -> list[str]:
    terms = [
        word
        for word in _WORD.findall(_CJK.sub(" ", text.casefold()))
        if word not in _STOPWORDS
    ]
    for match in _CJK.finditer(text):
        run = match[0]
        if len(run) == 1:
            terms.append(run)
        else:
            terms.extend(run[i : i + 2] for i in range(len(run) - 1))
    return terms


def _query_terms(question: str, expand: bool) -> set[str]:
    terms = set(_words(question))
    who = bool(re.search(r"\bwho\b", question, re.IGNORECASE))
    if expand and (
        who or re.search(r"\b(?:what\s+(?:is|are)|define)\b", question, re.IGNORECASE)
    ):
        terms.update(("means", "definition"))
    if (
        expand
        and who
        and terms.intersection(
            {
                "notify",
                "notified",
                "notifies",
                "notification",
                "notifications",
                "inform",
                "informed",
                "report",
                "reported",
                "reporting",
            }
        )
    ):
        terms.update(("notify", "notification", "individuals", "media", "secretary"))
    return terms


def _scores(documents: list[str], query: set[str]) -> list[float]:
    """BM25 within a render pool, on the same tokens for query and evidence."""
    if not documents:
        return []
    tokens = [_words(document) for document in documents]
    avg_length = sum(map(len, tokens)) / len(tokens) or 1
    counts = [Counter(words) for words in tokens]
    document_freq = Counter(
        term for counts_i in counts for term in counts_i.keys() & query
    )
    idf = {
        term: math.log1p((len(tokens) - df + 0.5) / (df + 0.5))
        for term, df in sorted(document_freq.items())
    }

    def score(i: int) -> float:
        norm = 1.2 * (0.25 + 0.75 * len(tokens[i]) / avg_length)
        return sum(
            idf[term] * (2.2 * counts[i][term]) / (counts[i][term] + norm)
            for term in sorted(counts[i].keys() & idf.keys())
        )

    return [score(i) for i in range(len(tokens))]


def _rank(documents: list[str], query: set[str]) -> list[int]:
    scores = _scores(documents, query)
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def _span_scores(spans: list[_Span], query: set[str]) -> list[float]:
    section = ["\n".join((*span.headings, span.intro)) for span in spans]
    body = _scores(
        [f"{heading}\n{span.text}" for heading, span in zip(section, spans)], query
    )
    structural = _scores(section, query)
    child_scores = iter(_scores([item for span in spans for item in span.items], query))
    # A highly relevant child can lift its whole group without stripping its conditions.
    return [
        primary
        + 0.25 * structure
        + 0.35 * max((next(child_scores) for _ in span.items), default=0.0)
        for span, primary, structure in zip(spans, body, structural)
    ]


def _source_note(line: str):
    return _SOURCE_NOTE.fullmatch(line.strip())


def _citation_line(line: str) -> bool:
    line = line.strip()
    if line.startswith("[") and line.endswith("]"):
        return bool(_FR_CITATION.fullmatch(line[1:-1].strip()))
    return bool(_FR_CITATION.fullmatch(line))


def _heading(line: str) -> tuple[int, str] | None:
    if match := _HEADING.match(line):
        return len(match[1]), line.strip()
    stripped = line.strip()
    if len(stripped) <= 180 and _CFR_HEADING.match(stripped):
        return 2, stripped
    return None


def _table_at(lines: list[str], i: int) -> bool:
    if i + 1 >= len(lines) or "|" not in lines[i]:
        return False
    cells = lines[i + 1].strip().strip("|").split("|")
    return all(_TABLE_CELL.fullmatch(cell.strip()) for cell in cells)


def _blocks(text: str):
    """Yield headings, paragraphs, atomic table/fence blocks and lists of full items."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or _source_note(line) or _citation_line(line):
            i += 1
            continue
        if heading := _heading(line):
            yield "heading", heading
            i += 1
            continue
        j = i + 1
        if fence := _FENCE.match(line):
            marker = fence[1]
            while j < len(lines):
                end = lines[j].strip()
                j += 1
                if len(end) >= len(marker) and end.strip(marker[0]) == "":
                    break
            yield "atomic", "\n".join(lines[i:j])
        elif _table_at(lines, i):
            j += 1
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                j += 1
            yield "atomic", "\n".join(lines[i:j])
        elif (item := _LIST.match(line)) or _CFR_ITEM.match(line):
            cfr = item is None
            indent = len(item["indent"].expandtabs(4)) if item else 0
            match_item = _CFR_ITEM.match if cfr else _LIST.match
            starts = [i]
            while j < len(lines):
                current = lines[j]
                if not current.strip():
                    k = j + 1
                    while k < len(lines) and not lines[k].strip():
                        k += 1
                    if k == len(lines):
                        break
                    following = lines[k]
                    if (
                        not match_item(following)
                        and len(following) - len(following.lstrip()) <= indent
                    ):
                        break
                    j = k
                    continue
                if (
                    _heading(current)
                    or _table_at(lines, j)
                    or _FENCE.match(current)
                    or _source_note(current)
                    or _citation_line(current)
                ):
                    break
                match = match_item(current)
                if match and (cfr or len(match["indent"].expandtabs(4)) <= indent):
                    starts.append(j)
                if not match and (
                    _CFR_ITEM.match(current) if not cfr else _LIST.match(current)
                ):
                    break
                j += 1
            yield (
                "cfr" if cfr else "list",
                [
                    "\n".join(lines[start:end]).rstrip()
                    for start, end in zip(starts, starts[1:] + [j])
                ],
            )
        else:
            while (
                j < len(lines)
                and lines[j].strip()
                and not (
                    _heading(lines[j])
                    or _LIST.match(lines[j])
                    or _CFR_ITEM.match(lines[j])
                    or _source_note(lines[j])
                    or _citation_line(lines[j])
                    or _FENCE.match(lines[j])
                    or _table_at(lines, j)
                )
            ):
                j += 1
            yield "paragraph", "\n".join(lines[i:j]).rstrip()
        i = j


def _chunk_list(intro: str, items: list[str], target: int):
    group: list[str] = []
    cost = header_cost = count_context_tokens(intro + "\n") if intro else 0
    for item in items:
        item_cost = count_context_tokens(item + "\n")
        if group and cost + item_cost > target:
            yield intro, tuple(group)
            group, cost = [], header_cost
        group.append(item)
        cost += item_cost
    if group:
        yield intro, tuple(group)


@dataclass
class _CFRNode:
    text: str
    children: list["_CFRNode"] = field(default_factory=list)


def _cfr_level(marker: str, parents: list[tuple[int, _CFRNode]]) -> int:
    # Typical CFR nesting: (a), (1), (i), (A), (1), (i). Treat stand-alone
    # (c)/(d) as lettered siblings, not Roman numerals later in the alphabet.
    last = parents[-1][0] if parents else -1
    if marker.isdecimal():
        if last == 3 and marker == "1":
            return 4
        if last >= 4:
            nested = next(
                (node for level, node in reversed(parents) if level == 4), None
            )
            previous = _CFR_MARKER.search(nested.text) if nested else None
            if (
                previous
                and previous[1].isdecimal()
                and int(marker) == int(previous[1]) + 1
            ):
                return 4
        return 1
    if marker.isupper():
        return 3
    if _ROMAN.fullmatch(marker) and (
        len(marker) > 1
        or (marker == "i" and last in (1, 4))
        or (marker in {"v", "x"} and last in (2, 5))
    ):
        return 5 if last >= 4 else 2
    return 0


def _cfr_tree(items: list[str]) -> list[_CFRNode]:
    roots: list[_CFRNode] = []
    parents: list[tuple[int, _CFRNode]] = []
    for item in items:
        match = _CFR_ITEM.match(item)
        assert match is not None
        markers = _CFR_MARKER.findall(match["markers"])
        # Explicit chains such as (a)(1) set depth; keep the original spelling.
        level = (
            len(markers) - 1 if len(markers) > 1 else _cfr_level(markers[0], parents)
        )
        while parents and parents[-1][0] >= level:
            parents.pop()
        node = _CFRNode(item)
        siblings = parents[-1][1].children if parents else roots
        siblings.append(node)
        parents.append((level, node))
    return roots


def _cfr_chunks(intro: str, nodes: list[_CFRNode], target: int):
    leaves: list[str] = []
    for node in nodes:
        if node.children:
            yield from _chunk_list(intro, leaves, target)
            leaves = []
            prefix = "\n".join(part for part in (intro, node.text) if part)
            yield from _cfr_chunks(prefix, node.children, target)
        else:
            marker = _CFR_ITEM.match(node.text)
            contents = (
                node.text[marker.end("markers") :].lstrip() if marker else node.text
            )
            if _IMPLEMENTATION.match(contents):
                yield from _chunk_list(intro, leaves, target)
                leaves = []
                yield intro, (node.text,)
            else:
                leaves.append(node.text)
    yield from _chunk_list(intro, leaves, target)


def _passage_units(passage: str, target: int = _LIST_TARGET):
    headings: dict[int, str] = {}
    pending = ""
    had_evidence = False
    for kind, body in _blocks(passage):
        if kind in ("list", "cfr"):
            chunks = (
                _cfr_chunks(pending, _cfr_tree(body), target)
                if kind == "cfr"
                else _chunk_list(pending, body, target)
            )
            for intro, items in chunks:
                had_evidence = True
                text = "\n".join(([intro] if intro else []) + list(items))
                yield tuple(headings.values()), text, intro, items
            pending = ""
            continue
        if pending:
            had_evidence = True
            yield tuple(headings.values()), pending, "", ()
            pending = ""
        if kind == "heading":
            level, title = body
            headings = {
                depth: value for depth, value in headings.items() if depth < level
            }
            headings[level] = title
        elif kind == "paragraph" and _INTRO.search(body):
            pending = body
        else:
            had_evidence = True
            yield tuple(headings.values()), body, "", ()
    if pending:
        yield tuple(headings.values()), pending, "", ()
    elif headings and not had_evidence:
        yield (), "\n".join(headings.values()), "", ()


def _spans(
    passages: list[str], sources: dict[str, PassageSource], list_target: int
) -> tuple[list[_Span], list[str]]:
    groups: dict[str, list[tuple[str, PassageSource]]] = {}
    for i, passage in enumerate(passages):
        source = sources.get(passage, PassageSource(f"anonymous:{i}"))
        note = next(
            (match for line in passage.splitlines() if (match := _source_note(line))),
            None,
        )
        if note:
            label = " ".join(note["label"].split())[:120]
            if "://" in label:
                label = ""
            # Multiple plain-text chunks often carry the only document identity
            # in an embedded source line. Never expose its URL in the header.
            fallback = source.key.startswith(("anonymous:", "chunk:"))
            key = f"embedded:{note[0]}" if fallback else source.key
            source = PassageSource(
                key, source.label or label, source.position, source.edition
            )
        groups.setdefault(source.key, []).append((passage, source))

    spans: list[_Span] = []
    labels: list[str] = []
    seen: set[str] = set()
    passage_index = 0
    for source_index, group in enumerate(groups.values()):
        labels.append(next((source.label for _, source in group if source.label), ""))
        if all(source.position is not None for _, source in group):
            group.sort(key=lambda pair: pair[1].position)
        for passage, _ in group:
            passage_index += 1
            for headings, body, intro, items in _passage_units(passage, list_target):
                key = " ".join(body.split())
                if key and key not in seen:
                    seen.add(key)
                    spans.append(
                        _Span(source_index, passage_index, headings, body, intro, items)
                    )
    return spans, labels


def _compact_facts(lines: list[str]) -> list[str]:
    seen: set[str] = set()
    facts: list[str] = []
    for line in lines:
        # Prefixes such as [open conflict] and [superseded] remain intact.
        prefix = re.match(r"^(?:\[(?:open conflict|superseded)\] )+", line)
        start = prefix.end() if prefix else 0
        concise = line[:start] + _LABEL.sub(r"\1", line[start:])
        content, sep, suffix = concise.rstrip().rpartition(" (")
        key = " ".join(
            (content if sep and _SUPPORT_COUNT.fullmatch(suffix) else concise).split()
        )
        if key and key not in seen:
            seen.add(key)
            facts.append(concise.strip())
    return facts


def render_compact_context(
    question: str,
    passages: list[str],
    fact_lines: list[str],
    *,
    sources: dict[str, PassageSource] | None = None,
    topics: list[str] | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    expand_query: bool = True,
) -> str:
    """Budget applies to text_context, not to the underlying structured response."""
    query = _query_terms(question, expand_query)
    facts = _compact_facts(fact_lines)
    selected_facts: list[str] = []
    fact_limit = min(_FACT_BUDGET, token_budget)
    if passages:
        fact_limit = min(fact_limit, token_budget // 5)
    for i in _rank(facts, query):
        candidate = "\n".join([*selected_facts, facts[i]])
        if count_context_tokens(candidate) <= fact_limit:
            selected_facts.append(facts[i])

    # A small custom response budget can still fit a parent and a complete
    # list item rather than excluding the whole default-sized group.
    list_target = min(_LIST_TARGET, max(32, token_budget // 4))
    spans, labels = _spans(passages, sources or {}, list_target)
    edition_question = bool(_EDITION_QUERY.search(question))
    overview_question = bool(_OVERVIEW_QUERY.search(question))
    # Place small exact lines outside the body competition. Cap this lane so
    # large source sets do not crowd out the substantive evidence.
    anchors: dict[tuple[int, str], None] = {}
    if edition_question:
        for i, passage in enumerate(passages):
            source = (sources or {}).get(passage, PassageSource(f"anonymous:{i}"))
            lines = passage.splitlines()
            source_notes = [line for line in lines[12:] if _source_note(line)]
            for line in (*source.edition, source.label, *lines[:12], *source_notes):
                line = line.strip()
                note = _source_note(line)
                if note:
                    line = note["label"].strip()
                title = line == source.label or _heading(line) or note
                if (
                    len(line) <= 200
                    and _YEAR.search(line)
                    and "://" not in line
                    and (
                        title
                        or line in source.edition
                        or _EDITION_LINE.match(line)
                        or _EDITION_QUERY.search(line)
                    )
                ):
                    if (
                        line in source.edition
                        and source.label
                        and "://" not in source.label
                    ):
                        line = f"{source.label} — {line}"[:200]
                    anchors.setdefault((i, line), None)
    if overview_question:

        def singular(word: str) -> str:
            return word.removesuffix("s") if len(word) > 4 else word

        overview_terms = {singular(term) for term in query}
        for i, passage in enumerate(passages):
            for heading_line in passage.splitlines():
                heading = _heading(heading_line)
                if not heading:
                    continue
                _, title = heading
                if len(title) <= 180 and overview_terms.intersection(
                    singular(word) for word in _words(title)
                ):
                    anchors.setdefault((i, title), None)
    outline: list[str] = []
    outline_limit = min(220, token_budget // 10)
    for _, line in anchors:
        if (
            line not in outline
            and count_context_tokens("\n".join([*outline, line])) <= outline_limit
        ):
            outline.append(line)
    scores = _span_scores(spans, query)
    priority = [(-score, i) for i, score in enumerate(scores)]
    heapify(priority)
    bonus = max(scores, default=0.0) * 0.08
    boosted: set[int] = set()
    visited: set[int] = set()
    chosen: list[int] = []

    def assemble(indices: list[int]) -> str:
        blocks = ["\n".join(selected_facts)] if selected_facts else []
        if outline:
            blocks.append("[source excerpts]\n" + "\n".join(outline))
        active = None
        previous: tuple[str, ...] = ()
        for index in sorted(indices):
            span = spans[index]
            lines = []
            if span.source != active:
                active = span.source
                label = labels[active]
                lines.append(f"[source {active + 1}]" + (f" {label}" if label else ""))
                previous = ()
            shared = 0
            for old, new in zip(previous, span.headings):
                if old != new:
                    break
                shared += 1
            lines.extend(span.headings[shared:])
            lines.append(span.text)
            previous = span.headings
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    current = assemble([])
    while priority:
        _, i = heappop(priority)
        if i in visited:
            continue
        visited.add(i)
        # Reject obviously oversized spans before repeatedly encoding the joined output.
        if count_context_tokens(spans[i].text) > token_budget:
            continue
        candidate = assemble([*chosen, i])
        if count_context_tokens(candidate) <= token_budget:
            chosen.append(i)
            current = candidate
            if scores[i] > 0 and bonus:
                for adjacent in (i - 1, i + 1):
                    if (
                        0 <= adjacent < len(spans)
                        and adjacent not in visited
                        and adjacent not in boosted
                        and spans[adjacent].passage == spans[i].passage
                    ):
                        boosted.add(adjacent)
                        heappush(priority, (-(scores[adjacent] + bonus), adjacent))
    for topic in topics or ():
        candidate = f"{current}\n\n{topic}" if current else topic
        if count_context_tokens(candidate) <= token_budget:
            current = candidate
    return current
