"""Lossy display-only rendering for context retrieval. No retrieval or model calls."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

DEFAULT_TOKEN_BUDGET = 3000
_FACT_BUDGET = 600
_LIST_TARGET = 700
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+\S")
_LIST = re.compile(r"^(?P<indent>[ \t]*)(?:[-+*]|\d{1,9}[.)])[ \t]+\S")
_TABLE_CELL = re.compile(r":?-{3,}:?")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_INTRO = re.compile(
    r"(?::|\b(?:as follows|the following|are listed below)\.?)[ \t]*$", re.IGNORECASE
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

    @classmethod
    def from_metadata(cls, chunk_id: str, metadata: object) -> "PassageSource":
        values = metadata if isinstance(metadata, dict) else {}

        def meta(*fields: str) -> str:
            for field in fields:
                val = values.get(field)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            return ""

        identity = meta("source_key", "source_url", "source_id")
        filename = meta("filename").replace("\\", "/").rsplit("/", 1)[-1]
        # Never put raw URL credentials, query strings, or storage keys in the output.
        label = " ".join((meta("source_title") or filename).split())[:120]
        position = values.get("chunk_index")
        return cls(
            f"source:{identity}" if identity else f"chunk:{chunk_id}",
            label,
            position if type(position) is int and position >= 0 else None,
        )


@dataclass(frozen=True)
class _Span:
    source: int
    headings: tuple[str, ...]
    text: str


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
    return _WORD.findall(text.casefold())


def _query_terms(question: str, expand: bool) -> set[str]:
    terms = set(_words(question))
    if expand and (
        "who" in terms
        or re.search(r"\b(?:what\s+(?:is|are)|define)\b", question, re.IGNORECASE)
    ):
        terms.update(("means", "definition"))
    if expand and "who" in terms and terms.intersection({"notify", "inform", "report"}):
        terms.update(("notify", "notification", "individuals", "media", "secretary"))
    return terms


def _rank(documents: list[str], query: set[str]) -> list[int]:
    """BM25 over this render pool; stable tie-break by input position."""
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

    return sorted(range(len(tokens)), key=lambda i: (-score(i), i))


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
        if not line.strip():
            i += 1
            continue
        if _HEADING.match(line):
            yield "heading", line.strip()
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
        elif item := _LIST.match(line):
            indent = len(item["indent"].expandtabs(4))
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
                        not _LIST.match(following)
                        and len(following) - len(following.lstrip()) <= indent
                    ):
                        break
                    j = k
                    continue
                if (
                    _HEADING.match(current)
                    or _table_at(lines, j)
                    or _FENCE.match(current)
                ):
                    break
                match = _LIST.match(current)
                if match and len(match["indent"].expandtabs(4)) <= indent:
                    starts.append(j)
                j += 1
            yield (
                "list",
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
                    _HEADING.match(lines[j])
                    or _LIST.match(lines[j])
                    or _FENCE.match(lines[j])
                    or _table_at(lines, j)
                )
            ):
                j += 1
            yield "paragraph", "\n".join(lines[i:j]).rstrip()
        i = j


def _chunk_list(intro: str, items: list[str]):
    group: list[str] = []
    cost = header_cost = count_context_tokens(intro + "\n") if intro else 0
    for item in items:
        item_cost = count_context_tokens(item + "\n")
        if group and cost + item_cost > _LIST_TARGET:
            yield "\n".join(([intro] if intro else []) + group)
            group, cost = [], header_cost
        group.append(item)
        cost += item_cost
    if group:
        yield "\n".join(([intro] if intro else []) + group)


def _passage_units(passage: str):
    headings: dict[int, str] = {}
    pending = ""
    had_evidence = False
    for kind, body in _blocks(passage):
        if kind == "list":
            for chunk in _chunk_list(pending, body):
                had_evidence = True
                yield tuple(headings.values()), chunk
            pending = ""
            continue
        if pending:
            had_evidence = True
            yield tuple(headings.values()), pending
            pending = ""
        if kind == "heading":
            level = len(body.split(maxsplit=1)[0])
            headings = {
                depth: value for depth, value in headings.items() if depth < level
            }
            headings[level] = body
        elif kind == "paragraph" and _INTRO.search(body):
            pending = body
        else:
            had_evidence = True
            yield tuple(headings.values()), body
    if pending:
        yield tuple(headings.values()), pending
    elif headings and not had_evidence:
        # A source passage can be just a heading. Retain its text as evidence.
        yield (), "\n".join(headings.values())


def _spans(
    passages: list[str], sources: dict[str, PassageSource]
) -> tuple[list[_Span], list[str]]:
    groups: dict[str, list[tuple[str, PassageSource]]] = {}
    for i, passage in enumerate(passages):
        source = sources.get(passage, PassageSource(f"anonymous:{i}"))
        groups.setdefault(source.key, []).append((passage, source))

    spans: list[_Span] = []
    labels: list[str] = []
    seen: set[str] = set()
    for source_index, group in enumerate(groups.values()):
        labels.append(next((source.label for _, source in group if source.label), ""))
        if all(source.position is not None for _, source in group):
            group.sort(key=lambda pair: pair[1].position)
        for passage, _ in group:
            for headings, body in _passage_units(passage):
                key = " ".join(body.split())
                if key and key not in seen:
                    seen.add(key)
                    spans.append(_Span(source_index, headings, body))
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

    spans, labels = _spans(passages, sources or {})
    rank = _rank(["\n".join((*span.headings, span.text)) for span in spans], query)
    chosen: list[int] = []

    def assemble(indices: list[int]) -> str:
        blocks = ["\n".join(selected_facts)] if selected_facts else []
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
    for i in rank:
        # Reject obviously oversized spans before repeatedly encoding the joined output.
        if count_context_tokens(spans[i].text) > token_budget:
            continue
        candidate = assemble([*chosen, i])
        if count_context_tokens(candidate) <= token_budget:
            chosen.append(i)
            current = candidate
    for topic in topics or ():
        candidate = f"{current}\n\n{topic}" if current else topic
        if count_context_tokens(candidate) <= token_budget:
            current = candidate
    return current
