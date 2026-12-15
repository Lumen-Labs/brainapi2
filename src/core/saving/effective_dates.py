"""Conservative, evidence-grounded valid-time stamps for opt-in ingestion."""

from __future__ import annotations

import calendar
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

from src.core.saving.validity import (
    RECORDED_AT,
    VALID_FROM,
    format_instant,
    parse_instant,
)

FLAG = "INGEST_EFFECTIVE_DATES_ENABLED"
START_KEYS = (VALID_FROM, "valid_at", "valid_at_precision", "valid_at_source")
_MONTH = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_YEAR = r"[12]\d{3}"
_DAY = rf"(?:{_YEAR}-\d{{2}}-\d{{2}}|(?:{_MONTH}) +\d{{1,2}},? +{_YEAR}|\d{{1,2}} +(?:{_MONTH}) +{_YEAR})"
_DATE = (
    rf"{_DAY}|{_YEAR}-\d{{2}}|(?:{_MONTH}) +{_YEAR}|{_YEAR}|"
    r"today|tomorrow|yesterday|(?:in +\d{1,4} +days?|\d{1,4} +days? +ago)|"
    r"(?:last|next) +(?:month|year)"
)
_END = r"(?=$|[\s,.)])"
_CUE = (
    r"\b(?:effective(?:\s+date)?|"
    r"valid\s+from|appl(?:ies|y)\s+(?:from|starting)|"
    r"(?:is\s+in\s+force|is\s+valid|appl(?:ies|y))\s+as\s+of|"
    r"(?:takes?|took)\s+effect)"
    r"\s*[:=]?\s*(?:(?:from|on|in|as\s+of)\s+)?"
)
_EFFECTIVE = re.compile(
    rf"(?:{_CUE}(?P<date>{_DATE}){_END}|"
    rf"^\s*as\s+of\s+(?P<lead_date>{_DATE})(?=\s*,))",
    re.IGNORECASE,
)
_ABSOLUTE_MONTH_DATE = re.compile(
    # Remove only the calendar use of May from modal-uncertainty analysis.
    rf"\b(?:May +(?:\d{{1,2}},? +{_YEAR}|{_YEAR})|\d{{1,2}} +May +{_YEAR}){_END}",
    re.IGNORECASE,
)
_DATE_ALTERNATIVE = re.compile(
    rf"\s*(?:(?:\bor|\band)(?:\s+(?:on|in))?\b|[-–—]|\bto\b)\s*({_DATE}){_END}",
    re.IGNORECASE,
)
_EVENT = re.compile(
    rf"\b(?:occurred|happened|launched|joined|left|moved|began|started|ended|closed|signed|released)"
    rf"\b[^;:!]{{0,150}}?\b(?:on|in)\s+(?P<date>{_DATE}){_END}",
    re.IGNORECASE,
)
_WHOLE_DATE = re.compile(rf"(?:{_DAY})", re.IGNORECASE)
_MONTH_NAMES = {
    name.lower()[:3]: idx for idx, name in enumerate(calendar.month_name) if name
}
_SCOPE = re.compile(
    rf"(?im)^\s*(?:document\s+)?effective\s+date\s*:\s*({_DATE})\s*\.?\s*$"
)
_ANCHOR = re.compile(rf"(?im)^\s*(?:document|session)\s+date\s*:\s*({_DAY})\s*$")
_UNCERTAIN = re.compile(
    r"\b(?:not|never|might|may|could|if|proposed|tentative(?:ly)?|"
    r"expected|planned|scheduled|hypothetical|example)\b",
    re.IGNORECASE,
)
_CLAUSE = re.compile(r"\r?\n+|;\s*|(?<=[.!?])\s+")


@dataclass(frozen=True)
class EffectiveDate:
    value: str
    precision: str
    # For coarse evidence the public validity filter only admits the fact
    # when the entire stated time period has elapsed. Do not invent its start.
    safe_from: datetime
    clear_effective_cue: bool = field(default=False, compare=False)


def enabled() -> bool:
    return os.getenv(FLAG) == "1"


INGEST_REFERENCE = "_effective_ingest_reference"
COARSE_PRECISIONS = frozenset({"month", "year"})
REVISION_HINT = (
    "If the date is only a month or year, provide an exact meta_keys.valid_at. "
    "Otherwise read the current source and retry with newer provenance or, after review, "
    "resubmit the same source_id with revision_override=true."
)


def utc_now() -> datetime:
    # Ordering corrections submitted in the same second needs subsecond precision.
    return datetime.now(UTC)


def with_ingest_reference(payload: dict, reference: str | None = None) -> dict:
    """Assign once, when an internal dispatch intent or task is created."""
    if not enabled() or payload.get(INGEST_REFERENCE):
        return payload
    accepted = parse_instant(reference) or utc_now()
    return {**payload, INGEST_REFERENCE: accepted.isoformat().replace("+00:00", "Z")}


def stamp_dispatch(message: dict) -> dict:
    if message.get("kind") in {"file_discovery", "url_discovery"}:
        return message
    payload = message.get("payload")
    return (
        {**message, "payload": with_ingest_reference(payload)}
        if isinstance(payload, dict)
        else message
    )


def _known_day(raw: object) -> datetime | None:
    if isinstance(raw, str) and (
        _WHOLE_DATE.fullmatch(raw.strip())
        or re.match(rf"^{_YEAR}-\d{{2}}-\d{{2}}T", raw.strip())
    ):
        return parse_instant(raw)
    return None


def reference_date(text: str, metadata: Mapping | None = None) -> datetime | None:
    headers = set(_ANCHOR.findall(text))
    possibilities = [
        *(f for value in headers if (f := _known_day(value))),
        *(
            f
            for key in ("document_date", "session_date")
            if (f := _known_day((metadata or {}).get(key)))
        ),
    ]
    days = {value.date() for value in possibilities}
    if len(days) != 1:
        return None
    d = days.pop()
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def _parsed_date(raw: str, anchor: datetime | None) -> EffectiveDate | None:
    raw = raw.strip().lower()
    try:
        if _WHOLE_DATE.fullmatch(raw):
            day = parse_instant(raw)
            if day is not None:
                return EffectiveDate(day.date().isoformat(), "day", day)
            return None
        if re.fullmatch(_YEAR, raw):
            year = int(raw)
            return EffectiveDate(raw, "year", datetime(year + 1, 1, 1, tzinfo=UTC))
        if match := re.fullmatch(rf"({_YEAR})-(\d{{2}})", raw):
            year, month = map(int, match.groups())
        elif match := re.fullmatch(rf"({_MONTH}) +({_YEAR})", raw, re.IGNORECASE):
            year, month = int(match[2]), _MONTH_NAMES[match[1][:3]]
        elif anchor is None:
            return None
        elif raw in {"last year", "next year"}:
            year = anchor.year + (-1 if raw == "last year" else 1)
            return EffectiveDate(
                str(year), "year", datetime(year + 1, 1, 1, tzinfo=UTC)
            )
        elif raw in {"last month", "next month"}:
            year, month = divmod(
                anchor.year * 12
                + anchor.month
                - 1
                + (-1 if raw == "last month" else 1),
                12,
            )
            month += 1
        else:
            offsets = {"yesterday": -1, "today": 0, "tomorrow": 1}
            if raw in offsets:
                days = offsets[raw]
            elif match := re.fullmatch(r"(?:in +(\d+) +days?|(\d+) +days? +ago)", raw):
                days = int(match[1]) if match[1] else -int(match[2])
            else:
                return None
            day = anchor + timedelta(days=days)
            return EffectiveDate(day.date().isoformat(), "day", day)
        if not 1 <= month <= 12:
            return None
        next_year, next_month = divmod(year * 12 + month, 12)
        return EffectiveDate(
            f"{year:04d}-{month:02d}",
            "month",
            datetime(next_year, next_month + 1, 1, tzinfo=UTC),
        )
    except (ValueError, KeyError, OverflowError):
        return None


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _contains(clause: str, label: str) -> bool:
    needle = _normalized(label)
    return bool(needle and f" {needle} " in f" {clause} ")


def _unique_date(dates) -> EffectiveDate | None:
    chosen = None
    for date in dates:
        if chosen is not None and date != chosen:
            return None
        if chosen is None or date.clear_effective_cue:
            chosen = date
    return chosen


class EffectiveEvidence:
    def __init__(self, text: str, metadata: Mapping | None = None) -> None:
        anchor = reference_date(text, metadata)
        header_dates = _SCOPE.findall(text)
        self.scope = (
            _parsed_date(header_dates[0], anchor) if len(header_dates) == 1 else None
        )
        if self.scope:
            self.scope = replace(self.scope, clear_effective_cue=True)
        self.clauses = []
        self.source_normalized = _normalized(text)
        for clause in _CLAUSE.split(text):
            if not clause.strip() or re.match(
                r"^\s*(?:(?:document|session)\s+date|document id|statement id|title|clause)\s*:",
                clause,
                re.IGNORECASE,
            ):
                continue
            candidates: set[EffectiveDate] = set()
            matches = list(_EFFECTIVE.finditer(clause))
            clear_cue = bool(matches)
            if not matches:
                matches = list(_EVENT.finditer(clause))
            uncertainty_text = _ABSOLUTE_MONTH_DATE.sub(" ", clause)
            if not _UNCERTAIN.search(uncertainty_text) and not any(
                _DATE_ALTERNATIVE.match(clause, m.end()) for m in matches
            ):
                for match in matches:
                    raw = match["date"] or match.groupdict().get("lead_date")
                    if parsed := _parsed_date(raw, anchor):
                        candidates.add(replace(parsed, clear_effective_cue=clear_cue))
            self.clauses.append((_normalized(clause), candidates))

    def for_passage(self) -> EffectiveDate | None:
        # Never use an early dated sentence to backdate a mixed source chunk.
        if self.scope and all(
            not dates or dates == {self.scope} for _, dates in self.clauses
        ):
            return self.scope
        if len(self.clauses) != 1:
            return None
        candidates = self.clauses[0][1]
        return next(iter(candidates)) if len(candidates) == 1 else None

    def for_fact(self, relationship) -> EffectiveDate | None:
        tail, tip = relationship.tail, relationship.tip
        names = [tail.name or "", tip.name or ""]
        description = getattr(relationship, "description", None) or ""
        span = str((relationship.properties or {}).get("source_span") or "").strip()
        quote = _normalized(span)
        if len(quote) >= 15 and _contains(self.source_normalized, quote):
            # Architect offsets can be scoped to a planner segment, not the
            # original document. Require the supplied verbatim span in that
            # original source before treating it as evidence.
            bound = [
                date
                for clause, dates in self.clauses
                if _contains(clause, quote)
                for date in dates
            ]
            if bound:
                return _unique_date(bound)
        candidates = []
        for clause, dates in self.clauses:
            if all(_contains(clause, name) for name in names) or (
                len(_normalized(description)) >= 15 and _contains(clause, description)
            ):
                candidates.extend(dates)
        if candidates:
            return _unique_date(candidates)
        # A document-wide, standalone effective header only applies if no
        # separate effective date contradicts its scope.
        return self.scope if self.scope and self.for_passage() == self.scope else None


def apply_effective_stamp(
    mapping: Mapping | None,
    *,
    source_timestamp: str | None,
    recorded_at: str,
    extracted: EffectiveDate | None = None,
    document_valid_at: object = None,
) -> dict:
    props = dict(mapping or {})
    old_attrs = {key: props.pop(key, None) for key in START_KEYS}
    # These provenance labels are engine-owned. Caller-provided labels cannot
    # turn an explicit stamp into an "extracted" or observed-at-ingest stamp.
    before_source = (
        extracted and extracted.precision == "day" and extracted.clear_effective_cue
    )
    for raw, source in (
        (old_attrs["valid_at"], "explicit"),
        (old_attrs[VALID_FROM], "explicit"),
        (document_valid_at, "explicit"),
        (None if before_source else source_timestamp, "source_timestamp"),
    ):
        parsed = _parsed_date(raw, None) if isinstance(raw, str) else None
        dt = parsed.safe_from if parsed else parse_instant(raw)
        if dt is not None:
            props.update(
                valid_at=parsed.value if parsed else format_instant(dt),
                valid_from=format_instant(dt),
                valid_at_precision=parsed.precision if parsed else "instant",
                valid_at_source=source,
            )
            break
    else:
        if extracted is not None:
            props.update(
                valid_at=extracted.value,
                valid_from=format_instant(extracted.safe_from),
                valid_at_precision=extracted.precision,
                valid_at_source="extracted",
            )
        else:
            props.update(
                valid_at=recorded_at,
                valid_from=recorded_at,
                valid_at_precision="instant",
                valid_at_source="ingest_fallback",
            )
    props.setdefault(RECORDED_AT, recorded_at)
    return props
