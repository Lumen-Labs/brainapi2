"""Conservative, recall-only numeric evidence buckets; no inference calls."""

from __future__ import annotations

import re
from typing import Literal

NUMBER = re.compile(
    r"(?<![\w.])v?[-+−]?(?:\d{1,3}(?:[,\u202f\u00a0]\d{3})+|\d+)"
    r"(?:[.,]\d{1,2}(?!\d)|\.\d+)?"
)
_AS_OF_SUFFIX = re.compile(r"\bas of \d{4}-\d{2}-\d{2}\b")
_TEMPLATE = re.compile(
    r"^\s*(?:what\s+do\s+we\s+(?:know|have)\s+about|tell\s+me\s+about)\b[\s,:-]*"
)
_WINDOW_SUFFIX = re.compile(
    r"\b(?:(?:in|over|within|during)\s+(?:the\s+)?(?:(?:last|past|next|previous)\s+)?|"
    r"(?:last|past|next|previous)\s+)\d+\s+(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)"
    r" ?[?!.]*\Z"
)
_CURRENCY_CODES = (
    "usd|eur|gbp|cad|aud|jpy|chf|inr|dollars?|euros?|pounds?|francs?|yen|rupees?"
)
_CURRENCY_BEFORE = re.compile(rf"(?:([$€£¥₹])|\b({_CURRENCY_CODES}))\Z")
_CURRENCY_AFTER = re.compile(rf"^ ?({_CURRENCY_CODES})\b")
_CURRENCIES = {
    "$": "usd",
    "dollar": "usd",
    "dollars": "usd",
    "€": "eur",
    "euro": "eur",
    "euros": "eur",
    "£": "gbp",
    "pound": "gbp",
    "pounds": "gbp",
    "¥": "jpy",
    "yen": "jpy",
    "franc": "chf",
    "francs": "chf",
    "₹": "inr",
    "rupee": "inr",
    "rupees": "inr",
}
_PERCENT = re.compile(r"^ ?(?:%|percent\b|per cent\b)")
_UNIT = re.compile(
    r"^(?: ?-)? ?(° ?[cf]\b|(?:mm|cm|m|km|mg|g|kg|lb|lbs|ml|l|mls|"
    r"meters?|metres?|kilometers?|kilometres?|grams?|kilograms?|liters?|litres?|"
    r"miles?|feet|foot|inches?|oz|seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"ms|sec|min|hrs?|bytes?|[kmgt]b|[kmgt]ib|hz|khz|mhz|ghz|watts?|kw|kwh|volts?|amps?)\b)"
)
_UNIT_ALIASES = {
    "meters": "m",
    "meter": "m",
    "metres": "m",
    "metre": "m",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "gram": "g",
    "grams": "g",
    "kilogram": "kg",
    "kilograms": "kg",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "mls": "ml",
    "lbs": "lb",
    "feet": "foot",
    "inches": "inch",
    "sec": "second",
    "min": "minute",
    "hr": "hour",
    "hrs": "hour",
}
_PLURAL_UNITS = {
    "miles",
    "seconds",
    "minutes",
    "hours",
    "days",
    "weeks",
    "months",
    "years",
    "bytes",
    "watts",
    "volts",
    "amps",
}
_TIME = re.compile(
    r"^(?: ?-)? ?(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b"
)
_RELATIVE_BEFORE = re.compile(
    r"\b(?:last|past|previous|next|following|within|over|in)\Z"
)
_AGO = re.compile(r"^\s+ago\b")
_LAYOUT_BEFORE = re.compile(
    r"\b(?:top|first|last|next|list|name|give|provide|show|summari[sz]e|enumerate|"
    r"ticket|case|invoice|item|page|row|section|figure)(?: (?:the|me|us)){0,2}\Z"
)
_LAYOUT_AFTER = re.compile(r"^ (?:results|items|examples|bullets|points|matches)\b")
_ATTR_BEFORE = re.compile(
    rf"\b(price|cost|plan|version|date|tier)(?: (?:is|was|at|of)\b| ?[:=#]){{0,2}}"
    rf"(?: ?(?:[$€£¥₹]|\b(?:{_CURRENCY_CODES})\b))?\Z"
)
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_MONTH_BEFORE = re.compile(rf"\b({_MONTH})\.?\Z")
_MONTH_AFTER = re.compile(rf"^(?:st|nd|rd|th)? (?:of )?({_MONTH})\b")
_MONTH_NUMBERS = {
    name: str(i)
    for i, name in enumerate(
        [
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec",
        ],
        start=1,
    )
}
_COUNT_NOUN = re.compile(
    r"^(?: ?[-–‑])? ?(seats?|users?|licen[cs]es?|members?|agents?|units?)\b"
)
_REQUESTS_PER_MINUTE = re.compile(
    r"^(?: ?[-–‑])? ?requests?(?: ?/ ?| per )(?:min|minutes?)\b"
)
_CLOCK = re.compile(
    r"(?<![\w.:])(?:"
    r"(?P<h12>0?[1-9]|1[0-2])(?::(?P<m12>[0-5]\d))?\s*(?P<half>[ap])\.?m\b"
    r"|(?P<h24>[01]?\d|2[0-3]):(?P<m24>[0-5]\d)(?!\s*[ap]\.?m\b)"
    r")(?![\w:])"
)
_COUNT_BEFORE = re.compile(
    r"\b(?:counted|catalogu?ed|logged|tallied|measured|weighed|recorded|enumerated)\Z"
)
_COUNT_AFTER = re.compile(r"^ (?:[a-z]+ ){0,2}([a-z]{3,}s)\b")
_ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_CONTEXT_CHARS = 48
_YEAR = re.compile(r"(?:19|20)\d{2}")


def without_as_of(text: str) -> str:
    return _AS_OF_SUFFIX.sub("", text.casefold())


def strip_template(text: str) -> str:
    return _TEMPLATE.sub("", text.casefold(), count=1)


def lexical_query(text: str) -> str:
    # A terminal horizon is not wording we require in an answer. Its numeral
    # still participates in the independent rank-only number parser.
    return _WINDOW_SUFFIX.sub("", strip_template(" ".join(text.split())))


def _canonical_number(token: str) -> str:
    token = token.removeprefix("v").replace("\u202f", "").replace("\u00a0", "")
    if "," in token:
        token = (
            token.replace(",", "")
            if re.search(r",\d{3}(?:[,.]|$)", token)
            else token.replace(",", ".")
        )
    negative = token.startswith(("-", "−"))
    whole, _, fraction = token.lstrip("-+−").partition(".")
    fraction = fraction.rstrip("0")
    number = (whole.lstrip("0") or "0") + ("." + fraction if fraction else "")
    return ("-" if negative and number != "0" else "") + number


def _currency(before: str, after: str) -> str | None:
    prefix = _CURRENCY_BEFORE.search(before)
    suffix = _CURRENCY_AFTER.match(after)
    if prefix:
        marker = prefix[1] or prefix[2]
    elif suffix:
        marker = suffix[1]
    else:
        return None
    return "currency:" + _CURRENCIES.get(marker, marker)


def _numeric_slot(
    before: str, after: str, raw: str, value: str, iso_slot: str | None
) -> str | None:
    time_unit = _TIME.match(after)
    if (
        _LAYOUT_BEFORE.search(before)
        or _LAYOUT_AFTER.match(after)
        or (
            time_unit
            and (
                _RELATIVE_BEFORE.search(before) or _AGO.match(after[time_unit.end() :])
            )
        )
    ):
        return None
    if iso_slot:
        return iso_slot
    month = _MONTH_BEFORE.search(before) or _MONTH_AFTER.match(after)
    if month and len(value) <= 2 and value.isdecimal() and 1 <= int(value) <= 31:
        return "date-day"
    attr = _ATTR_BEFORE.search(before)
    if attr and attr[1] == "date" and _YEAR.fullmatch(raw):
        return "date-year"
    if attr:
        return "attribute:" + ("price" if attr[1] == "cost" else attr[1])
    if raw.startswith("v"):
        return "attribute:version"
    currency = _currency(before, after)
    if currency:
        return currency
    if _PERCENT.match(after):
        return "percent"
    if _REQUESTS_PER_MINUTE.match(after):
        return "rate:requests/min"
    count = _COUNT_NOUN.match(after)
    if count:
        noun = count[1].removesuffix("s")
        return "count:" + ("license" if noun == "licence" else noun)
    unit = _UNIT.match(after)
    if unit:
        name = unit[1].replace(" ", "")
        return "unit:" + _UNIT_ALIASES.get(
            name, name[:-1] if name in _PLURAL_UNITS else name
        )
    counted = _COUNT_AFTER.match(after) if _COUNT_BEFORE.search(before) else None
    if counted:
        return "count:" + counted[1][:-1]
    if _YEAR.fullmatch(raw) and not re.match(r"[a-z0-9]", after):
        return "date-year"
    return None


def number_anchors(text: str) -> tuple[dict[str, set[str]], set[str]]:
    """Return explicit values by recognized slot, plus unbound/rank-only values."""
    # Collapse long runs without touching a single narrow/nonbreaking space
    # used as a numeric thousands separator. Derive offsets afterwards.
    text = re.sub(r"\s{2,}", " ", without_as_of(text))
    date_slots = {
        date.start(index): label
        for date in _ISO_DATE.finditer(text)
        for index, label in enumerate(("date-year", "date-month", "date-day"), start=1)
    }
    constraints: dict[str, set[str]] = {}
    soft: set[str] = set()
    # Read a clock as one value rather than treating its hour and minute as
    # unrelated numerals. Preserve offsets for date and nearby noun parsing.
    clock_digits = set()
    for clock in _CLOCK.finditer(text):
        if clock["half"]:
            hour = int(clock["h12"]) % 12 + (12 if clock["half"] == "p" else 0)
            minute = int(clock["m12"] or "0")
        else:
            hour, minute = int(clock["h24"]), int(clock["m24"])
        constraints.setdefault("time:clock", set()).add(f"{hour:02}:{minute:02}")
        clock_digits.update(
            index
            for index in range(clock.start(), clock.end())
            if text[index].isdecimal()
        )
    for match in NUMBER.finditer(text):
        if match.start() in clock_digits:
            continue
        value = _canonical_number(match.group())
        start, end = match.span()
        before = " ".join(text[max(0, start - _CONTEXT_CHARS):start].split())
        tail = text[end:end + _CONTEXT_CHARS]
        after = (" " if tail[:1].isspace() else "") + " ".join(tail.split())
        iso_slot = date_slots.get(match.start())
        slot = _numeric_slot(before, after, match.group(), value, iso_slot)
        if slot == "date-day" and iso_slot is None:
            month = _MONTH_BEFORE.search(before) or _MONTH_AFTER.match(after)
            if month:
                constraints.setdefault("date-month", set()).add(
                    _MONTH_NUMBERS[month[1][:3]]
                )
        if slot is None:
            soft.add(value)
        else:
            constraints.setdefault(slot, set()).add(value)
    return constraints, soft


def constraint_state(
    expected: dict[str, set[str]], actual: dict[str, set[str]]
) -> Literal["match", "missing", "conflict"]:
    """Reject explicit same-slot conflicts, not missing or other-slot values."""
    complete = bool(expected)
    for slot, needed in expected.items():
        seen = actual.get(slot, set())
        if seen and not (seen & needed):
            return "conflict"
        complete &= needed <= seen
    return "match" if complete else "missing"
