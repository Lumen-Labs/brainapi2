"""Keep stated numeric literals on facts and distinguish counter-values."""

from __future__ import annotations

import math
import re
from typing import Any

_DATE_RE = re.compile(
    r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"(?:[T\s]\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?\b"
    r"|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{4}\b"
)
_STATED_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9.])"
    r"(?P<num>\d{1,3}(?:[.,']\d{3})+(?:[.,]\d+)?|\d+[.,]\d+|\d+)"
    r"(?:\s*(?P<suffix>mn\b|[kKmMbB]\b|[Mm]illion|[Bb]illion|[Tt]housand))?"
    r"(?![A-Za-z0-9.])"
)
_VERSION_PREFIX_RE = re.compile(
    r"^(?:v|x|ver|version|rev|gen|generation|model|q[1-4])$",
    re.IGNORECASE,
)
_MIXED_CASE_RE = re.compile(r"[A-Z].*[a-z]|[a-z].*[A-Z]")
_UNIT_RE = re.compile(
    r"^(?:eur|usd|gbp|jpy|cny|chf|sek|nok|dkk|cad|aud|inr|kg|km|lb|lbs|oz|"
    r"m|mm|cm|meters?|metres?|"
    r"ms|msec|milliseconds?|us|ns|secs?|seconds?|mins?|minutes?|hrs?|hours?|"
    r"g|mg|"
    r"%|percent|units?|people|employees?)$",
    re.IGNORECASE,
)
_STANDARD_ID_PREFIXES = frozenset(
    {"ISO", "IEC", "EN", "DIN", "SOC", "PCI", "RFC", "IEEE"}
)
_STANDARD_ID_RE = re.compile(
    r"\b(?:ISO|IEC|EN|DIN|SOC|PCI|RFC|IEEE)[\s\-]*\d",
    re.IGNORECASE,
)
_TOKEN_SPLIT_RE = re.compile(r"\s+")
_HINT_TOKEN_RE = re.compile(r"[$€£¥]|[A-Za-z]+")
_SKIP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "per",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)
_CURRENCY_HINTS = frozenset(
    {
        "$",
        "€",
        "£",
        "¥",
        "aud",
        "cad",
        "chf",
        "cny",
        "dkk",
        "dollar",
        "dollars",
        "eur",
        "euro",
        "euros",
        "gbp",
        "inr",
        "jpy",
        "nok",
        "pound",
        "pounds",
        "sek",
        "usd",
        "yen",
        "yuan",
    }
)
_COUNT_NOUNS = frozenset(
    {
        "count",
        "customer",
        "customers",
        "downloads",
        "earnings",
        "employee",
        "employees",
        "headcount",
        "income",
        "people",
        "price",
        "prices",
        "profit",
        "profits",
        "revenue",
        "revenues",
        "sales",
        "share",
        "shares",
        "staff",
        "subscriber",
        "subscribers",
        "turnover",
        "unit",
        "units",
        "user",
        "users",
        "valuation",
        "views",
    }
)
_MONEY_VERBS = frozenset(
    {
        "cost",
        "costs",
        "earned",
        "priced",
        "raised",
        "sold",
        "valued",
        "worth",
    }
)
_LENGTH_HINTS = frozenset(
    {
        "cm",
        "deep",
        "depth",
        "distance",
        "foot",
        "feet",
        "ft",
        "height",
        "high",
        "in",
        "inch",
        "inches",
        "km",
        "length",
        "long",
        "m",
        "meter",
        "meters",
        "metre",
        "metres",
        "mi",
        "mile",
        "miles",
        "mm",
        "short",
        "tall",
        "wide",
        "width",
        "yd",
        "yard",
        "yards",
    }
)
_MEASUREMENT_UNITS = frozenset(
    {
        "cm",
        "g",
        "hour",
        "hours",
        "hr",
        "hrs",
        "kg",
        "km",
        "lb",
        "lbs",
        "m",
        "meter",
        "meters",
        "metre",
        "metres",
        "mg",
        "min",
        "mins",
        "minute",
        "minutes",
        "mm",
        "ms",
        "msec",
        "millisecond",
        "milliseconds",
        "ns",
        "oz",
        "s",
        "sec",
        "secs",
        "second",
        "seconds",
        "us",
        "µs",
    }
)
_UNAMBIGUOUS_SCALE = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "million": 1_000_000.0,
    "b": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
}
_MILLION_SUFFIXES = frozenset({"m", "mn"})


def _adjacent_token(text: str, index: int, *, forward: bool) -> str:
    if forward:
        remnant = text[index:].lstrip(" \t,;:()[]{}\"'")
    else:
        remnant = text[:index].rstrip(" \t,;:()[]{}\"'")
    if not remnant:
        return ""
    parts = _TOKEN_SPLIT_RE.split(remnant)
    if not parts:
        return ""
    return parts[0] if forward else parts[-1]


def _is_standard_identifier_prefix(token: str) -> bool:
    cleaned = (token or "").strip(" -_").upper()
    return cleaned in _STANDARD_ID_PREFIXES


def looks_like_standard_identifier(text: str | None) -> bool:
    return bool(_STANDARD_ID_RE.search(str(text or "")))


def _has_currency_or_unit(token: str) -> bool:
    stripped = (token or "").strip()
    if not stripped:
        return False
    if stripped[0] in "$€£¥":
        return True
    return bool(_UNIT_RE.match(stripped))


def _is_model_or_version_context(
    previous: str, number: float, token: str, suffix: str
) -> bool:
    if suffix or "," in token or "." in token or "'" in token:
        return False
    if number != int(number) or not 1 <= int(number) <= 99:
        return False
    if not previous:
        return False
    if _VERSION_PREFIX_RE.match(previous):
        return True
    return bool(_MIXED_CASE_RE.search(previous))


def _should_skip_match(
    text: str,
    match: re.Match[str],
    number: float,
    token: str,
    suffix: str,
) -> bool:
    previous = _adjacent_token(text, match.start(), forward=False)
    nxt = _adjacent_token(text, match.end(), forward=True)
    if _is_standard_identifier_prefix(previous):
        return True
    if _has_currency_or_unit(nxt):
        return False
    if _VERSION_PREFIX_RE.match(previous) and looks_like_year(number) and not suffix:
        return True
    return _is_model_or_version_context(previous, number, token, suffix)


def _hint_tokens(text: str, start: int, end: int) -> tuple[list[str], list[str]]:
    previous = [item.group(0).lower() for item in _HINT_TOKEN_RE.finditer(text[:start])]
    nxt = [item.group(0).lower() for item in _HINT_TOKEN_RE.finditer(text[end:])]
    return previous[-4:], nxt[:4]


def _token_in(tokens: list[str], vocabulary: frozenset[str]) -> bool:
    for token in tokens:
        cleaned = token.lower().strip(".,;:%")
        if not cleaned or cleaned in _SKIP_WORDS:
            continue
        if cleaned in vocabulary or token[:1] in "$€£¥":
            return True
    return False


def _content_tokens(
    tokens: list[str], limit: int, *, from_end: bool = False
) -> list[str]:
    found: list[str] = []
    source = reversed(tokens) if from_end else tokens
    for token in source:
        cleaned = token.lower().strip(".,;:%")
        if not cleaned or cleaned in _SKIP_WORDS:
            continue
        found.append(cleaned)
        if len(found) >= limit:
            break
    return found


def _has_currency_prefix(text: str, start: int) -> bool:
    return start > 0 and text[start - 1] in "$€£¥"


def _has_currency_or_count_context(
    previous: list[str], nxt: list[str], currency_prefix: bool
) -> bool:
    if currency_prefix:
        return True
    if _token_in(_content_tokens(nxt, 1), _CURRENCY_HINTS | _COUNT_NOUNS):
        return True
    return _token_in(
        _content_tokens(previous, 3, from_end=True),
        _CURRENCY_HINTS | _COUNT_NOUNS | _MONEY_VERBS,
    )


def _suffix_is_glued(match: re.Match[str]) -> bool:
    if match.start("suffix") < 0:
        return False
    return match.start("suffix") == match.end("num")


def _applied_scale(
    suffix: str,
    *,
    glued: bool,
    currency_prefix: bool,
    previous: list[str],
    nxt: list[str],
) -> float:
    if not suffix:
        return 1.0
    key = suffix.strip().lower()
    if key in _UNAMBIGUOUS_SCALE:
        return _UNAMBIGUOUS_SCALE[key]
    if key not in _MILLION_SUFFIXES:
        return 1.0
    next_content = _content_tokens(nxt, 1)
    if _token_in(next_content, _LENGTH_HINTS):
        return 1.0
    spaced_metre = key == "m" and not glued and suffix == "m"
    if spaced_metre:
        if currency_prefix or _token_in(next_content, _CURRENCY_HINTS | _COUNT_NOUNS):
            return 1_000_000.0
        return 1.0
    if _has_currency_or_count_context(previous, nxt, currency_prefix):
        return 1_000_000.0
    return 1.0


def _join_thousands_groups(parts: list[str]) -> str | None:
    if not parts or not parts[0].isdigit() or not 1 <= len(parts[0]) <= 3:
        return None
    if not all(item.isdigit() and len(item) == 3 for item in parts[1:]):
        return None
    return "".join(parts)


def _normalize_comma_number(raw: str) -> str:
    parts = raw.split(",")
    if len(parts) == 1:
        return raw
    grouped = _join_thousands_groups(parts)
    if grouped is not None:
        return grouped
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{parts[0]}.{parts[1]}"
    return raw.replace(",", ".")


def _normalize_dot_number(
    raw: str, prefer_grouping: bool, *, prefer_decimal: bool = False
) -> str:
    parts = raw.split(".")
    if len(parts) == 1:
        return raw
    if len(parts) > 2:
        grouped = _join_thousands_groups(parts)
        return grouped if grouped is not None else raw
    left, right = parts
    if not left.isdigit() or not right.isdigit():
        return raw
    if len(right) != 3:
        return raw
    if prefer_decimal:
        return raw
    if prefer_grouping or (len(left) >= 2 and not left.startswith("0")):
        return left + right
    return raw


def _parse_formatted_number(
    token: str, *, prefer_grouping: bool, prefer_decimal: bool = False
) -> float | None:
    raw = (token or "").strip()
    if not raw:
        return None
    if "'" in raw:
        raw = raw.replace("'", "")
    has_dot = "." in raw
    has_comma = "," in raw
    try:
        if has_dot and has_comma:
            if raw.rfind(",") > raw.rfind("."):
                normalized = raw.replace(".", "").replace(",", ".")
            else:
                normalized = raw.replace(",", "")
        elif has_comma:
            normalized = _normalize_comma_number(raw)
        elif has_dot:
            normalized = _normalize_dot_number(
                raw, prefer_grouping, prefer_decimal=prefer_decimal
            )
        else:
            normalized = raw
        number = float(normalized)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return number


def _used_thousands_grouping(token: str, parsed: float) -> bool:
    cleaned = token.replace("'", ",")
    if "." in cleaned and "," in cleaned:
        return True
    if "," in cleaned:
        right = cleaned.rsplit(",", 1)[-1]
        return right.isdigit() and len(right) == 3
    if "." not in cleaned:
        return False
    parts = cleaned.split(".")
    if len(parts) > 2:
        return True
    if len(parts) != 2 or len(parts[1]) != 3:
        return False
    try:
        return parsed != float(cleaned)
    except ValueError:
        return False


def _match_rank(token: str, scale: float, parsed: float) -> int:
    if scale > 1.0 or _used_thousands_grouping(token, parsed):
        return 0
    if "." in token or "," in token or "'" in token:
        return 1
    if looks_like_year(parsed):
        return 3
    return 2


def _candidate_from_match(
    text: str, match: re.Match[str]
) -> tuple[int, int, float] | None:
    raw_num = match.group("num")
    suffix = match.group("suffix") or ""
    previous, nxt = _hint_tokens(text, match.start(), match.end())
    currency_prefix = _has_currency_prefix(text, match.start())
    prefer_decimal = _token_in(_content_tokens(nxt, 1), _MEASUREMENT_UNITS)
    prefer_grouping = (
        not suffix
        and not prefer_decimal
        and _has_currency_or_count_context(previous, nxt, currency_prefix)
    )
    number = _parse_formatted_number(
        raw_num, prefer_grouping=prefer_grouping, prefer_decimal=prefer_decimal
    )
    if number is None:
        return None
    if _should_skip_match(text, match, number, raw_num, suffix):
        return None
    scale = _applied_scale(
        suffix,
        glued=bool(suffix) and _suffix_is_glued(match),
        currency_prefix=currency_prefix,
        previous=previous,
        nxt=nxt,
    )
    scaled = number * scale
    if not math.isfinite(scaled):
        return None
    return (_match_rank(raw_num, scale, number), match.start(), scaled)


def parse_stated_number(text: str | None) -> float | None:
    if text is None:
        return None
    raw = str(text).strip().replace("\u00a0", " ").replace("\u202f", " ")
    if not raw:
        return None
    masked = _DATE_RE.sub(" ", raw)
    candidates: list[tuple[int, int, float]] = []
    for match in _STATED_NUMBER_RE.finditer(masked):
        parsed = _candidate_from_match(masked, match)
        if parsed is None:
            continue
        candidates.append(parsed)
    if not candidates:
        return None
    best_rank = min(item[0] for item in candidates)
    chosen = [item for item in candidates if item[0] == best_rank]
    return chosen[0][2]


def coerce_amount(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    return parse_stated_number(str(value))


def amount_identity_token(amount: Any) -> str:
    number = coerce_amount(amount)
    if number is None:
        return ""
    if number == int(number) and abs(number) < 1e15:
        return str(int(number))
    return f"{number:.6g}"


def looks_like_year(number: float) -> bool:
    return number == int(number) and 1000 <= int(number) <= 2100


def amounts_differ(left: Any, right: Any) -> bool:
    first = coerce_amount(left)
    second = coerce_amount(right)
    if first is None or second is None:
        return False
    if looks_like_year(first) or looks_like_year(second):
        both_ints = first == int(first) and second == int(second)
        return int(first) != int(second) if both_ints else first != second
    return not math.isclose(first, second, rel_tol=0.0, abs_tol=1e-9)


def display_numeric_value(
    object_name: str | None,
    description: str | None,
    amount: Any,
) -> str:
    object_text = (object_name or "").strip()
    description_text = (description or "").strip()
    base = object_text or description_text
    token = amount_identity_token(amount)
    if not token:
        return base
    compact = base.replace(",", "")
    if token in compact:
        return base
    if not base:
        return token
    return f"{base} {token}".strip()


def _text_has_token(text: str | None, token: str) -> bool:
    if not token:
        return True
    source = text or ""
    if token in source.replace(",", ""):
        return True
    if not token.isdigit():
        return False
    compact = source.replace(",", "").replace(".", "").replace("'", "")
    return token in compact


def _source_span_text(rel: Any) -> str:
    explicit = getattr(rel, "source_span", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    props = getattr(rel, "properties", None) or {}
    if isinstance(props, dict):
        for key in ("source_span", "span", "evidence", "quote"):
            value = props.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def retain_numeric_on_relationship(rel: Any) -> Any:
    amount = coerce_amount(getattr(rel, "amount", None))
    description = str(getattr(rel, "description", None) or "")
    name = str(getattr(rel, "name", None) or "")
    if amount is None:
        for text in (_source_span_text(rel), description, name):
            if not text:
                continue
            amount = parse_stated_number(text)
            if amount is not None:
                break
    if amount is None:
        return rel
    try:
        rel.amount = amount
    except Exception:
        pass
    token = amount_identity_token(amount)
    if token and not _text_has_token(description, token):
        rel.description = f"{description.rstrip()} ({token})" if description.strip() else token
    props = dict(getattr(rel, "properties", None) or {})
    props["amount"] = amount
    try:
        rel.properties = props
    except Exception:
        pass
    return rel
