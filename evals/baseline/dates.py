from __future__ import annotations

from datetime import date, datetime
from typing import Any

TIMESTAMP_FIELDS = ("source_timestamp", "valid_from", "valid_at")


_TIMESTAMP_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d/%m/%Y",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
)


def parse_date(value: str | None) -> date | None:
    raw = (value or "").strip()
    if not raw:
        return None
    raw = raw.replace("Z", "")
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(raw[:19] if "T" in raw else raw[:10], fmt).date()
        except ValueError:
            continue
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def parse_timestamp(value: str | None) -> str | None:
    raw = (value or "").strip()
    if not raw:
        return None
    cleaned = raw[:-1] if raw.endswith("Z") else raw
    for fmt in _TIMESTAMP_FORMATS:
        try:
            datetime.strptime(cleaned, fmt)
            return raw
        except ValueError:
            continue
    return None


VALIDITY_METADATA_KEYS = (
    "valid_from",
    "valid_to",
    "valid_at",
    "source_timestamp",
    "as_of_dates",
)


def in_force(doc: dict, as_of: str | None) -> bool:
    """Gold-interval filter used by hybrid+metadata.

    Dataset ``valid_to`` values are inclusive (consecutive snapshot merge).
    Undated rows are omitted when ``as_of`` is set.
    """
    if not as_of:
        return True
    point = parse_date(as_of)
    if point is None:
        return True
    start = parse_date(str(doc.get("valid_from") or "") or None)
    end = parse_date(str(doc.get("valid_to") or "") or None)
    if start is None:
        return False
    if point < start:
        return False
    if end and point > end:
        return False
    return True


def product_in_force(doc: dict, as_of: str | None) -> bool:
    """BrainAPI native as_of: half-open ``valid_from <= as_of < valid_to``.

    Undated facts (no ``valid_from``) are omitted when ``as_of`` is set.
    """
    if not as_of:
        return True
    point = parse_date(as_of)
    if point is None:
        return True
    start = parse_date(str(doc.get("valid_from") or "") or None)
    end = parse_date(str(doc.get("valid_to") or "") or None)
    if start is None:
        return False
    if point < start:
        return False
    if end and point >= end:
        return False
    return True


def filter_as_of(
    docs: list[dict],
    as_of: str | None,
    *,
    half_open: bool = False,
) -> list[dict]:
    if not as_of:
        return list(docs)
    predicate = product_in_force if half_open else in_force
    return [doc for doc in docs if predicate(doc, as_of)]


def strip_validity_metadata(doc: dict[str, Any] | None) -> dict[str, Any]:
    payload = dict(doc or {})
    for key in VALIDITY_METADATA_KEYS:
        payload.pop(key, None)
    return payload


def strip_validity_corpus(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [strip_validity_metadata(doc) for doc in docs]


def document_source_timestamp(doc: dict[str, Any] | None) -> str | None:
    if not isinstance(doc, dict):
        return None
    for field in TIMESTAMP_FIELDS:
        raw = doc.get(field)
        if raw is None:
            continue
        text = str(raw).strip()
        if text:
            return text
    return None


def is_versioned_document(doc: dict[str, Any] | None) -> bool:
    if not isinstance(doc, dict):
        return False
    if doc.get("clause_id") or doc.get("version"):
        return True
    return any(doc.get(field) not in (None, "") for field in TIMESTAMP_FIELDS)


def require_document_source_timestamp(
    doc: dict[str, Any] | None, path: str = ""
) -> str:
    loc = f"{path}: " if path else ""
    payload = doc if isinstance(doc, dict) else {}
    doc_id = payload.get("id")
    stamp = document_source_timestamp(payload)
    if not stamp:
        raise ValueError(
            f"{loc}document {doc_id} missing parseable "
            "source_timestamp/valid_from/valid_at"
        )
    if parse_timestamp(stamp) is None:
        raise ValueError(
            f"{loc}document {doc_id} has unparseable source timestamp {stamp!r}"
        )
    return stamp
