"""Cross-source fact conflict records.

A conflict links two facts that share a subject+predicate claim slot, disagree
on value/amount/polarity, and are valid at the same time. Same-source
revisions (superseded v1 vs current v2) are not conflicts.

`verification_state` on each side is a read-through of fact verification
(PR #113). Conflicts do not store their own fact states. Resolving with
`method="verified_side"` asks #113 to verify/reject; `resolve_by_verified_fact`
closes open conflicts after #113 has already verified a fact.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from src.core.saving.validity import format_instant, utc_now

ConflictStatus = Literal["open", "resolved", "dismissed"]
ConflictDetectMode = Literal["off", "scan", "scan_llm"]
CONFLICT_DETECT_MODES: tuple[ConflictDetectMode, ...] = ("off", "scan", "scan_llm")
ConflictKeysBackfillStatus = Literal["pending", "running", "done"]
CONFLICT_KEYS_BACKFILL_STATUSES: tuple[ConflictKeysBackfillStatus, ...] = (
    "pending",
    "running",
    "done",
)
CONFLICT_DETECT_LARGE_BRAIN_RELATIONSHIPS = 50_000
CONFLICT_DETECT_LARGE_BRAIN_WARNING = (
    "This brain has 50,000 or more relationships. Enabling ingest conflict "
    "detection may slow ingest on large brains (measured p95 about 5 seconds "
    "at 50k relationships and about 54 seconds at 200k). The setting was "
    "saved. On-demand scans still honor CONFLICT_DETECT_MAX_RELATIONSHIPS "
    "(default 10000)."
)
DisagreementType = Literal[
    "value_mismatch",
    "numeric_mismatch",
    "polarity_conflict",
    "semantic_contradiction",
]
DetectionMethod = Literal["deterministic", "llm"]
VerificationState = Literal["unverified", "verified", "rejected"]
ResolutionMethod = Literal["dismissed", "verified_side", "manual", "stale"]


class ConflictSource(BaseModel):
    chunk_ids: list[str] = Field(default_factory=list)
    source_key: Optional[str] = None
    document: Optional[str] = None
    timestamp: Optional[str] = None
    text: Optional[str] = None


class ConflictEntity(BaseModel):
    uuid: str = ""
    name: str = ""
    labels: list[str] = Field(default_factory=list)


class ConflictSide(BaseModel):
    fact_id: str
    subject: ConflictEntity
    predicate: str
    object: ConflictEntity
    value: str = ""
    polarity: str = "neutral"
    amount: Optional[float] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None
    superseded_by: Optional[str] = None
    verification_state: VerificationState = "unverified"
    source: ConflictSource = Field(default_factory=ConflictSource)


class ConflictResolution(BaseModel):
    method: Optional[ResolutionMethod] = None
    winning_fact_id: Optional[str] = None
    notes: Optional[str] = None
    resolved_at: Optional[str] = None
    resolved_by: Optional[str] = None


class FactConflict(BaseModel):
    id: str
    pair_key: str
    claim_key: str
    status: ConflictStatus = "open"
    disagreement_type: DisagreementType
    confidence: float = 1.0
    detection_method: DetectionMethod = "deterministic"
    detected_at: str = Field(default_factory=lambda: format_instant(utc_now()))
    subject: ConflictEntity
    predicate: str
    sides: list[ConflictSide]
    resolution: ConflictResolution = Field(default_factory=ConflictResolution)

    def source_keys(self) -> list[str]:
        keys: list[str] = []
        seen: set[str] = set()
        for side in self.sides:
            key = side.source.source_key
            if key and key not in seen:
                seen.add(key)
                keys.append(key)
        return keys

    def fact_ids(self) -> list[str]:
        return [side.fact_id for side in self.sides if side.fact_id]


def conflict_to_document(conflict: FactConflict) -> dict[str, Any]:
    return conflict.model_dump(mode="json")


def conflict_from_document(document: dict[str, Any] | None) -> FactConflict | None:
    if not document:
        return None
    payload = dict(document)
    payload.pop("_id", None)
    return FactConflict.model_validate(payload)


def normalize_conflict_detect_mode(value: Any, *, default: str = "off") -> str:
    """Coerce stored/legacy values. Unknown or missing values become ``default``."""
    if isinstance(value, str):
        mode = value.strip().lower()
        if mode in CONFLICT_DETECT_MODES:
            return mode
    return default if default in CONFLICT_DETECT_MODES else "off"


def normalize_conflict_keys_backfill(
    value: Any, *, default: str = "pending"
) -> str:
    if isinstance(value, str):
        status = value.strip().lower()
        if status in CONFLICT_KEYS_BACKFILL_STATUSES:
            return status
    return default if default in CONFLICT_KEYS_BACKFILL_STATUSES else "pending"


def parse_conflict_keys_backfill(value: Any) -> ConflictKeysBackfillStatus:
    if isinstance(value, str):
        status = value.strip().lower()
        if status in CONFLICT_KEYS_BACKFILL_STATUSES:
            return status  # type: ignore[return-value]
    raise ValueError("conflict_keys_backfill must be pending, running, or done")


def parse_conflict_detect_mode(value: Any) -> ConflictDetectMode:
    """Strict parse for user input. Raises ValueError when the value is invalid."""
    if isinstance(value, str):
        mode = value.strip().lower()
        if mode in CONFLICT_DETECT_MODES:
            return mode  # type: ignore[return-value]
    raise ValueError("conflict_detect must be off, scan, or scan_llm")


def conflict_detect_large_brain_warning(
    mode: Any, relationship_count: int | None
) -> str | None:
    """Warn when turning ingest detection on for a brain at or above 50k rels."""
    if normalize_conflict_detect_mode(mode) not in {"scan", "scan_llm"}:
        return None
    if relationship_count is None:
        return None
    try:
        count = int(relationship_count)
    except (TypeError, ValueError):
        return None
    if count < CONFLICT_DETECT_LARGE_BRAIN_RELATIONSHIPS:
        return None
    return CONFLICT_DETECT_LARGE_BRAIN_WARNING
