"""Shared name/predicate keys for conflict scans and Neo4j writes.

Write path and scan must use these functions so stored ``name_key`` /
``pred_key`` match Python grouping. Cypher reduce is only a fallback when
a row has not been backfilled yet.
"""

from __future__ import annotations

import re


def normalize_predicate(name: str | None) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", (name or "").upper()).strip("_")


def normalize_value(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())
