from __future__ import annotations

import hashlib
import json
from typing import Iterable

from pydantic import BaseModel, Field

from src.core.saving.source_ledger import LedgerPage, PageChange

REMOVED_PAGE_RATIO = 0.2
CHANGED_PAGE_RATIO = 0.5
REMAINING_TEXT_RATIO = 0.5
MIN_PAGES_FOR_CHANGE_RATIO = 5
SAMPLE = 20


class Hold(BaseModel):
    reasons: list[str]
    change_hash: str
    removed_pages: int = 0
    changed_pages: int = 0
    known_pages: int = 0
    removed_sample: list[str] = Field(default_factory=list)
    changed_sample: list[str] = Field(default_factory=list)


def change_hash(changes: Iterable[PageChange], removed: Iterable[str]) -> str:
    body = {
        "removed": sorted(removed),
        "changed": sorted(
            [change.page_key, sorted(item.hash for item in change.pending),
             sorted(item.key for item in change.removed)]
            for change in changes
        ),
    }
    return hashlib.sha256(json.dumps(body).encode()).hexdigest()


def evaluate(
    ledger: dict[str, LedgerPage],
    changes: list[PageChange],
    removed: set[str],
    *,
    approved: str | None = None,
) -> Hold | None:
    known = {key: page for key, page in ledger.items() if page.live}
    if not known:
        return None
    changed = [change for change in changes if not change.is_new and change.is_change]
    reasons = []
    if len(removed) > max(1, int(len(known) * REMOVED_PAGE_RATIO)):
        reasons.append("many_pages_removed")
    if len(known) >= MIN_PAGES_FOR_CHANGE_RATIO and len(changed) > len(known) * CHANGED_PAGE_RATIO:
        reasons.append("many_pages_changed")
    before = sum(page.chars for page in known.values())
    lost = sum(known[key].chars for key in removed if key in known)
    lost += sum(known[change.page_key].chars - change.next_page.chars for change in changed)
    added = sum(change.next_page.chars for change in changes if change.is_new)
    if before and before - lost + added < before * REMAINING_TEXT_RATIO:
        reasons.append("content_shrank")
    if not reasons:
        return None
    digest = change_hash(changes, removed)
    if approved and approved == digest:
        return None
    return Hold(
        reasons=reasons, change_hash=digest, removed_pages=len(removed),
        changed_pages=len(changed), known_pages=len(known),
        removed_sample=sorted(removed)[:SAMPLE],
        changed_sample=sorted(change.next_page.url for change in changed)[:SAMPLE],
    )
