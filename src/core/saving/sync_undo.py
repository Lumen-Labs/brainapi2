from __future__ import annotations

import logging
import time
from typing import Any

from src.core.saving import source_ledger
from src.core.saving.source_citations import closed_citing_facts, reopen_citing_facts
from src.core.saving.source_ledger import LedgerPage, PageChange, SectionHolders, UndoneUpdate
from src.core.saving.url_sync import (
    ADOPTED,
    FINALIZE_RETRY_SECONDS,
    MAX_FINALIZE_ATTEMPTS,
    REMOVED,
    REPLACED,
    _chunks,
    _close,
    _is_current,
)

UNDONE = "website update undone"
REVISED = "source revision replaced this edge"
SYNC_REASONS = (ADOPTED, REMOVED, REPLACED, REVISED)
log = logging.getLogger(__name__)


class UndoUnavailable(Exception):
    pass


def _manifests(brain_id: str) -> Any:
    from src.core.saving.ingest_manifest import collection

    return collection(brain_id)


def _sync(brain_id: str, import_id: str) -> dict:
    return (_manifests(brain_id).find_one({"_id": import_id}) or {}).get("sync") or {}


def _set_undo(brain_id: str, import_id: str, **fields: Any) -> None:
    sync = _sync(brain_id, import_id)
    undo = {**(sync.get("undo") or {}), **fields}
    _manifests(brain_id).update_one({"_id": import_id}, {"$set": {"sync": {**sync, "undo": undo}}})


def request_undo(brain_id: str, import_id: str) -> None:
    sync = _sync(brain_id, import_id)
    state = (sync.get("undo") or {}).get("state")
    if state in {"requested", "done"}:
        return
    if not sync.get("undoable") or sync.get("outcome") not in {"updated", "partial"}:
        raise UndoUnavailable("This update cannot be undone")
    if _manifests(brain_id).find_one({"sync.source_id": sync["source_id"], "sync.state": "planned"}):
        raise UndoUnavailable("This website is being checked")
    _set_undo(brain_id, import_id, state="requested", attempts=0, requested_at=time.time())
    _dispatch(brain_id, import_id)


def _dispatch(brain_id: str, import_id: str) -> None:
    from src.workers.tasks.ingestion import undo_url_sync

    undo_url_sync.apply_async(args=[{"brain_id": brain_id, "import_id": import_id}])


def resume_undo(brain_id: str, manifest: dict) -> None:
    undo = manifest["sync"].get("undo") or {}
    if undo.get("state") != "requested":
        return
    if time.time() - float(undo.get("requested_at") or 0) < FINALIZE_RETRY_SECONDS:
        return
    try:
        _set_undo(brain_id, manifest["_id"], requested_at=time.time())
        _dispatch(brain_id, manifest["_id"])
    except Exception:
        log.exception("Could not resume website undo brain=%s import=%s", brain_id, manifest["_id"])


def undo_sync(brain_id: str, import_id: str, data: Any = None, graph: Any = None) -> dict | None:
    sync = _sync(brain_id, import_id)
    undo = sync.get("undo") or {}
    if undo.get("state") != "requested":
        return undo.get("result")
    if data is None or graph is None:
        from src.services.data.main import data_adapter
        from src.services.kg_agent.main import graph_adapter

        data, graph = data or data_adapter, graph or graph_adapter
    restored = skipped = 0
    try:
        rows = list(source_ledger.source_changes(brain_id).find({"import_id": import_id}))
        holders = _holders(brain_id, import_id, sync["source_id"], rows)
        for row in rows:
            if _undo_page(data, graph, brain_id, import_id, sync["source_id"], row, holders):
                restored += 1
            else:
                skipped += 1
    except Exception:
        attempts = int(undo.get("attempts") or 0) + 1
        state = "failed" if attempts >= MAX_FINALIZE_ATTEMPTS else "requested"
        _set_undo(brain_id, import_id, attempts=attempts, state=state)
        raise
    result = {"pages_restored": restored, "pages_skipped": skipped}
    _set_undo(brain_id, import_id, state="done", result=result)
    return result


def _holders(brain_id: str, import_id: str, source_id: str, rows: list[dict]) -> SectionHolders:
    ledger = source_ledger.load_ledger(brain_id, source_id).values()
    holders = SectionHolders(page for page in ledger if page.import_id != import_id)
    for row in rows:
        if row.get("previous"):
            holders.add(LedgerPage.model_validate(row["previous"]))
    return holders


def _undo_page(
    data: Any, graph: Any, brain_id: str, import_id: str, source_id: str, row: dict, holders: SectionHolders,
) -> bool:
    change = PageChange.model_validate(row["change"]) if row["kind"] == "page" else None
    current = source_ledger.load_page(brain_id, source_id, change.page_key if change else row["page_key"])
    if current is None:
        return False
    if current.undone and import_id in current.undone.imports:
        return True
    if current.import_id != import_id:
        return False
    previous = LedgerPage.model_validate(row["previous"]) if row.get("previous") else None
    added = [*change.pending, *change.shared] if change else []
    replaced = [
        chunk for section in added if not holders.held(section.key, digest=section.hash)
        for chunk in _section_chunks(data, brain_id, section) if _is_current(chunk)
    ]
    kept, reopened = [], list(row.get("adopted") or [])
    for section in previous.sections if previous else []:
        chunks = _section_chunks(data, brain_id, section)
        if not chunks:
            continue
        kept.append(section)
        if not any(_is_current(chunk) for chunk in chunks):
            reopened.append(str(chunks[0].id))
    data.reopen_text_chunks(reopened, brain_id)
    _close(data, graph, brain_id, replaced, UNDONE)
    ids = [
        str(chunk.id) for section in added
        for chunk in _section_chunks(data, brain_id, section)
    ]
    reopen_citing_facts(
        graph, brain_id, _reopened_ids(data, brain_id, previous, row), reasons=SYNC_REASONS,
        superseded_by=closed_citing_facts(graph, brain_id, ids),
    )
    page = _restored(current, previous, change, import_id).model_copy(update={"sections": kept})
    if not source_ledger.save_page(brain_id, page, current):
        raise RuntimeError("The page changed while its update was being undone")
    return True


def _section_chunks(data: Any, brain_id: str, section: Any) -> list[Any]:
    return [
        chunk for chunk in _chunks(data, brain_id, {"source_key": section.key})
        if (chunk.metadata or {}).get("section_hash") == section.hash
    ]


def _reopened_ids(data: Any, brain_id: str, previous: LedgerPage | None, row: dict) -> list[str]:
    ids = list(row.get("adopted") or [])
    for section in previous.sections if previous else []:
        ids.extend(str(chunk.id) for chunk in _section_chunks(data, brain_id, section) if _is_current(chunk))
    return ids


def _restored(
    current: LedgerPage, previous: LedgerPage | None, change: PageChange | None, import_id: str,
) -> LedgerPage:
    older = current.undone
    undone = UndoneUpdate(
        imports=[*(older.imports if older else []), import_id],
        page_hash=older.page_hash if older else change.next_page.page_hash if change else None,
        text_hash=older.text_hash if older else source_ledger.text_hash(change.next_page) if change else None,
        missing=older.missing if older else change is None,
    )
    base = previous or current.model_copy(update={"live": False, "page_hash": None, "areas": {}, "import_id": ""})
    return base.model_copy(update={"version": current.version + 1, "undone": undone})
