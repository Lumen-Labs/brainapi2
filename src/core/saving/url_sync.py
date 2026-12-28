from __future__ import annotations

import hashlib
import logging
import time
from contextlib import contextmanager
from threading import Event, Thread
from types import SimpleNamespace
from typing import Any, Iterable, Iterator
from uuid import uuid4

from src.adapters.interfaces.crawler import (
    CrawledPage,
    CrawledSection,
    CrawlRequest,
    KnownPage,
)
from src.core.saving import source_guard, source_ledger
from src.core.saving.help_center_crawl import (
    DEFAULT_RECHECK_MAX_PAGES,
    RecheckQuotaStop,
    classify_crawl_pages,
    crawl_root_key,
    page_is_failed,
    page_is_gone,
    recheck_unseen_previous_pages,
)
from src.core.saving.source_citations import close_orphaned_citing_facts
from src.core.saving.source_ledger import LedgerPage, PageChange, SectionHolders, page_key_for
from src.core.saving.source_passages import source_content_hash
from src.core.saving.validity import format_instant, utc_now
from src.lib.crawler.errors import (
    CrawlerError,
    CrawlerFailedError,
    CrawlerQuotaError,
)

VERSION = "url-sync-v1"
UNCHANGED_REASON = "No changes since the last check"
HELD_REASON = "Waiting for approval"
REPEATED_REASON = "Same text as another page on this website"
REPLACED = "source section updated"
REMOVED = "source section removed"
ADOPTED = "source re-read by website sync"
MAX_FINALIZE_ATTEMPTS = 5
FINALIZE_RETRY_SECONDS = 120
FINALIZE_LEASE_SECONDS = 120
CHUNK_PAGE = 100
DESCRIBED_PAGES = 20
DESCRIBED_SECTIONS = 3
CHUNK_CAP = 500
log = logging.getLogger(__name__)


def _rotated(keys: Iterable[str], seed: str) -> list[str]:
    return sorted(keys, key=lambda key: hashlib.sha256(f"{seed}{key}".encode()).hexdigest())


def _crawl(crawler: Any, args: dict, import_id: str, live: dict[str, LedgerPage], on_progress=None):
    known = [
        KnownPage(url=page.url, content_hash=digest)
        for page in live.values()
        if (digest := (page.undone and page.undone.page_hash) or page.page_hash)
    ]
    scope = {
        "allowed_domains": args.get("allowed_domains") or [],
        "allowed_path_prefixes": args.get("allowed_path_prefixes") or [],
    }
    crawl_key = args.get("crawl_idempotency_key") or import_id
    pages = list(crawler.crawl_pages(CrawlRequest(
        url=args["url"], max_pages=int(args.get("max_pages") or 10),
        idempotency_key=crawl_key, known_pages=known[:5000], on_progress=on_progress, **scope,
    )))
    spec = SimpleNamespace(
        max_pages=int(args.get("max_pages") or 10),
        last_seen_source_keys=_rotated(live, import_id),
    )
    extra: list[CrawledPage] = []

    def recheck(key: str):
        page = live[key]
        suffix = hashlib.sha256(key.encode()).hexdigest()[:16]
        try:
            found = list(crawler.crawl_pages(CrawlRequest(
                url=page.url, max_pages=1, idempotency_key=f"{crawl_key}:recheck:{suffix}",
                known_pages=[item for item in known if item.url == page.url], **scope,
            )))
        except CrawlerQuotaError as exc:
            raise RecheckQuotaStop("crawler quota exceeded") from exc
        except CrawlerError:
            return []
        extra.extend(found)
        if any(item.status_code in {402, 429} for item in found):
            raise RecheckQuotaStop("crawler rate limited")
        return found

    classified = recheck_unseen_previous_pages(
        classify_crawl_pages(pages, spec), spec, recheck, budget=DEFAULT_RECHECK_MAX_PAGES,
    )
    return [*pages, *extra], classified


def _with_sections(page: CrawledPage, change: PageChange | None, shared: dict, reason: str) -> CrawledPage:
    sections = [
        CrawledSection(
            title=section.title, text=section.text, heading_path=section.heading_path,
            metadata={**shared, "source_key": section.key, "page_key": change.page_key,
                      "section_hash": section.hash},
        )
        for section in (change.pending if change else [])
    ]
    return page.model_copy(update={
        "sections": sections, "skip_reason": None if sections else reason,
    })


def plan_sync(brain_id: str, import_id: str, args: dict, crawler: Any, *, staged=False, on_progress=None) -> dict:
    from src.core.saving.ingest_manifest import collection, create_manifest

    existing = collection(brain_id).find_one({"_id": import_id})
    if existing:
        return existing["sync"]
    source_id = args["source_id"]
    ledger = source_ledger.load_ledger(brain_id, source_id)
    live = {key: page for key, page in ledger.items() if page.live}
    pages, classified = _crawl(crawler, args, import_id, live, on_progress)
    readable = source_ledger.prefer_canonical(
        page for page in pages
        if page.unchanged or not (page_is_gone(page) or page_is_failed(page) or page.skip_reason)
    )
    live_keys = {page_key_for(page) for page in readable}
    if not live_keys:
        raise CrawlerFailedError("None of the pages on this site could be read")
    removed = (
        ({key for key in classified["gone_keys"]} & set(live))
        | source_ledger.moved_pages(pages, ledger)
    ) - live_keys
    removed = {key for key in removed if not (ledger[key].undone and ledger[key].undone.missing)}
    changes, unusable = {}, set()
    for page in readable:
        key = page_key_for(page)
        change = source_ledger.diff_page(source_id, page, ledger.get(key))
        if source_ledger.was_undone(page, change, ledger.get(key)):
            continue
        if change is None and not source_ledger.same_page(page, ledger.get(key)):
            unusable.add(key)
        if change:
            change.next_page.import_id = import_id
            changes[key] = change
    if unusable == live_keys:
        raise CrawlerFailedError("None of the pages on this site could be read")
    source_ledger.share_sections(changes, ledger, removed)
    hold = source_guard.evaluate(
        ledger, list(changes.values()), removed, approved=args.get("approved_change"),
    )
    counts = {
        "checked": len(live_keys - unusable),
        "unchanged": sum(1 for key in live_keys - unusable if key not in changes or not changes[key].is_change),
        "changed": sum(1 for item in changes.values() if not item.is_new and item.is_change),
        "added": sum(1 for item in changes.values() if item.is_new and item.is_change),
        "removed": len(removed),
        "unreadable": len((set(classified["failed_keys"]) - live_keys) | unusable),
        "not_rechecked": len(classified.get("recheck_remaining") or []),
        "characters": sum(section.chars for item in changes.values() for section in item.pending),
    }
    if hold:
        changes, removed = {}, set()
    _store_changes(brain_id, import_id, changes.values(), removed, ledger)
    shared = {"sync_source_id": source_id, "crawl_root": crawl_root_key(args["url"])}
    reason = HELD_REASON if hold else UNCHANGED_REASON
    rows = []
    for page in readable:
        change = changes.get(page_key_for(page))
        rows.append(_with_sections(page, change, shared, REPEATED_REASON if change and change.shared else reason))
    rows.extend(page for page in pages if page_key_for(page) not in live_keys)
    sync = {
        "version": VERSION, "source_id": source_id, "state": "planned", "attempts": 0,
        "first_run": not live, "limited": bool(classified.get("truncated")),
        "counts": counts, "hold": hold.model_dump() if hold else None,
        "outcome": "held" if hold else None,
        "changes": _describe(changes.values(), removed, ledger),
        "undoable": bool(live and (removed or any(change.is_change for change in changes.values()))),
    }
    manifest_args = {
        key: value for key, value in args.items() if key != "crawl_idempotency_key"
    }
    create_manifest(
        brain_id, import_id, rows, {**manifest_args, "staged": staged, "sync_plan": sync},
    )
    return sync


def _describe(changes: Iterable[PageChange], removed: Iterable[str], ledger: dict[str, LedgerPage]) -> list[dict]:
    pages = [
        {"kind": "added" if change.is_new else "changed", "url": change.next_page.url, "title": change.next_page.title,
         "sections": [section.title for section in [*change.pending, *change.shared, *change.removed]][:DESCRIBED_SECTIONS]}
        for change in changes if change.is_change
    ]
    pages.extend(
        {"kind": "removed", "url": ledger[key].url, "title": ledger[key].title, "sections": []}
        for key in removed
    )
    return sorted(pages, key=lambda page: (page["kind"] != "removed", page["url"]))[:DESCRIBED_PAGES]


def _store_changes(
    brain_id: str, import_id: str, changes: Iterable[PageChange], removed: Iterable[str], ledger: dict[str, LedgerPage],
) -> None:
    store = source_ledger.source_changes(brain_id)

    def previous(key: str) -> dict | None:
        return ledger[key].model_dump(mode="json") if key in ledger else None

    for change in changes:
        document = change.model_dump(mode="json")
        for section in document["pending"]:
            section["text"] = ""
        store.update_one(
            {"_id": f"{import_id}:{change.next_page.document_id}"},
            {"$setOnInsert": {"import_id": import_id, "kind": "page", "change": document,
                              "previous": previous(change.page_key)}},
            upsert=True,
        )
    for key in removed:
        store.update_one(
            {"_id": f"{import_id}:gone:{hashlib.sha256(key.encode()).hexdigest()[:40]}"},
            {"$setOnInsert": {"import_id": import_id, "kind": "removed", "page_key": key,
                              "previous": previous(key)}},
            upsert=True,
        )


def _chunks(data: Any, brain_id: str, match: dict) -> list[Any]:
    found: list[Any] = []
    while len(found) < CHUNK_CAP:
        batch, total = data.get_text_chunks(
            brain_id=brain_id, limit=CHUNK_PAGE, skip=len(found), metadata_eq=match, order="desc",
        )
        found.extend(batch)
        if not batch or len(found) >= int(total or 0):
            break
    return found


def _is_current(chunk: Any) -> bool:
    meta = chunk.metadata or {}
    return not (meta.get("superseded_at") or meta.get("valid_to"))


def _close(data: Any, graph: Any, brain_id: str, chunks: Iterable[Any], reason: str) -> int:
    ids = [str(chunk.id) for chunk in chunks if _is_current(chunk)]
    if not ids:
        return 0
    stamp = format_instant(utc_now())
    data.mark_text_chunks_superseded(ids, stamp, brain_id, valid_to=stamp)
    close_orphaned_citing_facts(graph, brain_id, ids, stamp, data=data, reason=reason)
    return len(ids)


def _landed(data: Any, graph: Any, brain_id: str, key: str, text_hash: str) -> bool:
    chunks = _chunks(data, brain_id, {"source_key": key})
    live = {
        str(chunk.id) for chunk in chunks
        if _is_current(chunk) and (chunk.metadata or {}).get("source_content_hash") == text_hash
    }
    if not live:
        return False
    replaced = [
        str(chunk.id) for chunk in chunks
        if not _is_current(chunk) and (chunk.metadata or {}).get("superseded_by") in {*live, None}
    ]
    if replaced:
        close_orphaned_citing_facts(
            graph, brain_id, replaced, format_instant(utc_now()), data=data, reason=REPLACED,
        )
    return True


def _adopt(data: Any, graph: Any, brain_id: str, import_id: str, page: LedgerPage) -> int:
    closed = 0
    row = {"_id": f"{import_id}:{page.document_id}"}
    store = source_ledger.source_changes(brain_id)
    for url in {page.url, page.requested_url, page.page_key} - {""}:
        previous = [
            chunk for chunk in _chunks(data, brain_id, {"source_url": url})
            if not (chunk.metadata or {}).get("sync_source_id")
        ]
        ids = {str(chunk.id) for chunk in previous if _is_current(chunk)}
        if ids:
            noted = (store.find_one(row) or {}).get("adopted") or []
            store.update_one(row, {"$set": {"adopted": sorted(ids | set(noted))}})
        closed += _close(data, graph, brain_id, previous, ADOPTED)
    return closed


def _settle_change(
    data: Any, graph: Any, brain_id: str, import_id: str, change: PageChange, hashes: dict, holders: SectionHolders,
) -> tuple[int, int, int]:
    source_id = change.next_page.source_id
    current = source_ledger.load_page(brain_id, source_id, change.page_key)
    version = current.version if current else 0
    replay = current is not None and current.import_id == import_id
    if version != change.base_version and not replay:
        log.warning("Skipping stale site change brain=%s import=%s", brain_id, import_id)
        return 0, len(change.pending) + len(change.shared), 0
    landed = {
        section.key for section in change.pending
        if section.key in hashes and _landed(data, graph, brain_id, section.key, hashes[section.key])
    }
    repeated = {
        section.key for section in change.shared
        if section.key not in hashes or _landed(data, graph, brain_id, section.key, hashes[section.key])
    }
    complete = len(landed) == len(change.pending) and all(section.key in repeated for section in change.shared)
    adopted = 0
    if complete:
        for section in change.removed:
            if not holders.held(section.key, besides=change.page_key):
                _close(data, graph, brain_id, _chunks(data, brain_id, {"source_key": section.key}), REMOVED)
        if change.is_new:
            adopted = _adopt(data, graph, brain_id, import_id, change.next_page)
    settled = source_ledger.settle_page(change, current, landed | repeated)
    source_ledger.save_page(brain_id, settled, current)
    holders.replace(settled)
    return len(landed), len(change.pending) - len(landed), adopted


def _settle_removed(
    data: Any, graph: Any, brain_id: str, import_id: str, source_id: str, page_key: str, holders: SectionHolders,
) -> bool:
    page = source_ledger.load_page(brain_id, source_id, page_key)
    if page is None or not page.live:
        return False
    chunks = _chunks(data, brain_id, {"page_key": page_key})
    known = {str(chunk.id) for chunk in chunks}
    for section in page.sections:
        chunks.extend(
            chunk for chunk in _chunks(data, brain_id, {"source_key": section.key})
            if str(chunk.id) not in known
        )
    _close(data, graph, brain_id, [
        chunk for chunk in chunks
        if not holders.held(str((chunk.metadata or {}).get("source_key") or ""), besides=page_key)
    ], REMOVED)
    retired = page.model_copy(update={
        "live": False, "page_hash": None, "sections": [], "areas": {},
        "version": page.version + 1, "import_id": import_id,
    })
    holders.replace(retired)
    return source_ledger.save_page(brain_id, retired, page)


def ready_to_finalize(brain_id: str, import_id: str) -> bool:
    from src.core.saving.ingest_manifest import TERMINAL, collection, sections_collection

    manifest = collection(brain_id).find_one({"_id": import_id})
    if not manifest or not manifest.get("sync"):
        return False
    if manifest.get("staged"):
        from src.core.saving import ingest_cancellation

        run = ingest_cancellation._runs(brain_id).find_one({"_id": import_id})
        return bool(run and run["status"] in {"completed", "partial_failed"})
    return not sections_collection(brain_id).count_documents(
        {"import_id": import_id, "status": {"$nin": list(TERMINAL)}}
    )


@contextmanager
def _finalize_lease(manifests: Any, import_id: str) -> Iterator[bool]:
    owner, now = uuid4().hex, time.time()
    claimed = manifests.update_one(
        {
            "_id": import_id, "sync.state": "planned",
            "$or": [
                {"finalize_lease_until": {"$exists": False}},
                {"finalize_lease_until": {"$lt": now}},
            ],
        },
        {"$set": {"finalize_owner": owner, "finalize_lease_until": now + FINALIZE_LEASE_SECONDS}},
    )
    if not claimed.matched_count:
        yield False
        return
    held, stopped = {"_id": import_id, "finalize_owner": owner}, Event()

    def renew() -> None:
        while not stopped.wait(FINALIZE_LEASE_SECONDS / 4):
            try:
                until = time.time() + FINALIZE_LEASE_SECONDS
                if not manifests.update_one(held, {"$set": {"finalize_lease_until": until}}).matched_count:
                    return
            except Exception:
                log.warning("Could not renew website sync lease import=%s", import_id, exc_info=True)

    heartbeat = Thread(target=renew, name="finalize-lease-renewal", daemon=True)
    heartbeat.start()
    try:
        yield True
    finally:
        stopped.set()
        heartbeat.join()
        try:
            manifests.update_one(held, {"$set": {"finalize_lease_until": 0}})
        except Exception:
            log.warning("Could not release website sync lease import=%s", import_id, exc_info=True)


def finalize_sync(brain_id: str, import_id: str, data: Any = None, graph: Any = None) -> str | None:
    from src.core.saving.ingest_manifest import collection

    manifests = collection(brain_id)
    sync = (manifests.find_one({"_id": import_id}) or {}).get("sync") or {}
    if sync.get("state") in {"finalized", "failed"}:
        return sync.get("outcome")
    if sync.get("state") != "planned" or not ready_to_finalize(brain_id, import_id):
        return None

    with _finalize_lease(manifests, import_id) as claimed:
        # Read again after readiness checks in case a delivery already finished.
        sync = (manifests.find_one({"_id": import_id}) or {}).get("sync") or {}
        if sync.get("state") in {"finalized", "failed"}:
            return sync.get("outcome")
        if not claimed or sync.get("state") != "planned":
            return None
        return _settle_sync(brain_id, import_id, manifests, sync, data, graph)


def _settle_sync(
    brain_id: str, import_id: str, manifests: Any, sync: dict, data: Any, graph: Any,
) -> str | None:
    from src.core.saving.ingest_manifest import sections_collection

    if data is None or graph is None:
        from src.services.data.main import data_adapter
        from src.services.kg_agent.main import graph_adapter

        data, graph = data or data_adapter, graph or graph_adapter
    planned = {"_id": import_id, "sync.state": "planned"}
    hashes = {
        (row.get("meta_keys") or {}).get("source_key"): source_content_hash(row["text"])
        for row in sections_collection(brain_id).find({"import_id": import_id})
    }
    written = missed = adopted = removed = 0
    try:
        rows = list(source_ledger.source_changes(brain_id).find({"import_id": import_id}))
        changes = [PageChange.model_validate(row["change"]) for row in rows if row["kind"] != "removed"]
        holders = SectionHolders(source_ledger.load_ledger(brain_id, sync["source_id"]).values())
        for change in changes:
            holders.add(change.next_page)
        for change in changes:
            done, lost, taken = _settle_change(data, graph, brain_id, import_id, change, hashes, holders)
            written, missed, adopted = written + done, missed + lost, adopted + taken
        for row in rows:
            if row["kind"] == "removed":
                removed += _settle_removed(
                    data, graph, brain_id, import_id, sync["source_id"], row["page_key"], holders,
                )
    except Exception:
        attempts = int(sync.get("attempts") or 0) + 1
        state = "failed" if attempts >= MAX_FINALIZE_ATTEMPTS else "planned"
        # A stale failure must not overwrite a terminal result from another delivery.
        manifests.update_one(planned, {"$set": {"sync": {
            **sync, "attempts": attempts, "state": state,
        }}})
        raise
    if sync.get("hold"):
        outcome = "held"
    elif missed:
        outcome = "partial" if written else "failed"
    elif written or removed or sync["counts"]["changed"] or sync["counts"].get("added"):
        outcome = "updated"
    else:
        outcome = "unchanged"
    result = manifests.update_one(planned, {"$set": {"sync": {
        **sync, "state": "finalized", "outcome": outcome,
        "result": {"sections_written": written, "sections_missed": missed,
                   "pages_removed": removed, "passages_adopted": adopted},
    }}})
    if not result.matched_count:
        # Another delivery won the terminal write. Return the persisted outcome,
        # not this delivery's potentially different settlement counts.
        return ((manifests.find_one({"_id": import_id}) or {}).get("sync") or {}).get("outcome")
    return outcome


def request_finalize(brain_id: str, import_id: str) -> None:
    if not ready_to_finalize(brain_id, import_id):
        return
    from src.core.saving.ingest_manifest import collection

    collection(brain_id).update_one({"_id": import_id}, {"$set": {"finalize_requested_at": time.time()}})
    from src.workers.tasks.ingestion import finalize_url_sync

    finalize_url_sync.apply_async(args=[{"brain_id": brain_id, "import_id": import_id}])


def resume_finalize(brain_id: str, manifest: dict) -> None:
    from src.core.saving.sync_undo import resume_undo

    resume_undo(brain_id, manifest)
    if manifest["sync"]["state"] != "planned":
        return
    now = time.time()
    if now < float(manifest.get("finalize_lease_until") or 0):
        return
    if now - float(manifest.get("finalize_requested_at") or 0) < FINALIZE_RETRY_SECONDS:
        return
    try:
        request_finalize(brain_id, manifest["_id"])
    except Exception:
        log.exception("Could not resume website sync brain=%s import=%s", brain_id, manifest["_id"])


def public_sync(sync: dict | None) -> dict | None:
    if not sync:
        return None
    public = {key: sync.get(key) for key in (
        "version", "source_id", "state", "first_run", "limited", "counts", "hold", "outcome", "result",
    )}
    undo = sync.get("undo") or {}
    return {
        **public,
        "changes": sync.get("changes") or [],
        "undoable": bool(sync.get("undoable") and sync.get("outcome") in {"updated", "partial"}
                         and undo.get("state") != "done"),
        "undo": {key: undo.get(key) for key in ("state", "result")} if undo else None,
    }


def sync_status(sync: dict | None, status: str, rows: int) -> str:
    if not sync:
        return status
    if sync["state"] == "failed":
        return "failed"
    if sync["state"] != "finalized":
        return "started" if status in {"completed", "partial_failed"} or not rows else status
    if not rows:
        return "completed"
    if sync.get("outcome") == "partial" and status == "completed":
        return "partial_failed"
    if sync.get("outcome") == "failed" and status == "completed":
        return "failed"
    return status
