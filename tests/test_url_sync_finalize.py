from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.core.saving import ingest_manifest, source_ledger, url_sync
from src.core.saving.source_ledger import LedgerPage
from src.lib.crawler.errors import CrawlerFailedError


class Manifest:
    def __init__(self):
        self.document = {
            "_id": "import",
            "sync": {
                "state": "planned",
                "source_id": "site",
                "counts": {"changed": 0},
                "attempts": 0,
            },
        }

    def find_one(self, query):
        assert query == {"_id": "import"}
        return deepcopy(self.document)

    def update_one(self, query, update):
        if "finalize_owner" in query:
            matched = self.document.get("finalize_owner") == query["finalize_owner"]
            if matched:
                self.document.update(update["$set"])
            return SimpleNamespace(matched_count=int(matched))
        if "$or" in query:
            now = query["$or"][1]["finalize_lease_until"]["$lt"]
            if self.document.get("finalize_lease_until", 0) >= now:
                return SimpleNamespace(matched_count=0)
            query = {key: value for key, value in query.items() if key != "$or"}
        assert query == {"_id": "import", "sync.state": "planned"}
        if self.document["sync"]["state"] != "planned":
            return SimpleNamespace(matched_count=0)
        self.document.update(deepcopy(update["$set"]))
        return SimpleNamespace(matched_count=1)


@pytest.fixture
def manifest(monkeypatch):
    manifest = Manifest()
    monkeypatch.setattr(ingest_manifest, "collection", lambda _: manifest)
    monkeypatch.setattr(
        ingest_manifest, "sections_collection", lambda _: SimpleNamespace(find=lambda _: [])
    )
    monkeypatch.setattr(url_sync, "ready_to_finalize", lambda *_: True)
    monkeypatch.setattr(
        source_ledger,
        "source_changes",
        lambda _: SimpleNamespace(find=lambda _: [{"kind": "removed", "page_key": "p1"}]),
    )
    monkeypatch.setattr(source_ledger, "load_ledger", lambda *_: {})
    return manifest


def finalize():
    return url_sync.finalize_sync("brain", "import", object(), object())


def test_duplicate_terminal_removal_only_sync(manifest, monkeypatch):
    settle = Mock(return_value=True)
    monkeypatch.setattr(url_sync, "_settle_removed", settle)
    assert finalize() == "updated"
    expected = manifest.find_one({"_id": "import"})
    assert expected["sync"]["result"]["pages_removed"] == 1
    # Even if readiness later changes, the terminal result is authoritative.
    monkeypatch.setattr(url_sync, "ready_to_finalize", Mock(return_value=False))
    assert finalize() == "updated"
    settle.assert_called_once()
    assert manifest.document == expected


def test_failed_terminal_returns_prior_outcome_without_settlement(manifest, monkeypatch):
    manifest.document["sync"].update(state="failed", outcome="failed")
    settle = Mock(side_effect=AssertionError("terminal replay settled"))
    monkeypatch.setattr(url_sync, "_settle_removed", settle)
    assert finalize() == "failed"
    settle.assert_not_called()


@pytest.mark.parametrize("raise_late", [False, True])
def test_overlapping_stale_final_write_cannot_replace_winner(manifest, monkeypatch, raise_late):
    # Simulate another delivery completing after the losing delivery reads
    # 'planned', but before its success/failure write. This tests manifest CAS,
    # not exactly-once source settlement in truly overlapping deliveries.
    winner = {
        **manifest.document["sync"],
        "state": "finalized",
        "outcome": "updated",
        "result": {"pages_removed": 1},
    }

    def settle(*_):
        manifest.document["sync"] = deepcopy(winner)
        if raise_late:
            raise RuntimeError("stale worker failed")
        return False

    monkeypatch.setattr(url_sync, "_settle_removed", settle)
    if raise_late:
        with pytest.raises(RuntimeError, match="stale worker failed"):
            finalize()
    else:
        assert finalize() == "updated"
    assert manifest.document["sync"] == winner
    assert finalize() == "updated"


def test_failed_attempt_stays_retryable_then_terminal(manifest, monkeypatch):
    settle = Mock(side_effect=RuntimeError("retryable"))
    monkeypatch.setattr(url_sync, "_settle_removed", settle)
    for attempt in range(1, url_sync.MAX_FINALIZE_ATTEMPTS + 1):
        with pytest.raises(RuntimeError, match="retryable"):
            finalize()
        assert manifest.document["sync"]["attempts"] == attempt
    assert manifest.document["sync"]["state"] == "failed"
    assert finalize() is None
    assert settle.call_count == url_sync.MAX_FINALIZE_ATTEMPTS


def test_crawler_known_page_cap_keeps_full_ledger_for_rechecks(monkeypatch):
    live = {
        f"https://site.test/{i}": LedgerPage(
            source_id="site", page_key=f"https://site.test/{i}",
            url=f"https://site.test/{i}", page_hash=f"hash{i}",
        )
        for i in range(5001)
    }
    requests = []

    def crawl(request):
        requests.append(request)
        return []

    def recheck(classified, spec, fetch_pages, *, budget):
        assert len(spec.last_seen_source_keys) == 5001
        fetch_pages("https://site.test/5000")
        return classified

    monkeypatch.setattr(url_sync, "recheck_unseen_previous_pages", recheck)
    url_sync._crawl(SimpleNamespace(crawl_pages=crawl), {"url": "https://site.test"}, "run", live)
    assert len(requests[0].known_pages) == 5000
    assert [page.url for page in requests[1].known_pages] == ["https://site.test/5000"]
    assert requests[0].idempotency_key == "run"
    assert requests[1].idempotency_key.startswith("run:recheck:")


def test_plan_sync_retry_idempotency_key_covers_rechecks(monkeypatch):
    """Use the per-attempt crawl key for both the root crawl and rechecks."""
    live = {
        "https://site.test/a": LedgerPage(
            source_id="site", page_key="https://site.test/a",
            url="https://site.test/a", page_hash="hash-a",
        )
    }
    requests = []

    def crawl(request):
        requests.append(request)
        return []

    def recheck(classified, spec, fetch_pages, *, budget):
        del spec, budget
        fetch_pages("https://site.test/a")
        return classified

    monkeypatch.setattr(source_ledger, "load_ledger", lambda _brain_id, _source_id: live)
    monkeypatch.setattr(url_sync, "recheck_unseen_previous_pages", recheck)
    monkeypatch.setattr(
        "src.core.saving.ingest_manifest.collection",
        lambda _brain_id: SimpleNamespace(find_one=lambda _query: None),
    )
    with pytest.raises(CrawlerFailedError, match="None of the pages"):
        url_sync.plan_sync(
            "brain", "run",
            {
                "url": "https://site.test",
                "source_id": "site",
                "crawl_idempotency_key": "run:1",
            },
            SimpleNamespace(crawl_pages=crawl),
            staged=True,
        )
    assert requests[0].idempotency_key == "run:1"
    assert requests[1].idempotency_key.startswith("run:1:recheck:")
