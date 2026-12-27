from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.core.saving import ingest_manifest, source_ledger, url_sync
from src.core.saving.source_ledger import LedgerPage, forget_import, forget_source


class MemoryCollection:
    def __init__(self, rows=None):
        self.rows = {row["_id"]: dict(row) for row in (rows or [])}

    def create_index(self, *args, **kwargs):
        return None

    def find(self, query):
        return [row for row in self.rows.values() if _matches(row, query)]

    def find_one(self, query):
        found = self.find(query)
        return dict(found[0]) if found else None

    def delete_many(self, query):
        doomed = [key for key, row in self.rows.items() if _matches(row, query)]
        for key in doomed:
            del self.rows[key]
        return SimpleNamespace(deleted_count=len(doomed))


def _matches(row, query):
    return all(row.get(key) == value for key, value in query.items())


def _page(page_id, source_id, import_id, page_key):
    page = LedgerPage(
        source_id=source_id,
        page_key=page_key,
        url=page_key,
        import_id=import_id,
        live=True,
        page_hash="h",
    )
    document = page.model_dump(mode="json")
    document["_id"] = page_id
    return document


def test_forget_import_only_removes_pages_and_changes_for_that_import(monkeypatch):
    pages = MemoryCollection(
        [
            _page("p-old", "site", "import-1", "https://a.test/old"),
            _page("p-new", "site", "import-2", "https://a.test/new"),
            _page("p-other", "other", "import-3", "https://b.test/x"),
        ]
    )
    changes = MemoryCollection(
        [
            {"_id": "c1", "import_id": "import-1", "kind": "page"},
            {"_id": "c2", "import_id": "import-2", "kind": "page"},
        ]
    )
    monkeypatch.setattr(source_ledger, "source_pages", lambda brain_id: pages)
    monkeypatch.setattr(source_ledger, "source_changes", lambda brain_id: changes)

    forget_import("brain", "import-2")

    assert set(pages.rows) == {"p-old", "p-other"}
    assert set(changes.rows) == {"c1"}
    assert pages.rows["p-old"]["source_id"] == "site"


def test_forget_source_still_clears_every_page_for_the_source(monkeypatch):
    pages = MemoryCollection(
        [
            _page("p-old", "site", "import-1", "https://a.test/old"),
            _page("p-new", "site", "import-2", "https://a.test/new"),
            _page("p-other", "other", "import-3", "https://b.test/x"),
        ]
    )
    monkeypatch.setattr(source_ledger, "source_pages", lambda brain_id: pages)

    forget_source("brain", "site")

    assert set(pages.rows) == {"p-other"}


def test_purge_task_uses_scoped_forget_import(monkeypatch):
    forgotten = []
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.load_effect",
        lambda brain_id, task_id: SimpleNamespace(
            task_id=task_id,
            ledger_incomplete=False,
            ledger_error=None,
        ),
    )
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.snapshots_for",
        lambda *args, **kwargs: ({}, {}, {}),
    )
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.build_plan",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.summarize",
        lambda plan: {"ok": True},
    )
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.claimed_chunk_ids",
        lambda *args, **kwargs: set(),
    )
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.claimed_workbook_ids",
        lambda *args, **kwargs: set(),
    )
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.confirm_digest",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "src.core.saving.source_ledger.forget_import",
        lambda brain_id, import_id: forgotten.append((brain_id, import_id)),
    )
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.apply_actions",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.mark_purged",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "src.core.saving.ingest_effects.BrainSink",
        lambda brain_id: object(),
    )

    from src.core.saving.ingest_effects import purge_task

    purge_task("brain", "import-2", digest="abc")
    assert forgotten == [("brain", "import-2")]


def test_public_activity_snapshot_resumes_stuck_finalize(monkeypatch):
    manifest = {
        "_id": "import",
        "pages": [],
        "sync": {
            "state": "planned",
            "source_id": "site",
            "counts": {"changed": 0},
            "attempts": 0,
        },
    }
    root = MagicMock()
    root.find_one.return_value = manifest
    sections = MagicMock()
    sections.find.return_value.sort.return_value = []
    resumed = []

    monkeypatch.setattr(url_sync, "ready_to_finalize", lambda *_: True)
    monkeypatch.setattr(
        url_sync,
        "request_finalize",
        lambda brain_id, import_id: resumed.append((brain_id, import_id)),
    )

    with patch(
        "src.core.saving.ingest_manifest.collection", return_value=root
    ), patch(
        "src.core.saving.ingest_manifest.sections_collection", return_value=sections
    ):
        result = ingest_manifest.manifest_snapshot("brain", "import")

    assert resumed == [("brain", "import")]
    assert result["sync"]["state"] == "planned"


def test_resume_finalize_honors_retry_cooldown(monkeypatch):
    calls = []
    monkeypatch.setattr(
        url_sync,
        "request_finalize",
        lambda brain_id, import_id: calls.append((brain_id, import_id)),
    )
    url_sync.resume_finalize(
        "brain",
        {
            "_id": "import",
            "finalize_requested_at": url_sync.time.time(),
            "sync": {"state": "planned"},
        },
    )
    assert calls == []
