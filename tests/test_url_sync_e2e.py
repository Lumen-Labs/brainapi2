from __future__ import annotations

import os

import pytest

from src.core.saving import source_ledger, url_sync
from src.lib.crawler.errors import CrawlerFailedError
from url_sync_harness import ROOT, Brain

BACKENDS = [
    name for name, needed in (
        ("mongo", ("INGEST_TEST_MONGO_URI", "PROGRESSIVE_POSTGRES_TEST_URI")),
        ("postgres", ("PROGRESSIVE_POSTGRES_TEST_URI",)),
    ) if all(os.getenv(item) for item in needed)
]


@pytest.fixture(params=BACKENDS or [pytest.param("none", marks=pytest.mark.skip(reason="No disposable databases"))])
def brain(request, monkeypatch):
    built = Brain(request.param, monkeypatch)
    for index in range(1, 7):
        built.site.put(f"/p{index}", {"intro": f"Page {index} intro", "price": f"Page {index} costs {index} euros"})
    yield built
    built.close()


def big(word):
    return " ".join([word] * 700)


def test_unchanged_site_writes_nothing_on_second_run(brain):
    first = brain.sync()
    assert first["status"] == "completed"
    assert first["sync"]["outcome"] == "updated"
    assert first["sync"]["counts"]["added"] == 6
    ingested, stored, cleaned = len(brain.ingested), len(brain.chunks()), len(brain.site.cleaned)
    second = brain.sync()
    assert second["status"] == "completed"
    assert second["sync"]["outcome"] == "unchanged"
    assert second["sync"]["counts"]["unchanged"] == 6
    assert second["sync"]["counts"]["characters"] == 0
    assert (len(brain.ingested), len(brain.chunks()), len(brain.site.cleaned)) == (ingested, stored, cleaned)


def test_one_edit_replaces_one_section_and_keeps_history(brain):
    brain.site.put("/long", {"alpha": big("alpha"), "beta": big("beta"), "gamma": big("gamma")})
    brain.sync()
    before = len(brain.chunks())
    brain.site.put("/long", {"alpha": big("alpha"), "beta": big("changed"), "gamma": big("gamma")})
    result = brain.sync()
    assert result["sync"]["outcome"] == "updated"
    assert result["progress"]["total"] == 1
    assert len(brain.chunks()) == before + 1
    assert len(brain.chunks(current=True)) == before
    assert any("changed" in text for text in brain.open_facts())
    assert not any("beta" in text for text in brain.open_facts())


def test_removed_section_and_missing_page_are_closed_with_their_facts(brain):
    brain.site.put("/long", {"alpha": big("alpha"), "beta": big("beta"), "gamma": big("gamma")})
    brain.sync()
    brain.site.put("/long", {"alpha": big("alpha"), "gamma": big("gamma")})
    brain.site.status("/p3", 404)
    result = brain.sync()
    assert result["sync"]["outcome"] == "updated"
    assert result["sync"]["result"]["pages_removed"] == 1
    assert not any("beta" in text or "Page 3" in text for text in brain.texts())
    assert not any("beta" in text or "Page 3" in text for text in brain.open_facts())
    assert any("beta" in chunk.text for chunk in brain.chunks())
    assert brain.sync()["sync"]["outcome"] == "unchanged"


def test_page_that_returns_after_removal_is_added_again(brain):
    brain.sync()
    brain.site.status("/p3", 404)
    brain.sync()
    brain.site.status("/p3", 200)
    result = brain.sync()
    assert result["sync"]["counts"]["added"] == 1
    assert any("Page 3" in text for text in brain.texts())
    assert any("Page 3" in text for text in brain.open_facts())


@pytest.mark.parametrize("status", [401, 403, 408, 429, 500, 503])
def test_temporary_failures_never_remove_anything(brain, status):
    brain.sync()
    before = brain.texts()
    brain.site.status("/p2", status)
    result = brain.sync()
    assert result["sync"]["counts"]["removed"] == 0
    assert brain.texts() == before


def test_page_that_could_not_be_cleaned_is_kept_and_reported(brain):
    brain.sync()
    before = brain.texts()
    brain.site.pages[f"{ROOT}/p2"]["unclean"] = True
    result = brain.sync()
    assert result["sync"]["counts"]["removed"] == 0
    assert result["sync"]["counts"]["unreadable"] == 1
    assert result["sync"]["counts"]["checked"] == 5
    assert brain.texts() == before


def test_page_limit_never_removes_pages(brain):
    brain.sync()
    before = brain.texts()
    brain.site.limit = 2
    result = brain.sync(max_pages=2)
    assert result["sync"]["counts"]["removed"] == 0
    assert brain.texts() == before


def test_unreadable_site_fails_and_keeps_the_ledger(brain):
    brain.sync()
    ledger = source_ledger.load_ledger(brain.id, "site-1")
    for index in range(1, 7):
        brain.site.status(f"/p{index}", 503)
    with pytest.raises(CrawlerFailedError):
        brain.sync()
    assert source_ledger.load_ledger(brain.id, "site-1") == ledger


def test_failed_section_does_not_advance_and_is_retried(brain):
    brain.sync()
    brain.site.put("/p2", {"intro": "Page 2 intro", "price": "Page 2 costs 99 euros"})
    brain.failing = {"99 euros"}
    result = brain.sync()
    assert result["status"] == "failed"
    assert result["sync"]["outcome"] == "failed"
    page = source_ledger.load_page(brain.id, "site-1", f"{ROOT}/p2")
    assert page.page_hash is None
    assert any("Page 2 costs 2 euros" in text for text in brain.texts())
    brain.failing = set()
    result = brain.sync()
    assert result["sync"]["outcome"] == "updated"
    assert any("99 euros" in text for text in brain.texts())
    assert not any("Page 2 costs 2 euros" in text for text in brain.texts())


def test_many_changed_pages_go_live_without_approval(brain):
    brain.sync()
    for index in range(1, 7):
        brain.site.put(f"/p{index}", {"intro": f"Page {index} intro", "price": f"Page {index} costs {index}00 euros"})
    result = brain.sync()
    assert result["sync"]["outcome"] == "updated"
    assert result["sync"]["undoable"]
    assert len(result["sync"]["changes"]) == 6
    assert sum("00 euros" in text for text in brain.texts()) == 6


def test_large_loss_is_held_until_the_exact_change_is_approved(brain):
    brain.sync()
    before = brain.texts()
    for index in range(1, 6):
        brain.site.put(f"/p{index}", {"intro": f"Rewritten {index}"})
    held = brain.sync()
    assert held["status"] == "completed"
    assert held["sync"]["outcome"] == "held"
    assert held["progress"]["total"] == 0
    assert brain.texts() == before
    again = brain.sync(approved_change="0" * 64)
    assert again["sync"]["outcome"] == "held"
    approved = brain.sync(approved_change=held["sync"]["hold"]["change_hash"])
    assert approved["sync"]["outcome"] == "updated"
    assert sum("Rewritten" in text for text in brain.texts()) == 5


def test_mass_removal_is_held(brain):
    brain.sync()
    for index in range(1, 4):
        brain.site.status(f"/p{index}", 404)
    held = brain.sync()
    assert held["sync"]["outcome"] == "held"
    assert held["sync"]["counts"]["removed"] == 3
    assert any("Page 1" in text for text in brain.texts())


def test_two_sites_in_one_brain_stay_separate(brain):
    brain.sync("site-1")
    count = len(brain.chunks())
    brain.sync("site-2")
    assert len(source_ledger.load_ledger(brain.id, "site-2")) == 6
    assert len(source_ledger.load_ledger(brain.id, "site-1")) == 6
    assert len(brain.chunks()) == count
    assert brain.sync("site-1")["sync"]["outcome"] == "unchanged"


def test_existing_import_is_adopted_without_duplicates(brain):
    brain.plain()
    assert len(brain.chunks(current=True)) == 6
    result = brain.sync()
    assert result["sync"]["first_run"]
    assert result["sync"]["result"]["passages_adopted"] == 6
    current = brain.chunks(current=True)
    assert len(current) == 6
    assert all(chunk.metadata.get("sync_source_id") == "site-1" for chunk in current)
    assert len(brain.open_facts()) == 6
    assert brain.sync()["sync"]["outcome"] == "unchanged"


def test_plain_reimport_keeps_every_section_and_writes_nothing_twice(brain):
    brain.plain()
    before = len(brain.chunks())
    brain.plain()
    assert len(brain.chunks()) == before


def test_fact_with_another_live_source_stays_open(brain):
    brain.sync()
    pages = {chunk.metadata["page_key"]: chunk for chunk in brain.chunks()}
    fact = brain.add_fact(pages[f"{ROOT}/p3"], pages[f"{ROOT}/p4"])
    brain.site.status("/p3", 404)
    brain.sync()
    _, triples = brain.graph.nodes_and_edges_citing(brain.id, [str(pages[f"{ROOT}/p4"].id)], [])
    kept = next(triple[1] for triple in triples if triple[1].uuid == fact)
    assert not (kept.properties or {}).get("invalid_at")


def test_finalize_is_idempotent(brain):
    first = brain.sync()
    before = (brain.texts(), source_ledger.load_ledger(brain.id, "site-1"), brain.open_facts())
    url_sync.finalize_sync(brain.id, first["task_id"], brain.data, brain.graph)
    texts, ledger, facts = before
    assert brain.texts() == texts
    assert brain.open_facts() == facts
    assert {key: page.sections for key, page in source_ledger.load_ledger(brain.id, "site-1").items()} == {
        key: page.sections for key, page in ledger.items()}
    assert brain.sync()["sync"]["outcome"] == "unchanged"


def test_repeated_fact_is_credited_to_the_new_passage_and_survives_the_old_one(brain):
    from types import SimpleNamespace
    from src.workers.tasks.ingestion import _credit_repeated_fact

    brain.sync()
    pages = {chunk.metadata["page_key"]: chunk for chunk in brain.chunks()}
    old, new = pages[f"{ROOT}/p3"], pages[f"{ROOT}/p4"]
    fact = f"fact-{str(old.id)[:12]}"

    def stored():
        _, triples = brain.graph.nodes_and_edges_citing(brain.id, [str(old.id)], [])
        return next(triple[1] for triple in triples if triple[1].uuid == fact)

    repeated = SimpleNamespace(properties={"source_chunk_ids": [str(new.id)]})
    assert _credit_repeated_fact(stored(), repeated, brain.id)
    brain.site.status("/p3", 404)
    brain.sync()
    assert not (stored().properties or {}).get("invalid_at")
    brain.site.status("/p4", 404)
    brain.sync()
    assert (stored().properties or {}).get("invalid_at")
    assert not _credit_repeated_fact(stored(), repeated, brain.id)


def test_staged_runs_publish_then_settle(brain, monkeypatch, tmp_path):
    first = brain.staged_sync(monkeypatch, tmp_path)
    assert (first["status"], first["sync"]["outcome"]) == ("completed", "updated")
    assert len(brain.chunks(current=True)) == 6
    second = brain.staged_sync(monkeypatch, tmp_path)
    assert (second["status"], second["sync"]["outcome"]) == ("completed", "unchanged")
    brain.site.put("/p2", {"intro": "Page 2 intro", "price": "Page 2 costs 99 euros"})
    brain.site.status("/p5", 404)
    third = brain.staged_sync(monkeypatch, tmp_path)
    assert (third["status"], third["sync"]["outcome"]) == ("completed", "updated")
    assert len(brain.chunks(current=True)) == 5
    assert any("99 euros" in text for text in brain.texts())


def test_coarse_dates_do_not_block_a_changed_section(brain, monkeypatch):
    monkeypatch.setenv("INGEST_EFFECTIVE_DATES_ENABLED", "1")
    brain.site.put("/p2", {"rule": "Effective January 2026 the fee is 5 euros"})
    brain.sync()
    brain.site.put("/p2", {"rule": "Effective March 2026 the fee is 9 euros"})
    result = brain.sync()
    assert result["sync"]["outcome"] == "updated"
    assert any("9 euros" in text for text in brain.texts())
    assert not any("5 euros" in text and "fee" in text for text in brain.texts())


def test_stuck_settlement_resumes_from_a_platform_poll(brain, monkeypatch):
    from src.core.saving import ingest_manifest

    calls = []
    with monkeypatch.context() as patched:
        patched.setattr(url_sync, "request_finalize", lambda *args: calls.append(args))
        result = brain.sync()
        assert result["status"] == "started"
        assert result["sync"]["outcome"] is None
    assert calls
    ingest_manifest.manifest_snapshot(brain.id, result["task_id"], internal=True)
    assert brain.snapshot(result["task_id"])["sync"]["outcome"] == "updated"


def test_removing_an_import_makes_the_next_check_read_the_site_again(brain):
    first = brain.sync()
    stored = len(brain.texts())
    source_ledger.forget_import(brain.id, first["task_id"])
    assert source_ledger.load_ledger(brain.id, "site-1") == {}
    again = brain.sync()
    assert again["sync"]["counts"]["added"] == 6
    assert len(brain.texts()) == stored


def test_removing_an_ordinary_import_leaves_the_ledger_alone(brain):
    plain = brain.plain()
    brain.sync()
    source_ledger.forget_import(brain.id, plain["task_id"])
    source_ledger.forget_import(brain.id, "missing")
    assert len(source_ledger.load_ledger(brain.id, "site-1")) == 6


def test_purging_a_later_unchanged_sync_keeps_pages_from_the_first_import(brain):
    first = brain.sync()
    second = brain.sync()
    source_ledger.forget_import(brain.id, second["task_id"])
    ledger = source_ledger.load_ledger(brain.id, "site-1")
    assert len(ledger) == 6
    assert all(page.import_id == first["task_id"] for page in ledger.values())
    assert not list(source_ledger.source_changes(brain.id).find({"import_id": second["task_id"]}))


def test_removal_only_finalize_replay_cannot_close_a_restored_page(brain):
    brain.sync()
    brain.site.status("/p3", 404)
    removed = brain.sync()
    assert removed["sync"]["outcome"] == "updated"
    assert removed["sync"]["result"]["pages_removed"] == 1
    assert url_sync.finalize_sync(brain.id, removed["task_id"], brain.data, brain.graph) == "updated"
    assert brain.snapshot(removed["task_id"])["sync"] == removed["sync"]

    brain.site.status("/p3", 200)
    brain.sync()
    before = (brain.texts(), brain.open_facts(), source_ledger.load_ledger(brain.id, "site-1"))
    assert url_sync.finalize_sync(brain.id, removed["task_id"], brain.data, brain.graph) == "updated"
    assert brain.snapshot(removed["task_id"])["sync"] == removed["sync"]
    assert (brain.texts(), brain.open_facts(), source_ledger.load_ledger(brain.id, "site-1")) == before
