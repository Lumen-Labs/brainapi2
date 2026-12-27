from __future__ import annotations

import pytest

from src.adapters.interfaces.crawler import CrawledArea
from src.core.saving import source_ledger
from src.core.saving.source_ledger import diff_page, share_sections
from test_source_ledger import long, page
from test_url_sync_e2e import big, brain

__all__ = ["brain"]


def state(brain):
    return brain.texts(), brain.open_facts()


def repeat(brain, path, own, *shared):
    brain.site.put(path, {own: big(own), **{word: big(word) for word in shared}})


@pytest.fixture
def copies(brain):
    brain.site.pages.clear()
    for name in ("one", "two", "three"):
        repeat(brain, f"/{name}", name, "alpha", "beta")
    return brain


def count(brain, word):
    return sum(word in text for text in brain.texts())


def ledger(brain):
    return source_ledger.load_ledger(brain.id, "site-1")


def test_text_on_many_pages_is_read_once(copies):
    first = copies.sync()
    assert first["sync"]["outcome"] == "updated"
    assert first["sync"]["counts"]["added"] == 3
    assert first["progress"]["total"] == 5
    assert len(copies.ingested) == len(copies.chunks()) == len(copies.open_facts()) == 5
    assert all(len(item.sections) == 3 and item.page_hash for item in ledger(copies).values())
    again = copies.sync()
    assert again["sync"]["outcome"] == "unchanged"
    assert len(copies.ingested) == 5


def test_page_made_only_of_known_text_costs_nothing(copies):
    copies.sync()
    copies.site.put("/index", {"alpha": big("alpha"), "beta": big("beta")})
    added = copies.sync()
    assert added["sync"]["outcome"] == "updated"
    assert added["sync"]["counts"]["characters"] == added["progress"]["total"] == 0
    assert len(copies.ingested) == 5
    before = state(copies)
    copies.undo(added)
    assert state(copies) == before
    assert copies.sync()["sync"]["outcome"] == "unchanged"


@pytest.mark.parametrize("path", ["/one", "/three"])
def test_text_stays_until_the_last_page_drops_it(copies, path):
    copies.sync()
    before = state(copies)
    copies.site.status(path, 404)
    removed = copies.sync()
    assert removed["sync"]["outcome"] == "updated"
    assert count(copies, "alpha") == count(copies, "beta") == 1
    assert count(copies, path[1:]) == 0
    assert len(copies.open_facts()) == 4
    copies.undo(removed)
    assert state(copies) == before


def test_last_page_that_drops_it_closes_it(copies):
    copies.sync()
    for name in ("one", "two"):
        repeat(copies, f"/{name}", name, "beta")
        copies.sync()
        assert count(copies, "alpha") == 1
    repeat(copies, "/three", "three", "beta")
    copies.sync()
    assert count(copies, "alpha") == 0
    assert count(copies, "beta") == 1
    assert len(copies.open_facts()) == 4


def test_every_page_dropping_it_together_closes_it(copies):
    copies.sync()
    before = state(copies)
    for name in ("one", "two", "three"):
        repeat(copies, f"/{name}", name, "beta")
    update = copies.sync()
    assert count(copies, "alpha") == 0
    assert len(copies.open_facts()) == 4
    copies.undo(update)
    assert state(copies) == before


@pytest.mark.parametrize("path", ["/one", "/three"])
def test_edit_on_one_page_keeps_the_text_other_pages_still_show(copies, path):
    copies.sync()
    before = state(copies)
    copies.site.put(path, {path[1:]: big(path[1:]), "alpha": big("changed"), "beta": big("beta")})
    update = copies.sync()
    assert update["progress"]["total"] == 1
    assert count(copies, "alpha") == count(copies, "changed") == 1
    assert len(copies.open_facts()) == 6
    copies.undo(update)
    assert state(copies) == before


def test_edit_on_every_page_is_read_once_and_undone_everywhere(copies):
    copies.sync()
    before = state(copies)
    for name in ("one", "two", "three"):
        copies.site.put(f"/{name}", {name: big(name), "alpha": big("changed"), "beta": big("beta")})
    update = copies.sync()
    assert update["progress"]["total"] == 1
    assert count(copies, "alpha") == 0
    assert count(copies, "changed") == 1
    assert len(copies.open_facts()) == 5
    copies.undo(update)
    assert state(copies) == before
    assert copies.sync()["sync"]["outcome"] == "unchanged"


def test_failed_repeated_text_is_retried_for_every_page(copies):
    copies.failing.add("alpha")
    first = copies.sync()
    assert first["sync"]["outcome"] == "partial"
    assert all(item.page_hash is None and len(item.sections) == 2 for item in ledger(copies).values())
    copies.failing.clear()
    again = copies.sync()
    assert again["progress"]["total"] == 1
    assert count(copies, "alpha") == 1
    assert all(item.page_hash and len(item.sections) == 3 for item in ledger(copies).values())


def test_removing_the_import_that_stored_it_makes_other_pages_read_it_again(copies):
    first = copies.sync()
    repeat(copies, "/four", "four", "alpha")
    copies.sync()
    source_ledger.forget_import(copies.id, first["task_id"])
    kept = ledger(copies)
    assert len(kept) == 1
    assert all(item.page_hash is None and len(item.sections) == 1 for item in kept.values())


def test_newer_page_keeps_text_from_an_undone_update(copies):
    copies.sync()
    repeat(copies, "/four", "four", "delta")
    older = copies.sync()
    repeat(copies, "/five", "five", "delta")
    copies.sync()
    copies.undo(older)
    assert count(copies, "four") == 0
    assert count(copies, "delta") == count(copies, "five") == 1


def test_staged_run_reads_repeated_text_once(copies, monkeypatch, tmp_path):
    result = copies.staged_sync(monkeypatch, tmp_path)
    assert result["sync"]["outcome"] == "updated"
    assert len(copies.chunks()) == 5


def changes_for(*pages):
    found = {}
    for number, areas in enumerate(pages):
        url = f"https://a.test/{number}"
        found[url] = diff_page("s", page(areas, url=url), None)
    share_sections(found, {}, set())
    return list(found.values())


def same(area_id):
    return CrawledArea(id=area_id, heading="Same", text=long("same"))


def test_repeats_inside_one_page_are_read_once():
    change = changes_for([same("a"), same("b"), ("c", long("c"))])[0]
    assert len(change.pending) == 2
    assert [section.key for section in change.shared] == [change.pending[0].key]
    assert change.removed == []


def test_editing_one_of_two_repeats_keeps_the_other():
    first = changes_for([same("a"), same("b")])[0].next_page
    url = first.page_key
    change = diff_page("s", page([same("a"), ("b", long("new"))], "h2", url=url), first)
    share_sections({url: change}, {url: first}, set())
    assert change.pending[0].key != first.sections[0].key
    assert change.next_page.sections[0].key == first.sections[0].key
    assert change.removed == []
