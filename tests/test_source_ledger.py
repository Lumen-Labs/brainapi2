from __future__ import annotations

from src.adapters.interfaces.crawler import CrawledArea, CrawledPage
from src.core.saving import source_guard
from src.core.saving.source_ledger import (
    LedgerPage,
    LedgerSection,
    diff_page,
    moved_pages,
    page_units,
    prefer_canonical,
    settle_page,
    stable_hash,
)

URL = "https://a.test/page"


def page(areas, digest="h1", url=URL, **extra):
    return CrawledPage(
        url=url, text="x", content_hash=digest,
        areas=[area if isinstance(area, CrawledArea) else CrawledArea(id=area[0], heading=area[0], text=area[1]) for area in areas],
        **extra,
    )


def long(word):
    return (word + " ") * (3000 // len(word))


def test_rotating_email_token_and_trailing_spaces_do_not_change_the_hash():
    assert stable_hash("a [mail](/cdn-cgi/l/email-protection#aa11)  \n") == stable_hash(
        "a [mail](/cdn-cgi/l/email-protection#ff99)")
    assert stable_hash("price 10") != stable_hash("price 11")


def test_short_page_is_one_unit_and_long_page_splits():
    assert len(page_units(page([("a", "one"), ("b", "two")]).areas)) == 1
    assert [unit[0] for unit in page_units(page([("a", long("a")), ("b", long("b"))]).areas)] == ["a", "b"]


def test_every_kept_area_lands_in_exactly_one_unit():
    areas = page([("a", long("intro")), ("a/x", long("x")), ("a/y", long("y")), ("b", "tail")]).areas
    used = [area.id for _, members, _ in page_units(areas) for area in members]
    assert sorted(used) == ["a", "a/x", "a/y", "b"]


def test_reordered_and_renamed_sections_are_not_changes():
    first = diff_page("s", page([("a", long("a")), ("b", long("b"))]), None)
    swapped = diff_page("s", page([("b", long("b")), ("a", long("a"))], "h2"), first.next_page)
    assert not swapped.is_change


def test_repeated_headings_get_separate_keys():
    change = diff_page("s", page([("a", long("one")), ("a", long("two")), ("b", long("b"))]), None)
    keys = [section.key for section in change.pending]
    assert len(keys) == len(set(keys))


def test_edit_keeps_key_and_removed_section_is_reported():
    first = diff_page("s", page([("a", long("a")), ("b", long("b")), ("c", long("c"))]), None)
    keys = {section.area_id: section.key for section in first.pending}
    change = diff_page("s", page([("a", long("a")), ("b", long("new"))], "h2"), first.next_page)
    assert [section.key for section in change.pending] == [keys["b"]]
    assert [section.key for section in change.removed] == [keys["c"]]


def test_page_without_usable_text_is_not_reported_as_removed():
    first = diff_page("s", page([("a", "text")]), None)
    assert diff_page("s", page([CrawledArea(id="a", heading="a", text="menu", chrome=True)], "h2"), first.next_page) is None


def test_failed_section_keeps_old_entry_and_forces_a_recheck():
    first = diff_page("s", page([("a", long("a")), ("b", long("b"))]), None).next_page
    change = diff_page("s", page([("a", long("new")), ("b", long("b"))], "h2"), first)
    settled = settle_page(change, first, set())
    assert settled.page_hash is None
    assert {section.hash for section in settled.sections} == {section.hash for section in first.sections}


def test_redirected_page_counts_as_moved_only_when_the_target_is_live():
    ledger = {"https://a.test/old": LedgerPage(source_id="s", page_key="https://a.test/old", url="https://a.test/old")}
    moved = page([("a", "x")], url="https://a.test/new", requested_url="https://a.test/old")
    assert moved_pages([moved], ledger) == {"https://a.test/old"}
    assert moved_pages([moved.model_copy(update={"skip_reason": "Unavailable"})], ledger) == set()


def test_exact_address_wins_over_a_duplicate():
    other = page([("a", "x")], requested_url="https://a.test/page-copy")
    exact = page([("a", "y")], requested_url=URL)
    assert prefer_canonical([other, exact]) == [exact]


def entries(count):
    return {
        f"k{index}": LedgerPage(
            source_id="s", page_key=f"k{index}", url=f"https://a.test/{index}", page_hash="h",
            sections=[LedgerSection(key=f"k{index}#page", area_id="page", hash=str(index), chars=100)],
        ) for index in range(count)
    }


def test_guard_limits_and_approval():
    assert source_guard.evaluate({}, [], set()) is None
    assert source_guard.evaluate(entries(10), [], {"k1", "k2"}) is None
    hold = source_guard.evaluate(entries(10), [], {"k1", "k2", "k3"})
    assert hold
    assert source_guard.evaluate(entries(10), [], {"k1", "k2", "k3"}, approved=hold.change_hash) is None
    assert source_guard.evaluate(entries(10), [], {"k1", "k2", "k4"}, approved=hold.change_hash)
    assert source_guard.evaluate(entries(3), [], {"k1"}) is None
