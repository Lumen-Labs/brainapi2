from __future__ import annotations

import os

import httpx
import pytest

from src.lib.crawler.client_lumen import LumenCrawlerClient
from url_sync_harness import Brain

CRAWLER = os.getenv("URL_SYNC_CRAWLER_URL")
SITE = "https://example.com"
READY = CRAWLER and os.getenv("INGEST_TEST_MONGO_URI") and os.getenv("PROGRESSIVE_POSTGRES_TEST_URI")

pytestmark = pytest.mark.skipif(not READY, reason="Start lumen-crawler apps/api/scripts/sync-fixture.ts and set URL_SYNC_CRAWLER_URL")

FILLER = {word: " ".join([f"{word} guidance paragraph."] * 90) for word in ("alpha", "beta", "gamma", "delta")}


def html(title, sections, links=()):
    body = "".join(f"<h2>{name}</h2><p>{text}</p>" for name, text in sections)
    anchors = "".join(f'<a href="{link}">{link}</a> ' for link in links)
    return f"<html><head><title>{title}</title></head><body><article><h1>{title}</h1>{body}<p>{anchors}</p></article></body></html>"


def version(number):
    links = ["/fees", "/dates", "/people", "/old", "/stable", "/about"] + (["/new", "/moved"] if number == 2 else [])
    fee, extra = ("45 euros", []) if number == 2 else ("30 euros", [("Paper forms", FILLER["gamma"] + " Paper form P-1 is accepted.")])
    pages = {
        "/": html("Home", [("Welcome", "Start here.")], links),
        "/fees": html("Fees", [("Standard", f"{FILLER['alpha']} The standard fee is {fee}."), ("Refunds", FILLER["beta"] + " Refunds take 10 days."), *extra]),
        "/dates": html("Dates", [("Deadline", f"Applications close on {'15 May' if number == 2 else '1 April'}.")]),
        "/people": html("People", [("Head", "The office is led by Dana Reyes.")]),
        "/stable": html("Stable", [("Hours", "Open from nine to five.")]),
        "/about": html("About", [("History", "Founded in 1999.")]),
    }
    if number == 1:
        pages["/old"] = html("Old", [("Notice", "The temporary counter is on floor 2.")])
        pages["/moving"] = html("Guide", [("Guide", "Bring your passport.")])
        pages["/"] = html("Home", [("Welcome", "Start here.")], [*links, "/moving"])
    else:
        pages["/new"] = html("New", [("Online", "You can now apply online.")])
        pages["/moved"] = html("Guide", [("Guide", "Bring your passport.")])
    site = {f"{SITE}{path}": {"html": body} for path, body in pages.items()}
    if number == 2:
        site[f"{SITE}/moving"] = {"redirect": f"{SITE}/moved"}
    return site


QUESTIONS = [
    ("standard fee is 45 euros", "standard fee is 30 euros"),
    ("Applications close on 15 May", "Applications close on 1 April"),
    ("You can now apply online", None),
    (None, "temporary counter is on floor 2"),
    (None, "Paper form P-1 is accepted"),
    ("Refunds take 10 days", None),
    ("led by Dana Reyes", None),
    ("Founded in 1999", None),
    ("Bring your passport", None),
]


@pytest.fixture(params=["mongo", "postgres"])
def brain(request, monkeypatch):
    built = Brain(request.param, monkeypatch)
    built.site = LumenCrawlerClient(api_key="test-key", endpoint=CRAWLER, sleep=lambda _: __import__("time").sleep(0.05))
    yield built
    built.close()


def publish(number):
    httpx.put(f"{CRAWLER}/fixture", json=version(number)).raise_for_status()


def test_brain_follows_the_site_from_v1_to_v2(brain, monkeypatch):
    monkeypatch.setattr("url_sync_harness.ROOT", f"{SITE}/")
    publish(1)
    first = brain.sync()
    assert first["sync"]["outcome"] == "updated", first["sync"]
    total = first["sync"]["counts"]["characters"]
    publish(1)
    idle = brain.sync()
    assert idle["sync"]["outcome"] == "unchanged", idle["sync"]
    assert httpx.get(f"{CRAWLER}/fixture/cleaned").json() == []
    publish(2)
    second = brain.sync()
    if second["sync"]["outcome"] == "held":
        second = brain.sync(approved_change=second["sync"]["hold"]["change_hash"])
    assert second["sync"]["outcome"] == "updated", second["sync"]
    assert second["sync"]["counts"]["characters"] < total * 0.6
    passages, facts = "\n".join(brain.texts()), "\n".join(brain.open_facts())
    for fresh, stale in QUESTIONS:
        for found in (passages, facts):
            assert fresh is None or found.count(fresh) == 1, fresh
            assert stale is None or stale not in found, stale
    now = brain.ask("What is the fee?")
    for question in ("What was it before?", "What was the previous fee?", "What did this page say previously?"):
        past = brain.ask(question)
        for _, stale in QUESTIONS:
            if stale:
                assert not any(stale in text for found in now for text in found), stale
                assert [text.startswith("[superseded] ") for text in past[0] if stale in text] == [True], stale
                assert sum(stale in text for text in past[1]) == 1, stale
    publish(2)
    assert brain.sync()["sync"]["outcome"] == "unchanged"
