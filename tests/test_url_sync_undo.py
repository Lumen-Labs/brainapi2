from __future__ import annotations

import pytest

from src.core.saving import source_ledger, sync_undo, url_sync
from test_url_sync_e2e import big, brain

__all__ = ["brain"]


def state(brain):
    return brain.texts(), brain.open_facts()


def price(brain, page, amount):
    brain.site.put(f"/p{page}", {"intro": f"Page {page} intro", "price": f"Page {page} costs {amount} euros"})


def test_undo_restores_edits_removals_and_new_pages(brain):
    brain.site.put("/long", {"alpha": big("alpha"), "beta": big("beta"), "gamma": big("gamma")})
    brain.sync()
    before = state(brain)
    brain.site.put("/long", {"alpha": big("alpha"), "beta": big("changed"), "delta": big("delta")})
    price(brain, 2, 99)
    brain.site.status("/p1", 404)
    brain.site.put("/new", {"intro": "A brand new page"})
    update = brain.sync()
    assert {page["kind"] for page in update["sync"]["changes"]} == {"added", "changed", "removed"}
    assert state(brain) != before
    undo = brain.undo(update)
    assert undo == {"state": "done", "result": {"pages_restored": 4, "pages_skipped": 0}}
    assert state(brain) == before


def another_process(brain):
    from src.adapters.graph import GraphAdapter
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    graph = GraphAdapter()
    graph.add_client(NetworkXGraphClient())
    return graph


def test_undo_from_a_process_with_an_older_graph_copy(brain, monkeypatch):
    brain.sync()
    before = state(brain)
    price(brain, 2, 99)
    brain.site.status("/p1", 404)
    other = another_process(brain)
    settle = url_sync._settle_removed

    def settle_after_other_process_reads(*args):
        other.graph._store.get_brain(brain.id)
        return settle(*args)

    monkeypatch.setattr(url_sync, "_settle_removed", settle_after_other_process_reads)
    update = brain.sync()
    assert state(brain) != before
    brain.graph = other
    brain.undo(update)
    assert state(brain) == before


def test_next_check_keeps_the_undone_update_out(brain):
    brain.sync()
    before = state(brain)
    price(brain, 2, 99)
    brain.site.status("/p1", 404)
    brain.site.put("/new", {"intro": "A brand new page"})
    brain.undo(brain.sync())
    again = brain.sync()
    assert again["sync"]["outcome"] == "unchanged"
    assert again["sync"]["counts"]["unchanged"] == 6
    assert again["progress"]["total"] == 0
    assert state(brain) == before


def test_undone_page_updates_when_the_site_changes_again(brain):
    brain.sync()
    price(brain, 2, 99)
    brain.undo(brain.sync())
    price(brain, 2, 150)
    result = brain.sync()
    assert result["sync"]["outcome"] == "updated"
    assert any("150 euros" in text for text in brain.texts())
    assert any("150 euros" in text for text in brain.open_facts())
    assert not any("costs 2 euros" in text or "99 euros" in text for text in brain.texts() + brain.open_facts())
    brain.undo(result)
    assert any("costs 2 euros" in text for text in brain.texts())
    price(brain, 2, 99)
    brain.sync()
    assert sum("99 euros" in text for text in brain.texts()) == 1
    assert sum("99 euros" in text for text in brain.open_facts()) == 1


def test_site_going_back_after_an_undo_changes_nothing(brain):
    brain.sync()
    before = state(brain)
    price(brain, 2, 99)
    brain.undo(brain.sync())
    price(brain, 2, 2)
    assert brain.sync()["sync"]["outcome"] == "unchanged"
    assert state(brain) == before


def test_updates_undo_newest_first(brain):
    brain.sync()
    original = state(brain)
    price(brain, 2, 99)
    first = brain.sync()
    middle = state(brain)
    price(brain, 2, 150)
    second = brain.sync()
    assert brain.undo(second)["result"]["pages_restored"] == 1
    assert state(brain) == middle
    assert brain.undo(first)["result"]["pages_restored"] == 1
    assert state(brain) == original
    assert brain.sync()["sync"]["outcome"] == "unchanged"


def test_older_update_leaves_newer_page_versions_alone(brain):
    brain.sync()
    price(brain, 2, 99)
    price(brain, 3, 77)
    first = brain.sync()
    price(brain, 2, 150)
    brain.sync()
    assert brain.undo(first)["result"] == {"pages_restored": 1, "pages_skipped": 1}
    assert any("150 euros" in text for text in brain.texts())
    assert any("costs 3 euros" in text for text in brain.texts())


def test_undo_reopens_an_earlier_plain_import(brain):
    brain.sync()
    brain.site.put("/late", {"intro": "Late page text"})
    brain.plain()
    before = state(brain)
    update = brain.sync()
    assert update["sync"]["result"]["passages_adopted"] == 1
    brain.undo(update)
    assert state(brain) == before


def test_shared_fact_stays_open_and_unrelated_closures_stay_closed(brain):
    brain.sync()
    chunks = brain.chunks(current=True)
    priced = next(chunk for chunk in chunks if "costs 2 euros" in chunk.text)
    other = next(chunk for chunk in chunks if "costs 3 euros" in chunk.text)
    brain.add_fact(priced, other)
    retired = brain.add_fact(priced, priced)
    brain.graph.update_properties(
        retired, "relationship", brain_id=brain.id,
        new_properties={"valid_to": "2026-01-01T00:00:00Z", "invalid_at": "2026-01-01T00:00:00Z",
                        "retired_reason": "a person said so"},
    )
    before = brain.open_facts()
    price(brain, 2, 99)
    brain.undo(brain.sync())
    assert brain.open_facts() == before


def test_interrupted_undo_finishes_on_retry(brain, monkeypatch):
    brain.sync()
    before = state(brain)
    price(brain, 2, 99)
    price(brain, 3, 77)
    update = brain.sync()
    save, calls = source_ledger.save_page, []

    def flaky(*args):
        calls.append(args)
        if len(calls) == 2:
            raise ConnectionError("lost")
        return save(*args)

    monkeypatch.setattr(source_ledger, "save_page", flaky)
    with pytest.raises(ConnectionError):
        brain.undo(update)
    assert brain.snapshot(update["task_id"])["sync"]["undo"]["state"] == "requested"
    sync_undo.undo_sync(brain.id, update["task_id"], brain.data, brain.graph)
    assert brain.snapshot(update["task_id"])["sync"]["undo"]["state"] == "done"
    assert state(brain) == before


def test_undo_is_refused_when_it_makes_no_sense(brain):
    first = brain.sync()
    quiet = brain.sync()
    for run in (first, quiet):
        assert not run["sync"]["undoable"]
        with pytest.raises(sync_undo.UndoUnavailable):
            brain.undo(run)
    price(brain, 2, 99)
    update = brain.sync()
    price(brain, 3, 77)
    brain.sync(dispatch=False)
    with pytest.raises(sync_undo.UndoUnavailable):
        brain.undo(update)


def test_partial_update_can_be_undone(brain):
    brain.sync()
    before = state(brain)
    price(brain, 2, 99)
    price(brain, 3, 77)
    brain.failing.add("77 euros")
    update = brain.sync()
    assert update["sync"]["outcome"] == "partial"
    brain.undo(update)
    assert state(brain) == before


def test_staged_update_can_be_undone(brain, monkeypatch, tmp_path):
    brain.staged_sync(monkeypatch, tmp_path)
    before = state(brain)
    price(brain, 2, 99)
    update = brain.staged_sync(monkeypatch, tmp_path)
    assert update["sync"]["undoable"]
    assert brain.undo(update)["state"] == "done"
    assert state(brain) == before


def test_control_route_undoes_and_refuses(brain, monkeypatch):
    import asyncio
    import hashlib
    import hmac
    import time

    from fastapi import HTTPException

    from src.services.api.routes.tasks import control_import

    monkeypatch.setenv("USAGE_CONTEXT_SECRET", "test-secret")

    def call(task_id):
        stamp = str(int(time.time()))
        signed = f"ingest-control:{brain.id}:{task_id}:undo:{stamp}".encode()
        token = f"{stamp}.{hmac.new(b'test-secret', signed, hashlib.sha256).hexdigest()}"

        class Body:
            async def json(self):
                return {"action": "undo", "token": token}

        return asyncio.run(control_import(task_id, Body(), brain.id))

    first = brain.sync()
    with pytest.raises(HTTPException) as refused:
        call(first["task_id"])
    assert refused.value.status_code == 409
    price(brain, 2, 99)
    answer = call(brain.sync()["task_id"])
    assert answer["sync"]["undo"]["state"] == "done"
    assert not answer["sync"]["undoable"]


def test_neo4j_facts_reopen(monkeypatch):
    from uuid import uuid4

    from src.adapters.graph import GraphAdapter
    from src.constants.kg import Node, Predicate
    from src.core.saving.source_citations import close_orphaned_citing_facts, reopen_citing_facts
    from test_as_of_validity_neo4j_e2e import BRAIN_ID, _neo4j_connectable, _neo4j_required

    if not _neo4j_connectable():
        if _neo4j_required():
            pytest.fail("Neo4j is required")
        pytest.skip("No Neo4j")
    from src.lib.neo4j.client import Neo4jClient

    graph, tag = Neo4jClient(), uuid4().hex[:10]
    chunk, fact = f"chunk-{tag}", f"fact-{tag}"
    nodes = graph.add_nodes([
        Node(uuid=f"{tag}-a", name=f"{tag}-a", labels=["EVENT"], properties={"source_chunk_ids": [chunk]}),
        Node(uuid=f"{tag}-b", name=f"{tag}-b", labels=["VALUE"]),
    ], BRAIN_ID)
    graph.add_relationship(nodes[0], Predicate(
        uuid=fact, name="STATES", description="old", properties={"source_chunk_ids": [chunk]},
    ), nodes[1], BRAIN_ID)

    def closed():
        found, triples = graph.nodes_and_edges_citing(BRAIN_ID, [chunk], [])
        entities = [*found, *(triple[1] for triple in triples)]
        assert len(entities) == 2
        return [bool((item.properties or {}).get("valid_to") or (item.properties or {}).get("invalid_at"))
                for item in entities]

    adapter = GraphAdapter()
    adapter.add_client(graph)

    try:
        close_orphaned_citing_facts(adapter, BRAIN_ID, [chunk], "2026-12-24T00:00:00Z", reason=sync_undo.REMOVED)
        assert all(closed())
        assert reopen_citing_facts(adapter, BRAIN_ID, [chunk], reasons=sync_undo.SYNC_REASONS) == 2
        assert not any(closed())
    finally:
        graph._run_query("MATCH (n) WHERE n['uuid'] IN $ids DETACH DELETE n", BRAIN_ID, {"ids": [f"{tag}-a", f"{tag}-b"]})
        graph.driver.close()
