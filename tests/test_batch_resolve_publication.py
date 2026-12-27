"""Offline batch resolver/publication tests with a durable-state double."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_ingest_publish_graph_rollback import (
    FakeGraph,
    _MemoryCollection,
    _node_op,
    _person,
    _rel,
    _rel_op,
)

from src.core.saving import batch_resolution as resolution
from src.core.saving import ingest_cancellation as cancellation
from src.core.saving import ingest_publication as publication
from src.core.saving import ingest_staging as staging
from src.core.saving.batch_resolve_lock import BatchLeaseLost
from src.core.saving.ingest_write_buffer import capture_operation

pytestmark = pytest.mark.usefixtures("memory_graph_touches")


def _mention(mid, surface, kind):
    return {"mention_id": mid, "surface": surface, "type": kind, "description": surface}


def extract(unit, name, relation="ISSUED", tip="Private Pilot Certificate"):
    return {
        "brain_id": "brain",
        "mentions": [_mention(unit + "a", name, "ORGANIZATION"), _mention(unit + "b", tip, "DOCUMENT")],
        "relationships": [{
            "tail_mention_id": unit + "a", "tip_mention_id": unit + "b",
            "source_chunk_id": unit, "source_key": unit,
            "name": relation, "description": "FAA issued the certificate",
            "description_embedding": [1.0, 0.1],
        }],
    }


@pytest.fixture
def scenario(monkeypatch):
    from src.workers.tasks import ingestion

    root, brain = "root", "brain"
    documents, data, refs = {}, {}, {}
    store = _MemoryCollection(documents)
    monkeypatch.setattr(cancellation, "_runs", lambda _: store)
    graph = FakeGraph()
    monkeypatch.setattr(resolution, "_recent", lambda *_: [])
    monkeypatch.setattr(resolution, "existing_mentions", lambda *_: [])
    monkeypatch.setattr(resolution, "existing_relationships", lambda *_: [])
    monkeypatch.setattr(resolution, "_remember_before_publication", lambda *_: None)
    monkeypatch.setattr(resolution, "identity_checkpoint", lambda **_: None)
    monkeypatch.setattr(publication, "load_output", lambda b, r, ref: deepcopy(data[ref]))
    monkeypatch.setattr(resolution, "load_output", lambda b, r, ref: deepcopy(data[ref]))

    def save_output(brain, root, uid, attempt, ops):
        ref = f"{uid}:{attempt}"
        data[ref] = deepcopy(ops)
        return ref

    monkeypatch.setattr(resolution, "save_output", save_output)

    def persist(payload, mapping, nodes):
        projected = {}
        for edge in payload["relationships"]:
            tail, tip = (mapping[edge[key]] for key in ("tail_mention_id", "tip_mention_id"))
            projected[tail] = _person(tail, nodes[tail]["name"])
            projected[tip] = _person(tip, nodes[tip]["name"])
        if projected:
            capture_operation(brain, _node_op(*projected.values()))
        for edge in payload["relationships"]:
            tail, tip = (mapping[edge[key]] for key in ("tail_mention_id", "tip_mention_id"))
            predicate = _rel(edge["uuid"], edge["name"], properties=edge["properties"])
            capture_operation(brain, _rel_op(projected[tail], predicate, projected[tip]))

    monkeypatch.setattr(ingestion, "persist_batch_extract", persist)

    def prepare(payloads, revision=None):
        messages = [{"kind": "source", "payload": {"data": {}}} for _ in payloads]
        staging.create_batch_run(brain, root, messages, text_batch=True, resolve_mode="batch")
        assert documents[root]["status"] == "batch_staging"
        units = list(documents[root]["units"].keys())
        for uid, payload in zip(units, payloads, strict=True):
            token = staging.claim_unit(brain, root, uid)
            ref = f"{uid}:extract"
            operations = [{"adapter": "batch", "method": "extract", "args": payload}]
            if revision and payload["relationships"][0]["source_key"] == revision:
                operations.insert(0, {"adapter": "revision", "method": "check_basis",
                                      "args": {"source_key": revision, "chunk_ids": ["old"]}})
            data[ref] = operations
            refs[uid] = ref
            assert staging.complete_unit(brain, root, uid, token, ref)
        assert documents[root]["status"] == "batch_publishing"
        with pytest.raises(RuntimeError, match="not publishable"):
            staging.next_publication_unit(brain, root)

    def resolve():
        return resolution.resolve_sealed_batch(
            brain, root, graph, None, decide=lambda profile, peers: peers[0]["id"]
        )

    def replay(brain, operation_id, operation):
        if operation["adapter"] == "revision":
            unit = operation["unit"]
            return staging.record_revision_publication_check(
                brain, root, unit["cursor"], unit["unit_id"], "skipped_ambiguous",
            )
        publication.replay_graph_operation(
            graph, brain, operation,
            record_touch=lambda touches: staging.record_graph_touch(brain, root, operation_id, touches),
        )

    def publish():
        while publication.publish_next_unit(brain, root, replay):
            pass

    return SimpleNamespace(
        prepare=prepare, resolve=resolve, publish=publish, graph=graph, documents=documents,
        data=data, refs=refs,
    )


def test_staged_batch_connects_variants_and_replay_is_idempotent(scenario):
    scenario.prepare([
        extract("a", "FAA"),
        extract("b", "Federal Aviation Administration", "REGULATES", "Flight Rules"),
        extract("c", "FAA"),
        extract("d", "Federal Aviation Administration"),
    ])
    result = scenario.resolve()
    assert result["resolve_state"] == "resolved"
    assert len(result["merge_ledger"]) == 8
    assert {unit["extract_output_ref"] for unit in result["units"].values()} == set(scenario.refs.values())
    assert len(scenario.graph.nodes) == 0
    scenario.publish()
    assert len(scenario.graph.nodes) == 3
    assert len(scenario.graph.edges) == 2
    assert len({edge["subject"] for edge in scenario.graph.edges.values()}) == 1
    issued = next(edge for edge in scenario.graph.edges.values() if edge["name"] == "ISSUED")
    assert set(issued["properties"]["source_chunk_ids"]) == {"a", "c", "d"}
    assert issued["properties"]["weight"] == issued["properties"]["corroboration"] == 3
    snapshot = deepcopy(scenario.graph.edges)
    scenario.publish()
    assert scenario.graph.edges == snapshot


def test_a_skipped_unit_leaves_no_exclusive_nodes(scenario, monkeypatch):
    from src.core.saving import source_revision_lock

    monkeypatch.setattr(source_revision_lock, "source_revision_guard", lambda *_: nullcontext())
    scenario.prepare([
        extract("a", "FAA", tip="Exclusive document"),
        extract("b", "Federal Aviation Administration"),
    ], revision="a")
    scenario.resolve()
    scenario.publish()
    assert len(scenario.graph.edges) == 1
    assert "Exclusive document" not in {node["name"] for node in scenario.graph.nodes.values()}
    assert len(scenario.graph.nodes) == 2


def test_batch_rollback_restores_preexisting_and_remerged_nodes(scenario):
    scenario.graph.add_nodes([_person("prior", "Prior record")], "brain")
    snapshot = deepcopy(scenario.graph.nodes)
    scenario.prepare([extract("a", "FAA"), extract("b", "Federal Aviation Administration")])
    scenario.resolve()
    scenario.publish()
    assert len(scenario.graph.nodes) == 3
    assert len(scenario.graph.edges) == 1
    scenario.documents["root"]["status"] = "batch_publish_partial"
    publication.rollback_published_run("brain", "root", Mock(), Mock(), scenario.graph)
    assert scenario.graph.nodes == snapshot
    assert not scenario.graph.edges


def test_lease_loss_cannot_bind_partial_results_and_can_retry(scenario, monkeypatch):
    scenario.prepare([extract("a", "FAA"), extract("b", "Federal Aviation Administration")])

    def lost(*_):
        raise BatchLeaseLost("injected before durable bind")

    monkeypatch.setattr(resolution, "_remember_before_publication", lost)
    with pytest.raises(BatchLeaseLost):
        scenario.resolve()
    assert scenario.documents["root"]["resolve_state"] == "extracting"
    assert scenario.documents["root"]["publication_cursor"] == 0
    assert not scenario.graph.nodes
    monkeypatch.setattr(resolution, "_remember_before_publication", lambda *_: None)
    scenario.resolve()
    scenario.publish()
    assert len(scenario.graph.nodes) == 2
    assert len(scenario.graph.edges) == 1


def test_order_and_extraction_worker_sweep():
    from src.core.saving.batch_identity import resolve_mentions

    def triples(concurrency, seed):
        units = [("a", "FAA"), ("b", "Federal Aviation Administration"), ("c", "FAA")]
        Random(seed).shuffle(units)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            extracted = {key: payload for (key, _), payload in zip(
                units, pool.map(lambda x: extract(*x), units), strict=True,
            )}
        outcome = resolve_mentions(
            [mention for x in extracted.values() for mention in x["mentions"]],
            decide=lambda _, peers: peers[0]["id"],
        )
        edges = resolution.resolve_relationships(extracted, outcome["by_mention"])
        nodes = outcome["nodes"]
        return {
            (nodes[row["tail_uuid"]]["ckey"], row["name"], nodes[row["tip_uuid"]]["ckey"])
            for rows in edges.values() for row in rows
        }

    baseline = triples(1, 0)
    assert len(baseline) == 1
    assert all(triples(workers, seed) == baseline for workers in (1, 4, 16) for seed in range(3))


def test_near_duplicate_stays_inside_endpoint_and_predicate_slot():
    a = extract("a", "FAA", "ASSIGNED_TO")
    b = extract("b", "FAA", "ASSIGNED TO")
    c = extract("c", "FAA", "REVOKED")
    reference = resolution.resolve_relationships(
        {"a": a, "b": b, "c": c},
        {"aa": "x", "ab": "y", "ba": "x", "bb": "y", "ca": "x", "cb": "y"},
    )
    assert reference["a"][0]["uuid"] == reference["b"][0]["uuid"]
    assert reference["c"][0]["uuid"] != reference["a"][0]["uuid"]


def test_recent_representative_requires_committed_run_and_live_node(monkeypatch):
    from src.constants.kg import Node
    from src.core.saving.batch_identity import resolve_mentions

    committed = Node(uuid="published", labels=["ORGANIZATION"], name="Federal Aviation Administration",
                     properties={"ckey": "known"})
    graph = SimpleNamespace(get_by_uuids=lambda ids, _: [committed] if "published" in ids else [])
    redis = SimpleNamespace(lrange=lambda *_: [
        b'{"run":"ok","nodes":[{"uuid":"published","name_embedding":[1,0]},{"uuid":"skipped","name_embedding":[1,0]}]}',
        b'{"run":"pending","nodes":[{"uuid":"invalid","name_embedding":[1,0]}]}',
    ])
    monkeypatch.setattr(resolution, "_redis_client", lambda: redis)
    monkeypatch.setattr(cancellation, "_runs", lambda _: SimpleNamespace(
        find_one=lambda query: {"status": "completed" if query["_id"] == "ok" else "publishing"}
    ))
    recent = resolution._recent("brain", graph)
    assert [row["uuid"] for row in recent] == ["published"]
    assert recent[0]["name_embedding"] == [1, 0]
    result = resolve_mentions([_mention("new", "FAA", "ORGANIZATION")], recent=recent,
                              decide=lambda _, peers: peers[0]["id"])
    assert result["by_mention"] == {"new": "published"}


def test_mixed_worker_state_is_not_a_legacy_active_state(scenario, monkeypatch):
    from src.core.saving.batch_resolve_lock import batch_enabled

    monkeypatch.setenv("BATCH_RESOLVE_ENABLED", "1")
    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
    assert not batch_enabled()
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    assert batch_enabled()
    scenario.prepare([extract("a", "FAA")])
    run = scenario.documents["root"]
    assert run["status"] not in {"staging", "publishing", "publish_partial"}
    assert run["resolve_mode"] == "batch"
    assert run["extract_concurrency"] <= 16


def test_skipped_duplicate_contributes_no_provenance_after_replay(scenario, monkeypatch):
    from src.core.saving import source_revision_lock

    monkeypatch.setattr(source_revision_lock, "source_revision_guard", lambda *_: nullcontext())
    scenario.prepare([extract("a", "FAA"), extract("b", "FAA")], revision="a")
    scenario.resolve()
    scenario.publish()
    scenario.publish()
    assert len(scenario.graph.edges) == 1
    edge = next(iter(scenario.graph.edges.values()))
    assert edge["properties"]["source_chunk_ids"] == ["b"]
    assert edge["properties"]["corroboration"] == 1


def test_same_display_name_with_different_cfr_ids_persists_distinct_nodes(scenario):
    a, b = extract("a", "FAA"), extract("b", "FAA")
    for payload, citation in ((a, "14 CFR 61.57"), (b, "14 CFR 61.56")):
        payload["mentions"][1].update(
            type="REGULATION", surface="Pilot requirement", strong_ids={"regulation": citation},
        )
    scenario.prepare([a, b])
    scenario.resolve()
    scenario.publish()
    assert len(scenario.graph.edges) == 2
    assert len({edge["object"] for edge in scenario.graph.edges.values()}) == 2
    assert {node["name"] for node in scenario.graph.nodes.values()} == {"FAA", "Pilot requirement"}
