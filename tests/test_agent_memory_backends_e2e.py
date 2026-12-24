from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

import pytest

from test_agent_memory_save import FakeEmbeddings, FakeVectors
from test_intent_mcp_backends_e2e import (
    _configure_postgres,
    _drop_brain,
    _neo4j_connectable,
    _postgres_ready,
    _restore_postgres,
)

from src.core.intent.index import INDEX_PENDING, FactIndex
from src.core.intent.models import FactInput
from src.core.intent.reconcile import save_facts


def _neo4j_uuids(client):
    with client.driver.session(database="neo4j") as session:
        return [row["uuid"] for row in session.run(
            "MATCH (n) WHERE n.uuid IS NOT NULL RETURN n.uuid AS uuid"
        )]


def _remove_neo4j_person(client, person, existing):
    with client.driver.session(database="neo4j") as session:
        session.run(
            "MATCH (p {name: $person}) OPTIONAL MATCH (p)--(n) "
            "WHERE NOT n.uuid IN $existing "
            "WITH collect(DISTINCT p) + collect(DISTINCT n) AS created "
            "UNWIND created AS node DETACH DELETE node",
            person=person,
            existing=existing,
        ).consume()


@pytest.fixture(params=["postgres", "neo4j"])
def brain(request):
    if not _postgres_ready():
        pytest.skip("PostgreSQL is not available")
    if request.param == "neo4j" and not _neo4j_connectable():
        pytest.skip("Neo4j is not available")
    from src.adapters.data import DataAdapter
    from src.adapters.graph import GraphAdapter
    from src.lib.postgresql.data import PostgreSQLDataClient

    original = _configure_postgres(os.environ["PROGRESSIVE_POSTGRES_TEST_URI"])
    graph, data = GraphAdapter(), DataAdapter()
    data.add_client(PostgreSQLDataClient())
    if request.param == "neo4j":
        from src.lib.neo4j.client import Neo4jClient

        client = Neo4jClient()
        graph.add_client(client)
        brain_id = "neo4j"
    else:
        from src.lib.postgresql.networkx_client import NetworkXGraphClient

        graph.add_client(NetworkXGraphClient())
        brain_id = "agentmem" + uuid4().hex[:8]
    index = FactIndex(FakeEmbeddings(), FakeVectors())
    person = "Agent" + uuid4().hex[:8]

    def save(*texts, **extra):
        return save_facts(
            [FactInput(text=text.format(p=person), source="agent", **extra) for text in texts],
            brain_id=brain_id,
            graph=graph,
            data=data,
            index=index,
        )

    save.graph, save.data, save.brain_id = graph, data, brain_id
    existing = _neo4j_uuids(client) if request.param == "neo4j" else []
    try:
        with patch("src.core.intent.parse._configured_llm", return_value=None):
            yield save
    finally:
        if request.param == "neo4j":
            _remove_neo4j_person(client, person, existing)
            client.driver.close()
    _drop_brain(os.environ["PROGRESSIVE_POSTGRES_TEST_URI"], brain_id)
    _restore_postgres(original)


def _properties(brain, fact_id):
    return brain.graph.get_fact_record(fact_id, brain.brain_id)["properties"]


def test_four_outcomes_on_a_real_backend(brain):
    first = brain("{p} lives in Paris").results[0]
    assert (first.outcome, first.indexed) == ("added", True)
    assert _properties(brain, first.fact.fact_id).get("v_id")
    assert not _properties(brain, first.fact.fact_id).get(INDEX_PENDING)

    assert brain("{p} lives in Paris").results[0].outcome == "already_known"

    second = brain("{p} lives in London").results[0]
    assert second.outcome == "updated"
    assert [fact.fact_id for fact in second.previous] == [first.fact.fact_id]
    assert _properties(brain, first.fact.fact_id).get("valid_to")

    brain("{p} works at Acme")
    conflict = brain("{p} works at Globex")
    assert conflict.results[0].outcome == "needs_decision"
    assert conflict.stored_chars == 0


def test_verified_facts_survive_on_a_real_backend(brain):
    from src.core.verification.facts import verification_write_properties

    fact = brain("{p} lives in Paris").results[0].fact
    properties = verification_write_properties(
        state="verified", verified_by="user:1", verified_at="2026-01-01T00:00:00+00:00",
        verification_source=None, note=None, history=[],
    )
    properties.pop("verification_history", None)
    brain.graph.set_fact_verification(
        fact.fact_id, brain.brain_id, kind="relationship", properties=properties
    )
    result = brain("{p} lives in London").results[0]
    assert (result.outcome, result.reason) == ("needs_decision", "verified_conflict")
    assert not _properties(brain, fact.fact_id).get("valid_to")


def test_an_agent_cannot_retire_a_verified_fact_through_a_separate_one(brain):
    from src.core.intent.service import correct_fact
    from src.core.saving.validity_cardinality import should_close_outgoing_edge
    from src.core.verification.facts import verification_write_properties

    verified = brain("{p} lives in Paris").results[0].fact
    properties = verification_write_properties(
        state="verified", verified_by="user:1", verified_at="2026-01-01T00:00:00+00:00",
        verification_source=None, note=None, history=[],
    )
    properties.pop("verification_history", None)
    brain.graph.set_fact_verification(
        verified.fact_id, brain.brain_id, kind="relationship", properties=properties
    )
    separate = brain("{p} lives in London", separate_from=[verified.fact_id]).results[0]
    assert separate.outcome == "added"
    person = verified.text.split(" ")[0]
    changed = correct_fact(
        reason="moved", brain_id=brain.brain_id, fact_id=separate.fact.fact_id,
        correction=f"{person} lives in Oslo", graph=brain.graph, data=brain.data,
        writer="agent:42", only_target=True,
    )
    assert changed.superseded == [separate.fact.fact_id]
    assert not _properties(brain, verified.fact_id).get("valid_to")

    row = brain.graph.get_fact_record(verified.fact_id, brain.brain_id)
    neighbors = brain.graph.get_neighbors([row["subject_uuid"]], brain_id=brain.brain_id)
    edge = next(
        predicate for predicate, _node in neighbors[row["subject_uuid"]]
        if predicate.uuid == verified.fact_id
    )
    for source_key, closes in (("agent:42:doc", False), ("handbook", True)):
        assert should_close_outgoing_edge(
            relationship_name=edge.name, existing_properties=edge.properties,
            incoming_source_key=source_key, require_same_source=True,
        ) is closes


def test_simultaneous_saves_leave_one_current_value(brain):
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(brain, ["{p} lives in Rome", "{p} lives in Oslo", "{p} lives in Rome"]))
    saved = {
        item.fact.fact_id for result in results for item in result.results if item.fact
    }
    current = [fact_id for fact_id in saved if not _properties(brain, fact_id).get("valid_to")]
    assert len(current) == 1
