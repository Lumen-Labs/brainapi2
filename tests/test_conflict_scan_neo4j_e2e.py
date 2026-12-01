"""Conflict scans against production Neo4j grouping.

Skipped locally when Neo4j is unreachable. Required in Quality CI
(NEO4J_E2E_REQUIRED / CI). Community Neo4j only has the `neo4j` database.
"""

from __future__ import annotations

import os
import time
from uuid import uuid4

import pytest

from src.constants.data import Brain
from src.constants.kg import Node, Predicate
from src.core.saving.conflicts import (
    _load_triples,
    claim_key_for,
    detect_conflicts,
    normalize_predicate,
    normalize_value,
    snapshot_from_triple,
)
from src.lib.neo4j.client import (
    VALUE_WHITESPACE_CHARS,
    cypher_normalize_value,
    normalized_predicate_cypher,
    normalized_value_cypher,
    reset_conflict_key_index_cache,
)
from test_conflicts import MemoryConflictStore, PREDICATE_NORMALIZER_CASES

BRAIN_ID = "neo4j"


def _neo4j_required() -> bool:
    flag = os.getenv("NEO4J_E2E_REQUIRED", "")
    return flag.lower() in {"1", "true", "yes"} or os.getenv("CI") == "true"


def _apply_neo4j_env() -> None:
    from src.config import config

    config.neo4j.host = os.getenv("NEO4J_HOST", config.neo4j.host)
    config.neo4j.port = os.getenv("NEO4J_PORT", config.neo4j.port)
    config.neo4j.username = os.getenv("NEO4J_USERNAME", config.neo4j.username)
    config.neo4j.password = os.getenv("NEO4J_PASSWORD", config.neo4j.password)


def _neo4j_connectable() -> bool:
    _apply_neo4j_env()
    try:
        from neo4j import GraphDatabase
        from src.config import config

        driver = GraphDatabase.driver(
            f"bolt://{config.neo4j.host}:{config.neo4j.port}",
            auth=(config.neo4j.username, config.neo4j.password),
        )
        driver.verify_connectivity()
        driver.close()
        return True
    except Exception:
        return False


def _require_neo4j() -> None:
    if _neo4j_connectable():
        return
    if _neo4j_required():
        for _ in range(15):
            time.sleep(2)
            if _neo4j_connectable():
                return
        pytest.fail("Neo4j e2e is required but Neo4j is not reachable")
    pytest.skip("Neo4j is not available")


@pytest.fixture
def neo4j_conflict_client():
    _require_neo4j()
    from src.lib.neo4j.client import Neo4jClient

    client = Neo4jClient()
    tracked: list[str] = []
    try:
        yield client, tracked
    finally:
        if tracked:
            try:
                client._run_query(
                    "MATCH (n) WHERE n['uuid'] IN $uuids DETACH DELETE n",
                    BRAIN_ID,
                    {"uuids": tracked},
                )
            except Exception:
                pass
        try:
            client.driver.close()
        except Exception:
            pass


def _node(uuid: str, name: str) -> Node:
    return Node(uuid=uuid, name=name, labels=["ENTITY"], properties={})


def _pred(uuid: str, name: str, value: str) -> Predicate:
    return Predicate(
        uuid=uuid,
        name=name,
        description="",
        properties={
            "valid_from": "2024-01-01T00:00:00Z",
            "source_key": uuid,
        },
    )


def _quote_raw_rel_type(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def _create_raw_relationship(
    client, subject_uuid: str, rel_type: str, rel_uuid: str, object_uuid: str
) -> None:
    client._run_query(
        "MATCH (a) WHERE a['uuid'] = $subject_uuid\n"
        "MATCH (b) WHERE b['uuid'] = $object_uuid\n"
        "MERGE (a)-[r:"
        + _quote_raw_rel_type(rel_type)
        + " {uuid: $rel_uuid}]->(b)\n"
        "SET r['valid_from'] = $valid_from, r['source_key'] = $rel_uuid",
        BRAIN_ID,
        {
            "subject_uuid": subject_uuid,
            "object_uuid": object_uuid,
            "rel_uuid": rel_uuid,
            "valid_from": "2024-01-01T00:00:00Z",
        },
    )


def test_neo4j_alias_predicates_that_straddle_the_cap_stay_in_one_group(
    neo4j_conflict_client,
):
    client, tracked = neo4j_conflict_client
    prefix = "cscan" + uuid4().hex[:10]
    subject_uuid = f"{prefix}-s"
    objects = {
        "HAS_A": (f"{prefix}-a1", f"{prefix}-oa1", "14 days"),
        "HAS_B": (f"{prefix}-b1", f"{prefix}-ob1", "7 days"),
        "HAS__A": (f"{prefix}-a2", f"{prefix}-oa2", "30 days"),
    }
    tracked.extend([subject_uuid, *(item[1] for item in objects.values())])

    subject = client.add_nodes([_node(subject_uuid, "Subject")], BRAIN_ID)[0]
    created = {}
    for rel_name, (fact_id, object_uuid, value) in objects.items():
        obj = client.add_nodes([_node(object_uuid, value)], BRAIN_ID)[0]
        client.add_relationship(subject, _pred(fact_id, rel_name, value), obj, BRAIN_ID)
        created[rel_name] = fact_id

    listed, _total = client.list_validity_relationships(
        BRAIN_ID, skip=0, limit=10, subject_uuids=[subject_uuid]
    )
    names = [item[1].name for item in listed]
    assert names[:2] == ["HAS_A", "HAS__A"], names
    assert names == ["HAS_A", "HAS__A", "HAS_B"], names
    assert [normalize_predicate(name) for name in names[:2]] == ["HAS_A", "HAS_A"]

    result = detect_conflicts(
        MemoryConflictStore(),
        client,
        BRAIN_ID,
        subject_uuids=[subject_uuid],
        max_relationships=2,
    )
    assert result.scanned_relationships == 2
    assert set(result.scanned_claim_keys) == {claim_key_for(subject_uuid, "HAS_A")}
    assert result.truncated
    assert result.scan_cursor["after_predicate"] == "HAS_A"
    pair_ids = {fact_id for conflict in result for fact_id in conflict.fact_ids()}
    assert created["HAS_A"] in pair_ids
    assert created["HAS__A"] in pair_ids
    assert created["HAS_B"] not in pair_ids


def test_neo4j_name_normalization_matches_python(neo4j_conflict_client):
    client, _tracked = neo4j_conflict_client
    query = "RETURN " + normalized_value_cypher("$raw") + " AS name_key"
    cases = (
        None,
        "",
        "  ",
        "Foo",
        "  Foo  ",
        "Foo   Bar",
        "Foo\t\tBar",
        "  Kestrel   X2\t pump  ",
        "\u00a0Company  ",
        "A\u2003B",
    )
    for raw in cases:
        result = client._run_query(
            query,
            BRAIN_ID,
            {"raw": raw, "name_whitespace": VALUE_WHITESPACE_CHARS},
            ensure=False,
        )
        got = result.records[0].get("name_key")
        expected = normalize_value("" if raw is None else raw)
        assert got == expected, (raw, got, expected)
        assert got == cypher_normalize_value(raw), (raw, got)


def test_neo4j_pred_key_matches_normalize_predicate(neo4j_conflict_client):
    client, _tracked = neo4j_conflict_client
    query = "RETURN " + normalized_predicate_cypher("$raw") + " AS pred_key"
    result = client._run_query(
        query, BRAIN_ID, {"raw": None}, ensure=False
    )
    assert result.records[0].get("pred_key") == ""
    for raw, expected in PREDICATE_NORMALIZER_CASES:
        result = client._run_query(
            query, BRAIN_ID, {"raw": raw}, ensure=False
        )
        got = result.records[0].get("pred_key")
        assert got == expected, (raw, got, expected)
        assert got == normalize_predicate(raw), (raw, got, normalize_predicate(raw))


def test_neo4j_mixed_raw_types_stay_in_one_group_across_rotation(
    neo4j_conflict_client,
):
    client, tracked = neo4j_conflict_client
    prefix = "cscan" + uuid4().hex[:10]
    subject_uuid = f"{prefix}-s"
    mixed = [
        ("HAS-A", f"{prefix}-a1", f"{prefix}-oa1", "14 days"),
        ("HAS A", f"{prefix}-a2", f"{prefix}-oa2", "30 days"),
        ("HAS.A", f"{prefix}-a3", f"{prefix}-oa3", "21 days"),
        ("has_a", f"{prefix}-a4", f"{prefix}-oa4", "10 days"),
    ]
    other = ("HAS_B", f"{prefix}-b1", f"{prefix}-ob1", "7 days")
    other2 = ("HAS_B", f"{prefix}-b2", f"{prefix}-ob2", "3 days")
    tracked.extend(
        [subject_uuid, *(item[2] for item in mixed), other[2], other2[2]]
    )

    subject = client.add_nodes([_node(subject_uuid, "Subject")], BRAIN_ID)[0]
    for rel_name, fact_id, object_uuid, value in mixed:
        client.add_nodes([_node(object_uuid, value)], BRAIN_ID)
        _create_raw_relationship(
            client, subject_uuid, rel_name, fact_id, object_uuid
        )
    for rel_name, fact_id, object_uuid, value in (other, other2):
        obj = client.add_nodes([_node(object_uuid, value)], BRAIN_ID)[0]
        client.add_relationship(
            subject, _pred(fact_id, rel_name, value), obj, BRAIN_ID
        )

    listed, _total = client.list_validity_relationships(
        BRAIN_ID, skip=0, limit=20, subject_uuids=[subject_uuid]
    )
    names = [item[1].name for item in listed]
    assert len(names) == 6, names
    assert {normalize_predicate(name) for name in names[:4]} == {"HAS_A"}, names
    assert {normalize_predicate(name) for name in names[4:]} == {"HAS_B"}, names

    grouped = detect_conflicts(
        MemoryConflictStore(),
        client,
        BRAIN_ID,
        subject_uuids=[subject_uuid],
        max_relationships=4,
    )
    assert grouped.scanned_relationships == 4
    assert set(grouped.scanned_claim_keys) == {claim_key_for(subject_uuid, "HAS_A")}
    assert grouped.truncated
    assert grouped.scan_cursor["after_predicate"] == "HAS_A"

    first, first_stats = _load_triples(
        client,
        BRAIN_ID,
        subject_uuids=[subject_uuid],
        max_relationships=4,
        rotate=True,
    )
    first_ids = {snapshot_from_triple(item)["fact_id"] for item in first}
    assert first_ids == {row[1] for row in mixed}
    assert first_stats["truncated"]
    cursor = first_stats["scan_cursor"]
    assert cursor["after_predicate"] == "HAS_A"

    second, _second_stats = _load_triples(
        client,
        BRAIN_ID,
        subject_uuids=[subject_uuid],
        max_relationships=4,
        after_subject_uuid=cursor["after_subject"],
        after_predicate=cursor["after_predicate"],
        rotate=True,
    )
    second_ids = {snapshot_from_triple(item)["fact_id"] for item in second}
    assert second_ids == {other[1], other2[1]}
    assert first_ids.isdisjoint(second_ids)
    assert first_ids | second_ids == {item[1].uuid for item in listed}


def _props(client, uuid: str) -> dict:
    result = client._run_query(
        "MATCH (n) WHERE n['uuid'] = $uuid RETURN properties(n) AS props",
        BRAIN_ID,
        {"uuid": uuid},
        ensure=False,
    )
    return dict(result.records[0].get("props") or {})


def _rel_props(client, uuid: str) -> dict:
    result = client._run_query(
        "MATCH ()-[r]->() WHERE r['uuid'] = $uuid RETURN properties(r) AS props",
        BRAIN_ID,
        {"uuid": uuid},
        ensure=False,
    )
    return dict(result.records[0].get("props") or {})


def test_write_persists_name_key_and_pred_key(neo4j_conflict_client):
    client, tracked = neo4j_conflict_client
    prefix = "ckey" + uuid4().hex[:10]
    subject_uuid = f"{prefix}-s"
    object_uuid = f"{prefix}-o"
    rel_uuid = f"{prefix}-r"
    tracked.extend([subject_uuid, object_uuid])
    subject = client.add_nodes(
        [_node(subject_uuid, "  Kestrel   X2\t pump  ")], BRAIN_ID
    )[0]
    obj = client.add_nodes([_node(object_uuid, "14 days")], BRAIN_ID)[0]
    client.add_relationship(
        subject, _pred(rel_uuid, "HAS-WINDOW", "14 days"), obj, BRAIN_ID
    )
    assert _props(client, subject_uuid)["name_key"] == "kestrel x2 pump"
    assert _rel_props(client, rel_uuid)["pred_key"] == "HAS_WINDOW"


def test_backfill_fills_missing_keys_without_overwrite(neo4j_conflict_client):
    client, tracked = neo4j_conflict_client
    prefix = "cbf" + uuid4().hex[:10]
    subject_uuid = f"{prefix}-s"
    object_uuid = f"{prefix}-o"
    rel_uuid = f"{prefix}-r"
    tracked.extend([subject_uuid, object_uuid])
    client.add_nodes([_node(subject_uuid, "Subject")], BRAIN_ID)
    client.add_nodes([_node(object_uuid, "14 days")], BRAIN_ID)
    _create_raw_relationship(
        client, subject_uuid, "HAS-A", rel_uuid, object_uuid
    )
    client._run_query(
        "MATCH (n) WHERE n['uuid'] = $uuid REMOVE n['name_key']",
        BRAIN_ID,
        {"uuid": subject_uuid},
        ensure=False,
    )
    assert "name_key" not in _props(client, subject_uuid)
    assert "pred_key" not in _rel_props(client, rel_uuid)
    summary = client.backfill_conflict_keys(BRAIN_ID, batch_size=200, max_batches=20)
    assert summary["nodes"] >= 1
    assert summary["relationships"] >= 1
    assert _props(client, subject_uuid)["name_key"] == "subject"
    assert _rel_props(client, rel_uuid)["pred_key"] == "HAS_A"
    client._run_query(
        "MATCH (n) WHERE n['uuid'] = $uuid SET n['name'] = $name",
        BRAIN_ID,
        {"uuid": subject_uuid, "name": "Changed"},
        ensure=False,
    )
    client.backfill_conflict_keys(BRAIN_ID, batch_size=200, max_batches=5)
    assert _props(client, subject_uuid)["name_key"] == "subject"
    assert _rel_props(client, rel_uuid)["pred_key"] == "HAS_A"


def test_scan_fallback_groups_raw_rels_missing_pred_key(neo4j_conflict_client):
    client, tracked = neo4j_conflict_client
    prefix = "cfall" + uuid4().hex[:10]
    subject_uuid = f"{prefix}-s"
    mixed = [
        ("HAS-A", f"{prefix}-a1", f"{prefix}-oa1", "14 days"),
        ("HAS A", f"{prefix}-a2", f"{prefix}-oa2", "30 days"),
    ]
    tracked.extend([subject_uuid, *(item[2] for item in mixed)])
    client.add_nodes([_node(subject_uuid, "Subject")], BRAIN_ID)
    for rel_name, fact_id, object_uuid, value in mixed:
        client.add_nodes([_node(object_uuid, value)], BRAIN_ID)
        _create_raw_relationship(
            client, subject_uuid, rel_name, fact_id, object_uuid
        )
    listed, _total = client.list_validity_relationships(
        BRAIN_ID, skip=0, limit=10, subject_uuids=[subject_uuid]
    )
    names = [item[1].name for item in listed]
    assert {normalize_predicate(name) for name in names} == {"HAS_A"}, names
    result = detect_conflicts(
        MemoryConflictStore(),
        client,
        BRAIN_ID,
        subject_uuids=[subject_uuid],
    )
    pair_ids = {fact_id for conflict in result for fact_id in conflict.fact_ids()}
    assert mixed[0][1] in pair_ids
    assert mixed[1][1] in pair_ids


def _index_rows(client, needle: str) -> list[dict]:
    result = client._run_query(
        "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, state\n"
        "WHERE name CONTAINS $needle\n"
        "RETURN name, type, entityType, labelsOrTypes, properties, state",
        BRAIN_ID,
        {"needle": needle},
        ensure=False,
    )
    rows = []
    for record in result.records:
        rows.append(
            {
                "name": record.get("name"),
                "type": record.get("type"),
                "entityType": record.get("entityType"),
                "labelsOrTypes": record.get("labelsOrTypes"),
                "properties": record.get("properties"),
                "state": record.get("state"),
            }
        )
    return rows


def _profile_operators(profile) -> list[str]:
    names = []

    def _walk(node):
        if node is None:
            return
        args = getattr(node, "arguments", None) or {}
        name = args.get("operatorType") or getattr(node, "operator_type", None)
        if not name and isinstance(node, dict):
            name = node.get("operatorType")
            children = node.get("children") or []
        else:
            children = getattr(node, "children", None) or []
        if name:
            names.append(str(name))
        for child in children:
            _walk(child)

    _walk(profile)
    return names


def test_conflict_key_indexes_online_and_used(neo4j_conflict_client):
    client, tracked = neo4j_conflict_client
    prefix = "cidx" + uuid4().hex[:10]
    subject_uuid = f"{prefix}-s"
    object_uuid = f"{prefix}-o"
    tracked.extend([subject_uuid, object_uuid])
    reset_conflict_key_index_cache()
    subject = client.add_nodes([_node(subject_uuid, "Index Subject")], BRAIN_ID)[0]
    obj = client.add_nodes([_node(object_uuid, "14 days")], BRAIN_ID)[0]
    client.add_relationship(
        subject, _pred(f"{prefix}-r", "HAS_WINDOW", "14 days"), obj, BRAIN_ID
    )
    client.ensure_database(BRAIN_ID)
    try:
        client._run_query("CALL db.awaitIndexes(60)", BRAIN_ID, ensure=False)
    except Exception:
        pass
    name_indexes = _index_rows(client, "name_key")
    pred_indexes = _index_rows(client, "pred_key")
    uuid_node = [
        row
        for row in _index_rows(client, "uuid")
        if row["entityType"] == "NODE" and row["properties"] == ["uuid"]
    ]
    assert any(
        row["state"] == "ONLINE" and "name_key" in (row["properties"] or [])
        for row in name_indexes
    ), name_indexes
    assert any(
        row["state"] == "ONLINE" and "pred_key" in (row["properties"] or [])
        for row in pred_indexes
    ), pred_indexes
    assert any(row["state"] == "ONLINE" for row in uuid_node), uuid_node

    with client.driver.session(database=BRAIN_ID) as session:
        result = session.run(
            "PROFILE MATCH (n:ENTITY) WHERE n.name_key = $key RETURN n.uuid AS uuid",
            key="index subject",
        )
        rows = list(result)
        summary = result.consume()
    assert any(row["uuid"] == subject_uuid for row in rows)
    operators = _profile_operators(summary.profile)
    joined = " ".join(operators)
    assert "Index" in joined or "NodeIndexSeek" in joined or "NodeUniqueIndexSeek" in joined, operators


def test_late_planted_pair_found_by_subject_uuid_scope(neo4j_conflict_client):
    client, tracked = neo4j_conflict_client
    prefix = "clate" + uuid4().hex[:10]
    noise_ids = []
    for i in range(12):
        subject_uuid = f"{prefix}-early-{i:02d}"
        object_uuid = f"{prefix}-early-o-{i:02d}"
        tracked.extend([subject_uuid, object_uuid])
        noise_ids.append(subject_uuid)
        subject = client.add_nodes([_node(subject_uuid, f"Early {i}")], BRAIN_ID)[0]
        obj = client.add_nodes([_node(object_uuid, f"{i} days")], BRAIN_ID)[0]
        client.add_relationship(
            subject,
            _pred(f"{prefix}-early-r-{i:02d}", "HAS_TAG", f"{i} days"),
            obj,
            BRAIN_ID,
        )
    late_subject = f"{prefix}-zz-late"
    late_a = f"{prefix}-zz-oa"
    late_b = f"{prefix}-zz-ob"
    tracked.extend([late_subject, late_a, late_b])
    subject = client.add_nodes([_node(late_subject, "Late Window")], BRAIN_ID)[0]
    obj_a = client.add_nodes([_node(late_a, "14 days")], BRAIN_ID)[0]
    obj_b = client.add_nodes([_node(late_b, "30 days")], BRAIN_ID)[0]
    fact_a = f"{prefix}-zz-ra"
    fact_b = f"{prefix}-zz-rb"
    client.add_relationship(subject, _pred(fact_a, "HAS_WINDOW", "14 days"), obj_a, BRAIN_ID)
    client.add_relationship(subject, _pred(fact_b, "HAS_WINDOW", "30 days"), obj_b, BRAIN_ID)

    listed, _total = client.list_validity_relationships(
        BRAIN_ID, skip=0, limit=5, subject_uuids=[late_subject]
    )
    listed_ids = {item[1].uuid for item in listed}
    assert fact_a in listed_ids
    assert fact_b in listed_ids
    assert all(item[0].uuid == late_subject for item in listed)

    result = detect_conflicts(
        MemoryConflictStore(),
        client,
        BRAIN_ID,
        subject_uuids=[late_subject],
        max_relationships=4,
    )
    pair_ids = {fact_id for conflict in result for fact_id in conflict.fact_ids()}
    assert fact_a in pair_ids
    assert fact_b in pair_ids
    assert result.scanned_relationships == 2


class _MemoryBrainStore:
    def __init__(self, brain: Brain):
        self.brains = {brain.name_key: brain}

    def get_brain(self, name_key: str):
        return self.brains.get(name_key)

    def set_conflict_keys_backfill(self, name_key: str, *, status: str) -> Brain:
        from src.constants.conflicts import parse_conflict_keys_backfill

        marker = parse_conflict_keys_backfill(status)
        brain = self.brains.get(name_key)
        if brain is None:
            raise KeyError(name_key)
        updated = brain.model_copy(update={"conflict_keys_backfill": marker})
        self.brains[name_key] = updated
        return updated


def test_conflict_key_backfill_job_fills_over_batches_and_resumes(
    neo4j_conflict_client,
):
    from src.core.saving.conflict_key_backfill import run_conflict_key_backfill

    client, tracked = neo4j_conflict_client
    client.backfill_conflict_keys(BRAIN_ID, batch_size=200, max_batches=50)
    prefix = "cjob" + uuid4().hex[:10]
    subject_uuids = [f"{prefix}-s{i}" for i in range(5)]
    object_uuids = [f"{prefix}-o{i}" for i in range(5)]
    rel_uuids = [f"{prefix}-r{i}" for i in range(5)]
    tracked.extend(subject_uuids + object_uuids)
    for subject_uuid, object_uuid, rel_uuid in zip(
        subject_uuids, object_uuids, rel_uuids
    ):
        client.add_nodes([_node(subject_uuid, f"Subject {subject_uuid[-1]}")], BRAIN_ID)
        client.add_nodes([_node(object_uuid, "14 days")], BRAIN_ID)
        _create_raw_relationship(client, subject_uuid, "HAS-A", rel_uuid, object_uuid)
        client._run_query(
            "MATCH (n) WHERE n['uuid'] = $uuid REMOVE n['name_key']",
            BRAIN_ID,
            {"uuid": subject_uuid},
            ensure=False,
        )
    for subject_uuid in subject_uuids:
        assert "name_key" not in _props(client, subject_uuid)
    for rel_uuid in rel_uuids:
        assert "pred_key" not in _rel_props(client, rel_uuid)

    store = _MemoryBrainStore(Brain(name_key=BRAIN_ID))
    interrupted = run_conflict_key_backfill(
        client, store, BRAIN_ID, batch_size=2, max_batches=1
    )
    assert interrupted["status"] == "running"
    assert interrupted["nodes"] + interrupted["relationships"] > 0
    assert store.get_brain(BRAIN_ID).conflict_keys_backfill == "running"
    remaining_nodes = sum(
        1 for uuid in subject_uuids if "name_key" not in _props(client, uuid)
    )
    remaining_rels = sum(
        1 for uuid in rel_uuids if "pred_key" not in _rel_props(client, uuid)
    )
    assert remaining_nodes + remaining_rels > 0

    finished = run_conflict_key_backfill(
        client, store, BRAIN_ID, batch_size=2, max_batches=20
    )
    assert finished["status"] == "done"
    assert store.get_brain(BRAIN_ID).conflict_keys_backfill == "done"
    for subject_uuid in subject_uuids:
        assert _props(client, subject_uuid)["name_key"] == normalize_value(
            f"Subject {subject_uuid[-1]}"
        )
    for rel_uuid in rel_uuids:
        assert _rel_props(client, rel_uuid)["pred_key"] == "HAS_A"

    rerun = run_conflict_key_backfill(
        client, store, BRAIN_ID, batch_size=2, max_batches=5
    )
    assert rerun["status"] == "done"
    assert rerun["nodes"] == 0
    assert rerun["relationships"] == 0
    assert store.get_brain(BRAIN_ID).conflict_keys_backfill == "done"


def test_ensure_database_does_not_backfill_on_live_neo4j(neo4j_conflict_client):
    client, tracked = neo4j_conflict_client
    prefix = "censure" + uuid4().hex[:10]
    subject_uuid = f"{prefix}-s"
    object_uuid = f"{prefix}-o"
    rel_uuid = f"{prefix}-r"
    tracked.extend([subject_uuid, object_uuid])
    client.add_nodes([_node(subject_uuid, "Ensure Subject")], BRAIN_ID)
    client.add_nodes([_node(object_uuid, "14 days")], BRAIN_ID)
    _create_raw_relationship(client, subject_uuid, "HAS-A", rel_uuid, object_uuid)
    client._run_query(
        "MATCH (n) WHERE n['uuid'] = $uuid REMOVE n['name_key']",
        BRAIN_ID,
        {"uuid": subject_uuid},
        ensure=False,
    )
    reset_conflict_key_index_cache()
    client.ensure_database(BRAIN_ID)
    assert "name_key" not in _props(client, subject_uuid)
    assert "pred_key" not in _rel_props(client, rel_uuid)
