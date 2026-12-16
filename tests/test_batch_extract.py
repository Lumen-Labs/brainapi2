"""Extraction stays inside the staged attempt and never resolves identities."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from celery.exceptions import Ignore

from src.adapters.embeddings import VectorStoreAdapter
from src.adapters.graph import GraphAdapter
from src.constants.agents import ArchitectAgentRelationship
from src.constants.data import TextChunk
from src.core.saving import batch_resolve_lock, ingest_worker
from src.core.saving.batch_identity import resolve_mentions
from src.core.saving.identity import stable_node_id, stable_relationship_id
from src.core.saving.ingest_write_buffer import capture_writes
from src.workers.tasks import ingestion


def _fact(name="FAA", target="14 CFR 61.57"):
    return {
        "tail": {"name": name, "uuid": "local-org", "type": "ORG"},
        "tip": {"name": target, "uuid": "local-rule", "type": "REGULATION"},
        "name": "PUBLISHES",
        "description": f"{name} publishes {target}.",
        "flow_key": "temporary",
    }


@pytest.fixture
def offline(monkeypatch):
    def embed(texts):
        return [
            SimpleNamespace(
                embeddings=[1.0, float(text.startswith("14 CFR")), float(len(text))]
            )
            for text in texts
        ]

    adapter = SimpleNamespace(embed_texts=Mock(side_effect=embed))
    monkeypatch.setattr(ingestion, "embeddings_adapter", adapter)
    graph = GraphAdapter()
    monkeypatch.setattr(graph, "get_neighbors", Mock(return_value={}))
    monkeypatch.setattr(ingestion, "graph_adapter", graph)
    monkeypatch.setattr(ingestion, "vector_store_adapter", VectorStoreAdapter())
    return adapter


def extract(*rows, unit="unit1", context=None):
    return ingestion.extract_architect_relationships(
        list(rows),
        brain_id="test",
        source_chunk_id=f"chunk-{unit}",
        source_key=f"key-{unit}",
        source_timestamp="2027-01-01T00:00:00Z",
        parent_task_id=unit,
        effective_context=context,
    )


def test_staged_extraction_is_json_only_and_preserves_original_evidence(offline):
    fact = _fact()
    context = {
        "text": "Effective on May 1, 2027, FAA publishes 14 CFR 61.57.",
        "metadata": {},
        "recorded_at": "2027-02-01T00:00:00Z",
        "source_timestamp": "2027-01-01T00:00:00Z",
        "document_valid_at": None,
    }
    extracted = extract(fact, fact, context=context)
    assert json.loads(json.dumps(extracted)) == extracted
    assert len(extracted["mentions"]) == 2
    agency, rule = extracted["mentions"]
    assert agency["surface"] == "FAA"
    assert rule["strong_ids"] == ["cfr:14:61.57"]
    assert agency["name_embedding"] == [1, 0, 3]
    assert "uuid" not in agency
    row = extracted["relationships"][0]
    assert "uuid" not in row and "tail" not in row and "tip" not in row
    assert row["tail_mention_id"] == agency["mention_id"]
    assert row["tip_mention_id"] == rule["mention_id"]
    assert row["description_embedding"] == [1, 0, len(fact["description"])]
    assert row["source_chunk_id"] == "chunk-unit1"
    assert row["source_key"] == "key-unit1"
    assert row["source_timestamp"] == context["source_timestamp"]
    assert row["properties"]["valid_from"] == "2027-05-01T00:00:00Z"
    assert extracted["effective_context"] == context
    assert "text" not in row["effective_context"]
    offline.embed_texts.assert_called_once_with(
        ["FAA", "14 CFR 61.57", fact["description"]]
    )
    ingestion.graph_adapter.get_neighbors.assert_not_called()


def test_extraction_preserves_revision_check_and_does_not_run_child_tasks(
    monkeypatch, offline
):
    monkeypatch.setenv("BATCH_RESOLVE_ENABLED", "1")
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setenv("INGEST_EFFECTIVE_DATES_ENABLED", "1")
    monkeypatch.setattr(
        ingestion, "config", SimpleNamespace(pipeline_mode="lightweight")
    )
    monkeypatch.setattr(ingestion, "set_ingestion_task_status", Mock(return_value={}))
    monkeypatch.setattr(ingestion, "_run_ingest_commit_hooks", Mock())
    monkeypatch.setattr(
        ingestion, "data_adapter", SimpleNamespace(get_text_chunks=lambda **_: ([], 0))
    )
    monkeypatch.setattr(
        ingestion,
        "_save_source",
        lambda payload, text, task_id: TextChunk(
            id=task_id, text=text, metadata=payload.meta_keys
        ),
    )
    monkeypatch.setattr(
        ingestion,
        "enrich_kg_from_input",
        Mock(
            return_value=SimpleNamespace(
                enrichment_relationships=[_fact()],
                session_id="session",
                should_consolidate=True,
            )
        ),
    )
    monkeypatch.setattr(
        ingestion, "_resolve_relationship_entities", Mock(side_effect=AssertionError)
    )
    task = SimpleNamespace(request=SimpleNamespace(id="unit"))
    args = {
        "data": {"data_type": "text", "text_data": "FAA publishes 14 CFR 61.57."},
        "brain_id": "test",
        "meta_keys": {"source_id": "source"},
    }
    with capture_writes("test") as ops:
        assert (
            ingestion._ingest_data(task, args, staged=True, resolve_mode="batch")
            == "unit"
        )
    assert [(op["adapter"], op["method"]) for op in ops] == [
        ("revision", "check_basis"),
        ("batch", "extract"),
    ]
    assert ops[-1]["args"]["source_chunk_id"] == "unit"
    assert ops[-1]["args"]["parent_task_id"] == "unit"
    ingestion._resolve_relationship_entities.assert_not_called()


def test_empty_embeddings_fail_unit_instead_of_splitting_graph(offline):
    offline.embed_texts.side_effect = lambda _: []
    with pytest.raises(ValueError, match="Incomplete batch embeddings"):
        extract(_fact())


def test_busy_extraction_slot_never_claims_unit(monkeypatch):
    # Call the task body without the external publication guard.
    from inspect import unwrap

    monkeypatch.setenv("BATCH_RESOLVE_ENABLED", "1")
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setattr(
        batch_resolve_lock, "batch_extract_slot", lambda _: nullcontext(False)
    )
    run = Mock()
    monkeypatch.setattr(ingest_worker, "execute_staged_unit", run)
    task = SimpleNamespace(
        request=SimpleNamespace(id="unit", headers={"staged_ingestion_root": "root"})
    )
    body = unwrap(ingestion.ingest_batch_extract.run)
    assert body(task, {"brain_id": "test"}) == "unit"
    run.assert_not_called()
    monkeypatch.delenv("BATCH_RESOLVE_ENABLED")
    with pytest.raises(Ignore):
        body(task, {"brain_id": "test"})
    run.assert_not_called()


def test_legacy_parallel_resolution_cannot_see_other_units(monkeypatch):
    # Each worker only sees the published graph, not another worker's writes.
    monkeypatch.setattr(
        ingestion,
        "graph_adapter",
        SimpleNamespace(
            get_by_uuid=lambda *_args, **_kw: None,
            get_by_identification_params=lambda *_args, **_kw: None,
        ),
    )
    monkeypatch.setattr(
        ingestion, "embeddings_adapter", SimpleNamespace(embed_text=lambda _: None)
    )

    def resolve(name):
        fact = ArchitectAgentRelationship(**_fact(name))
        fact.tail.uuid = stable_node_id(name, "ORG")
        with capture_writes("test"):
            ingestion._resolve_relationship_entities([fact], "test")
        return fact.tail.uuid

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(resolve, ["FAA", "Federal Aviation Administration"]))
    assert len(set(ids)) == 2


def test_rewrite_reuses_vectors_fixed_labels_and_unit_scoped_endpoints(offline):
    units = [
        extract(_fact(), unit="u1"),
        extract(_fact("Federal Aviation Administration", "14 CFR 61.55"), unit="u2"),
    ]
    result = resolve_mentions(
        [m for payload in units for m in payload["mentions"]],
        decide=lambda _, candidates: candidates[0]["id"],
    )
    mapping, nodes = result["by_mention"], result["nodes"]
    assert len(nodes) == 3
    shared = mapping[units[0]["relationships"][0]["tail_mention_id"]]
    nodes[shared]["labels"] = ["ORG", "Agency"]
    offline.embed_texts.reset_mock()
    for payload in units:
        with capture_writes("test") as ops:
            ingestion.persist_batch_extract(payload, mapping, nodes)
        graph_ops = [op for op in ops if op["adapter"] == "graph"]
        assert [op["method"] for op in graph_ops[:2]] == [
            "add_nodes",
            "add_relationship",
        ]
        endpoints = {node["uuid"]: node for node in graph_ops[0]["args"]["nodes"]}
        edge = graph_ops[1]["args"]
        assert len(endpoints) == 2
        assert edge["subject"]["uuid"] == shared
        assert (
            endpoints[shared]["labels"]
            == edge["subject"]["labels"]
            == ["ORG", "Agency"]
        )
        assert endpoints[shared]["properties"]["ckey"] == nodes[shared]["ckey"]
        assert endpoints[shared]["properties"]["source_chunk_ids"] == [
            payload["source_chunk_id"]
        ]
        assert edge["predicate"]["uuid"] == stable_relationship_id(
            shared,
            "PUBLISHES",
            edge["to_object"]["uuid"],
            amount=payload["relationships"][0]["amount"],
        )
        assert edge["predicate"]["properties"]["ingest_task_ids"] == [
            payload["parent_task_id"]
        ]
    offline.embed_texts.assert_not_called()


def test_published_vectors_not_overwritten_and_explicit_edge_id_retained(offline):
    payload = extract(_fact())
    result = resolve_mentions(payload["mentions"])
    for node in result["nodes"].values():
        node["existing"] = True
        node["properties"] = {"source_chunk_ids": ["older"]}
    payload["relationships"][0].update(uuid="stored-edge", existing=True)
    with capture_writes("test") as ops:
        ingestion.persist_batch_extract(payload, result["by_mention"], result["nodes"])
    assert all(op["adapter"] != "vector" for op in ops)
    assert ops[1]["args"]["predicate"]["uuid"] == "stored-edge"
    assert set(ops[0]["args"]["nodes"][0]["properties"]["source_chunk_ids"]) == {
        "older",
        "chunk-unit1",
    }


def test_batch_persistence_fails_outside_capture(offline):
    with pytest.raises(RuntimeError, match="capture_writes"):
        ingestion.persist_batch_extract(extract(_fact()), {}, {})


def test_revision_reopens_with_a_distinct_vector_and_preserves_history(offline):
    from src.constants.kg import Node, Predicate

    payload = extract(_fact(target="Rules"))
    mapping = resolve_mentions(payload["mentions"])
    by_mention = mapping["by_mention"]
    row = payload["relationships"][0]
    row.update(existing=True, uuid="old")
    row["properties"]["v_id"] = "previous-vector"
    payload["superseded_chunk_ids"] = ["previous"]
    tail = by_mention[row["tail_mention_id"]]
    tip = by_mention[row["tip_mention_id"]]
    ingestion.graph_adapter.get_neighbors.return_value = {
        tail: [
            (
                Predicate(
                    uuid="old",
                    name="PUBLISHES",
                    description="previous",
                    direction="out",
                    properties={
                        "source_chunk_ids": ["previous"],
                        "valid_from": "2026-01-01T00:00:00Z",
                    },
                ),
                Node(uuid=tip, name="Rules", labels=["REGULATION"]),
            )
        ]
    }
    with capture_writes("test") as ops:
        ingestion.persist_batch_extract(payload, by_mention, mapping["nodes"])
    edge = next(
        op["args"]["predicate"] for op in ops if op["method"] == "add_relationship"
    )
    assert edge["uuid"] != "old"
    assert edge["properties"]["source_chunk_ids"] == ["chunk-unit1"]
    assert edge["properties"]["v_id"] != "previous-vector"
    assert any(op["method"] == "update_properties" for op in ops)


def test_extraction_slot_loss_prevents_any_embedding(offline, monkeypatch):
    monkeypatch.setattr(
        batch_resolve_lock,
        "extract_checkpoint",
        Mock(side_effect=batch_resolve_lock.BatchLeaseLost("lease lost")),
    )
    with pytest.raises(batch_resolve_lock.BatchLeaseLost):
        extract(_fact())
    offline.embed_texts.assert_not_called()
