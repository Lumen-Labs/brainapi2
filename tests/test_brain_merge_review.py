"""Dashboard merge review tests with isolated storage and no network services."""

from __future__ import annotations

import json

import pytest
from test_brain_merge import Memory, _node, _service

from src.services.brain_merge.errors import BrainMergeError


class ReviewMemory(Memory):
    def __init__(self):
        super().__init__()
        self.records = {}
        self.brains["alpha"].pat_scopes = ["conflicts-llm"]
        self.nodes["alpha"][0].properties.update(industry="Retail", location="Paris")
        self.nodes["beta"][0].properties.update(industry="Food", location="London")
        self.nodes["beta"].append(_node("c", "Northstar", ["org"], "third"))
        self.relationships["alpha"][0].update(
            name="WORKS_AT",
            properties={"source_timestamp": "2022-01-01", "source_chunk_id": "chunk-shared"},
        )
        self.relationships["beta"][0].update(
            name="WORKS_AT",
            properties={"source_timestamp": "2024-01-01", "source_chunk_id": "chunk-shared"},
        )
        self.relationships["beta"].append(
            {
                "uuid": "r3",
                "name": "WORKS_AT",
                "source_uuid": "b-alice",
                "target_uuid": "c",
                "properties": {"source_chunk_id": "chunk-shared"},
            }
        )

    def add_relationship(self, subject, predicate, target, brain_id):
        super().add_relationship(subject, predicate, target, brain_id)
        self.records[(brain_id, predicate.uuid)] = {
            "kind": "relationship",
            "uuid": predicate.uuid,
            "name": predicate.name,
            "subject_uuid": subject.uuid,
            "object_uuid": target.uuid,
            "properties": dict(predicate.properties),
        }

    def get_fact_record(self, fact_id, brain_id):
        from copy import deepcopy

        return deepcopy(self.records.get((brain_id, fact_id)))

    def update_properties(
        self,
        uuid,
        updating,
        brain_id,
        new_properties,
        properties_to_remove=None,
        expected_open=False,
    ):
        assert brain_id == "joined"
        if updating == "relationship":
            props = self.records[(brain_id, uuid)]["properties"]
            if expected_open and props.get("valid_to"):
                return None
            for key in properties_to_remove or []:
                props.pop(key, None)
            props.update(new_properties)
            return self.get_fact_record(uuid, brain_id)
        return super().update_properties(uuid, updating, brain_id, new_properties)


@pytest.fixture()
def reviewed(monkeypatch, tmp_path):
    monkeypatch.setenv("BACKUPS_DIR", str(tmp_path))
    monkeypatch.setattr("src.core.intent.lock._redis_lock", lambda *args: None)
    return _service(ReviewMemory())


def _request(preview, **changes):
    return {
        "brain_a": "alpha",
        "brain_b": "beta",
        "output_brain_id": "joined",
        "operation_id": "operation123",
        "preferred": "a",
        "revision": preview["revision"],
        "decisions": {},
        **changes,
    }


def _review_request(flag, choice):
    return {
        "output_brain_id": "joined",
        "operation_id": "operation123",
        "difference_id": flag["id"],
        "review_revision": flag["review_revision"],
        "choice": choice,
    }


def test_preview_is_read_only_stable_and_creation_honors_field_exceptions(reviewed, tmp_path):
    service, memory, _, calls = reviewed
    original = [service.source(key) for key in ("alpha", "beta")]
    preview = service.preview("alpha", "beta")
    assert preview["version"] == 1
    assert preview["expires_at"] > preview["captured_at"]
    assert service.preview("alpha", "beta")["differences"] == preview["differences"]
    assert not list(tmp_path.iterdir())
    assert not memory.created and not memory.written_nodes and not calls
    assert "pat" not in json.dumps(preview)
    fields = {d["field"]: d for d in preview["differences"]}
    assert set(fields) == {"industry", "location", "WORKS_AT"}
    field = fields["industry"]
    assert [c["passage"] for c in field["candidates"]] == ["alpha memory", "beta memory"]
    flag = fields["WORKS_AT"]
    assert flag["default_choice"] == "both" and flag["needs_review"]
    assert len(flag["candidates"]) == 3
    assert sorted(c["passage"] for c in flag["candidates"]) == [
        "alpha memory",
        "beta memory",
        "beta memory",
    ]
    request = _request(
        preview, preferred="b", decisions={field["id"]: field["candidates"][0]["id"]}
    )
    report = service.execute(**request)
    assert memory.brains["joined"].pat_scopes == ["verification"]
    assert [service.source(key) for key in ("alpha", "beta")] == original
    alice = next(node for node in memory.written_nodes if node.name == "Alice")
    assert alice.properties["location"] == "London"
    assert alice.properties["industry"] == "Retail"
    assert memory.nodes["alpha"][0].properties["location"] == "Paris"
    assert report["nodes_out"] == preview["nodes_out"]
    assert len(report["flags"]) == 1
    for candidate in report["flags"][0]["candidates"]:
        row = memory.get_fact_record(candidate["relationship_id"], "joined")
        assert "valid_to" not in row["properties"]
    assert service.status("operation123") == {"status": "completed", "result": report}
    assert service.execute(**request) == report
    assert memory.created == ["joined"]
    assert "pat-joined" not in next(tmp_path.rglob("*.json")).read_text()
    with pytest.raises(BrainMergeError, match="already in use"):
        service.execute(**{**request, "preferred": "a"})


@pytest.mark.parametrize("decision", ["both", "candidate", "latest"])
def test_explicit_and_date_derived_connection_choices(reviewed, decision):
    service, memory, *_ = reviewed
    if decision == "latest":
        memory.relationships["beta"].pop()
    preview = service.preview("alpha", "beta")
    field = next(d for d in preview["differences"] if d["kind"] == "connection")
    choices = {}
    if decision == "candidate":
        choices[field["id"]] = next(c["id"] for c in field["candidates"] if c["value"] == "Bob")
    elif decision == "both":
        choices[field["id"]] = "both"
    else:
        assert not field["needs_review"]
    result = service.execute(**_request(preview, decisions=choices))
    assert result["flags"] == []
    live = {
        c["value"]
        for c in field["candidates"]
        if not memory.get_fact_record(c["relationship_id"], "joined")["properties"].get("valid_to")
    }
    assert (
        live
        == {"both": {"Northstar", "Bob", "Robert"}, "candidate": {"Bob"}, "latest": {"Robert"}}[
            decision
        ]
    )


def test_preview_rejects_stale_unknown_or_expired_choices_without_writing(reviewed, monkeypatch):
    from datetime import timedelta

    from src.services.brain_merge import preview as module

    service, memory, *_ = reviewed
    preview = service.preview("alpha", "beta")
    row = preview["differences"][0]
    for decisions in ({"missing": "both"}, {row["id"]: "unknown"}, {row["id"]: "both"}):
        with pytest.raises(BrainMergeError) as invalid:
            service.execute(**_request(preview, decisions=decisions))
        assert invalid.value.code == "BRAIN_MERGE_DECISION"
    previous = service.source("alpha")
    memory.passages["alpha"][0].text = "changed"
    assert service.source("alpha")["revision"] != previous["revision"]
    with pytest.raises(BrainMergeError) as stale:
        service.execute(**_request(preview))
    assert stale.value.code == "BRAIN_MERGE_STALE"
    preview = service.preview("alpha", "beta")
    future = module.utc_now() + timedelta(days=2)
    monkeypatch.setattr(module, "utc_now", lambda: future)
    with pytest.raises(BrainMergeError) as expired:
        service.execute(**_request(preview))
    assert expired.value.code == "BRAIN_MERGE_STALE"
    assert not memory.created


def test_reviewer_can_keep_choose_restore_and_detect_changes(reviewed):
    from src.core.saving.validity import is_valid_at, parse_instant

    service, memory, *_ = reviewed
    report = service.execute(**_request(service.preview("alpha", "beta")))
    flag = report["flags"][0]
    ids = {c["value"]: c["relationship_id"] for c in flag["candidates"]}
    baseline = [service.source(key) for key in ("alpha", "beta")]
    keep = _review_request(flag, "both")
    answer = service.review(**keep)
    assert answer == service.review(**keep)
    assert all(not row["properties"].get("valid_to") for row in memory.records.values())
    choose = _review_request(flag, next(c["id"] for c in flag["candidates"] if c["value"] == "Bob"))
    with pytest.raises(BrainMergeError) as stale:
        service.review(**choose)
    assert stale.value.code == "BRAIN_MERGE_STALE"
    choose.update(review_revision=answer["review_revision"])
    answer = service.review(**choose)
    assert service.review(**choose) == answer
    for name, key in ids.items():
        props = memory.get_fact_record(key, "joined")["properties"]
        assert is_valid_at(props, None) == (name == "Bob")
        if name != "Bob":
            assert props["superseded_by"] == ids["Bob"]
            assert not is_valid_at(props, parse_instant(props["valid_to"]))
    restore = {**choose, "choice": "restore", "review_revision": answer["review_revision"]}
    answer = service.review(**restore)
    assert all(is_valid_at(row["properties"], None) for row in memory.records.values())
    memory.records[("joined", ids["Northstar"])]["properties"]["external"] = "changed"
    with pytest.raises(BrainMergeError) as stale:
        service.review(**{**choose, "review_revision": answer["review_revision"]})
    assert stale.value.code == "BRAIN_MERGE_STALE"
    assert all(is_valid_at(row["properties"], None) for row in memory.records.values())
    assert [service.source(key) for key in ("alpha", "beta")] == baseline


def test_failed_and_interrupted_creation_recovery_only_removes_owned_outputs(reviewed):
    from src.services.brain_merge.operations import Receipt

    service, memory, lifecycle, _ = reviewed
    memory.fail_nodes = True
    with pytest.raises(RuntimeError, match="graph write failed"):
        service.execute(**_request(service.preview("alpha", "beta")))
    assert service.status("operation123")["status"] == "failed"
    assert lifecycle.deleted == ["joined"]
    record = Receipt("interrupted")
    with record.claim():
        brain = memory.create_brain("other")
        record.write({"status": "running", "output": "other", "generation": "unknown"})
        assert service.status("interrupted")["status"] == "running"
    with pytest.raises(BrainMergeError) as recovery:
        service.status("interrupted")
    assert recovery.value.code == "BRAIN_MERGE_RECOVERY"
    assert memory.get_brain("other") == brain
    record.write({"status": "running", "output": "other", "generation": brain.id})
    assert service.status("interrupted")["status"] == "failed"
    assert lifecycle.deleted == ["joined", "other"]


def test_recover_mid_review_failure_and_switch_winner(reviewed, monkeypatch):
    service, memory, *_ = reviewed
    result = service.execute(**_request(service.preview("alpha", "beta")))
    flag = result["flags"][0]
    choose = _review_request(flag, flag["candidates"][0]["id"])
    patch = memory.update_properties
    writes = []

    def interrupted(*args, **kwargs):
        writes.append(args[0])
        if len(writes) == 2:
            raise RuntimeError("interrupted")
        return patch(*args, **kwargs)

    monkeypatch.setattr(memory, "update_properties", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        service.review(**choose)
    assert all(not row["properties"].get("valid_to") for row in memory.records.values())
    first = service.review(**choose)
    second_choice = {
        **choose,
        "review_revision": first["review_revision"],
        "choice": flag["candidates"][1]["id"],
    }
    service.review(**second_choice)
    for index, candidate in enumerate(flag["candidates"]):
        row = memory.get_fact_record(candidate["relationship_id"], "joined")
        assert bool(row["properties"].get("deprecated")) == (index != 1)


def test_same_source_issue_and_multi_valued_links_are_preserved(reviewed):
    service, memory, *_ = reviewed
    memory.relationships["alpha"].clear()
    for row in memory.relationships["beta"]:
        if row["name"] == "WORKS_AT":
            row["name"] = "KNOWS"
            row["properties"].setdefault("source_timestamp", "2020-03-04")
    preview = service.preview("alpha", "beta")
    group = next(d for d in preview["differences"] if d["kind"] == "connection")
    assert group["existing"] is True
    assert group["default_choice"] == "both"
    assert len(service.execute(**_request(preview))["flags"]) == 1
    assert all(not row["properties"].get("deprecated") for row in memory.records.values())


def test_empty_review_and_running_status_before_first_write(reviewed):
    from src.services.brain_merge.operations import Receipt

    service, memory, *_ = reviewed
    for side in ("alpha", "beta"):
        memory.nodes[side].clear()
        memory.relationships[side].clear()
    with Receipt("operation123").claim():
        assert service.status("operation123") == {"status": "running"}
    preview = service.preview("alpha", "beta")
    assert preview["differences"] == []
    assert service.execute(**_request(preview))["flags"] == []


def test_clear_forgets_report_evidence_for_output_only(reviewed, tmp_path):
    from test_brain_lifecycle import service as lifecycle

    service, *_ = reviewed
    service.execute(**_request(service.preview("alpha", "beta")))
    cleaner, _ = lifecycle([])
    cleaner.clear("alpha")
    assert service.status("operation123")["status"] == "completed"
    cleaner.clear("joined")
    with pytest.raises(BrainMergeError) as missing:
        service.status("operation123")
    assert missing.value.code == "BRAIN_MERGE_UNKNOWN"
    assert not list(tmp_path.rglob("*.json"))
