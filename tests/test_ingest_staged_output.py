import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src.core.saving import ingest_staged_output as staged

pytestmark = pytest.mark.usefixtures("memory_graph_touches")


def test_identical_output_survives_store_normalization(monkeypatch):
    from datetime import datetime

    from bson import decode, encode

    documents = {}

    def update_one(query, update, *, upsert):
        assert upsert and "$set" not in update
        documents.setdefault(query["_id"], decode(encode({**query, **update["$setOnInsert"]})))

    storage = Mock(update_one=update_one, find_one=lambda query: documents.get(query["_id"]))
    monkeypatch.setattr(staged, "collection", lambda brain, name: storage)
    operations = [{
        "adapter": "graph",
        "method": "update_properties",
        "args": {
            "ids": (1, 2),
            "seen": datetime(2026, 12, 11, 6, 40, 14, 592583),
            "score": float("nan"),
        },
    }]
    ref = staged.save_output("brain", "root", "unit", "attempt", operations)
    stored = documents[ref]["operations"]
    assert stored != operations
    assert stored[0]["args"]["ids"] == [1, 2]
    assert staged.save_output("brain", "root", "unit", "attempt", operations) == ref
    assert documents[ref]["operations"] == stored
    assert staged.load_output("brain", "root", ref) == stored


def test_different_output_for_one_attempt_is_not_replaced(monkeypatch):
    documents = {}

    def update_one(query, update, *, upsert):
        assert upsert and "$set" not in update
        documents.setdefault(query["_id"], {**query, **update["$setOnInsert"]})

    storage = Mock(update_one=update_one, find_one=lambda query: documents.get(query["_id"]))
    monkeypatch.setattr(staged, "collection", lambda brain, name: storage)
    ref = staged.save_output("brain", "root", "unit", "attempt", [{"flag": True}])
    before = documents[ref]["operations"]
    with pytest.raises(ValueError, match="different output"):
        staged.save_output("brain", "root", "unit", "attempt", [{"flag": 1}])
    with pytest.raises(ValueError, match="different output"):
        staged.save_output("brain", "root", "unit", "attempt", [{"flag": False}])
    documents[ref]["operations"] = [{"score": 1}]
    assert staged.save_output("brain", "root", "unit", "attempt", [{"score": 1.0}]) == ref
    assert documents[ref]["operations"] == [{"score": 1}]
    documents[ref]["operations"] = before
    assert staged.load_output("brain", "root", ref) == before


def test_follow_up_read_uses_primary_when_available(monkeypatch):
    from pymongo.read_preferences import ReadPreference

    documents = {}

    class Storage:
        def update_one(self, query, update, *, upsert):
            assert upsert and "$set" not in update
            documents.setdefault(query["_id"], {**query, **update["$setOnInsert"]})

        def find_one(self, _query):
            raise AssertionError("follow-up read must use the primary")

        def with_options(self, *, read_preference):
            assert read_preference is ReadPreference.PRIMARY
            return Primary()

    class Primary:
        def find_one(self, query):
            return documents[query["_id"]]

    monkeypatch.setattr(staged, "collection", lambda brain, name: Storage())
    operations = [{"flag": True}]
    ref = staged.save_output("brain", "root", "unit", "attempt", operations)
    assert staged.save_output("brain", "root", "unit", "attempt", operations) == ref
    assert documents[ref]["operations"] == operations


def _jsonb_readback(value):
    from decimal import Decimal

    def parse_float(text):
        number = Decimal(text)
        if number == number.to_integral_value():
            return int(number)
        return float(text)

    return json.loads(json.dumps(value), parse_float=parse_float)


def test_canonical_numbers_match_jsonb_big_integer_round_trip():
    linkedin_id = 1234567890123456789
    google_style_id = 123456789012345678901
    float_like_linkedin = float(linkedin_id)
    float_like_google = float(google_style_id)
    jsonb_linkedin = _jsonb_readback({"id": float_like_linkedin})["id"]
    jsonb_google = _jsonb_readback({"id": float_like_google})["id"]

    assert float_like_linkedin != jsonb_linkedin
    assert float_like_google != jsonb_google
    assert staged._canonical(float_like_linkedin) == staged._canonical(jsonb_linkedin)
    assert staged._canonical(float_like_google) == staged._canonical(jsonb_google)
    assert staged._canonical(linkedin_id) == staged._canonical(linkedin_id)
    assert staged._canonical(linkedin_id) != staged._canonical(linkedin_id + 1)
    assert staged._canonical(float_like_linkedin) != staged._canonical(linkedin_id)
    assert staged._canonical(True) != staged._canonical(1)
    assert staged._canonical(1) == staged._canonical(1.0)


def test_save_output_accepts_jsonb_normalized_big_integers(monkeypatch):
    saved = {}

    def update_one(query, update, *, upsert):
        assert upsert and "$set" not in update
        document = {**query, **update["$setOnInsert"]}
        saved.setdefault(query["_id"], _jsonb_readback(document))

    storage = Mock(update_one=update_one, find_one=lambda query: saved.get(query["_id"]))
    monkeypatch.setattr(staged, "collection", lambda brain, name: storage)
    operations = [{
        "adapter": "graph",
        "method": "update_properties",
        "args": {
            "linkedin_id": float(1234567890123456789),
            "style_guide_id": float(123456789012345678901),
            "exact_id": 123456789012345678901,
        },
    }]
    ref = staged.save_output("brain", "root", "unit", "attempt", operations)
    stored = saved[ref]["operations"][0]["args"]
    assert stored["linkedin_id"] != operations[0]["args"]["linkedin_id"]
    assert stored["style_guide_id"] != operations[0]["args"]["style_guide_id"]
    assert staged.save_output("brain", "root", "unit", "attempt", operations) == ref
    with pytest.raises(ValueError, match="different output"):
        staged.save_output(
            "brain",
            "root",
            "unit",
            "attempt",
            [{
                "adapter": "graph",
                "method": "update_properties",
                "args": {
                    "linkedin_id": float(1234567890123456789),
                    "style_guide_id": float(123456789012345678901),
                    "exact_id": 123456789012345678902,
                },
            }],
        )
    assert stored["exact_id"] == 123456789012345678901


def test_save_output_survives_postgresql_jsonb_big_integers(monkeypatch):
    import os
    from contextlib import contextmanager
    from uuid import uuid4

    import psycopg2

    if os.getenv("INGEST_TEST_POSTGRES") != "1":
        pytest.skip("Run with INGEST_TEST_POSTGRES=1 against an isolated PostgreSQL instance")

    from src.core.saving.pipeline_store import DDL, PostgreSQLCollection

    brain = f"jsonb{uuid4().hex}"
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        user=os.getenv("POSTGRES_USERNAME", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "test-password"),
        dbname=os.getenv("POSTGRES_MAINTENANCE_DATABASE", "postgres"),
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f'CREATE DATABASE "{brain}"')
    conn.close()

    @contextmanager
    def brain_connection(_brain_id):
        connection = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", "5432"),
            user=os.getenv("POSTGRES_USERNAME", "postgres"),
            password=os.getenv("POSTGRES_PASSWORD", "test-password"),
            dbname=brain,
        )
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    client = type("Client", (), {"_brain_connection": staticmethod(brain_connection)})()
    with brain_connection(brain) as setup:
        with setup.cursor() as cur:
            cur.execute(DDL)
    outputs = PostgreSQLCollection(client, brain, "ingest_staged_outputs")
    monkeypatch.setattr(staged, "collection", lambda _brain, _name: outputs)
    operations = [{
        "args": {
            "linkedin_id": float(1234567890123456789),
            "style_guide_id": float(123456789012345678901),
            "exact_id": 98765432109876543210,
        }
    }]
    try:
        ref = staged.save_output(brain, "root", "unit", "attempt", operations)
        stored = outputs.find_one({"_id": ref})["operations"][0]["args"]
        assert stored["linkedin_id"] != operations[0]["args"]["linkedin_id"]
        assert stored["style_guide_id"] != operations[0]["args"]["style_guide_id"]
        assert staged.save_output(brain, "root", "unit", "attempt", operations) == ref
        with pytest.raises(ValueError, match="different output"):
            staged.save_output(
                brain,
                "root",
                "unit",
                "attempt",
                [{"args": {**operations[0]["args"], "exact_id": 1}}],
            )
    finally:
        drop = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", "5432"),
            user=os.getenv("POSTGRES_USERNAME", "postgres"),
            password=os.getenv("POSTGRES_PASSWORD", "test-password"),
            dbname=os.getenv("POSTGRES_MAINTENANCE_DATABASE", "postgres"),
        )
        drop.autocommit = True
        with drop.cursor() as cur:
            cur.execute(f'DROP DATABASE IF EXISTS "{brain}"')
        drop.close()


def test_json_text_document_matches_normalized_output(monkeypatch):
    import json

    saved = {}

    def update_one(query, update, *, upsert):
        assert upsert and "$set" not in update
        document = {**query, **update["$setOnInsert"]}
        document["operations"] = json.loads(json.dumps(document["operations"]))
        saved["text"] = json.dumps(document)

    storage = Mock(update_one=update_one, find_one=lambda query: saved["text"])
    monkeypatch.setattr(staged, "collection", lambda brain, name: storage)
    operations = [{"ids": (1, 2), "score": 1.0}]
    ref = staged.save_output("brain", "root", "unit", "attempt", operations)
    assert staged.save_output("brain", "root", "unit", "attempt", operations) == ref
    assert json.loads(saved["text"])["operations"] == [{"ids": [1, 2], "score": 1.0}]


def test_missing_stored_output_is_rejected(monkeypatch):
    storage = Mock(
        update_one=Mock(),
        find_one=Mock(return_value=None),
    )
    monkeypatch.setattr(staged, "collection", lambda brain, name: storage)
    with pytest.raises(ValueError, match="different output"):
        staged.save_output("brain", "root", "unit", "attempt", [])
    storage.update_one.assert_called_once()


def test_staged_output_is_immutable_and_scoped(monkeypatch):
    documents = {}

    def update_one(query, update, *, upsert):
        assert upsert
        documents.setdefault(query["_id"], {**query, **update["$setOnInsert"]})

    def find_one(query):
        return next(
            (doc for doc in documents.values() if all(doc.get(k) == v for k, v in query.items())),
            None,
        )

    storage = Mock(update_one=update_one, find_one=find_one)
    monkeypatch.setattr(staged, "collection", lambda brain, name: storage)
    operations = [{"adapter": "data", "method": "save_text_chunk", "args": {"id": "one"}}]
    ref = staged.save_output("brain", "root", "unit", "attempt", operations)
    assert staged.save_output("brain", "root", "unit", "attempt", operations) == ref
    assert staged.load_output("brain", "root", ref) == operations
    assert staged.save_output("brain", "root", "unit", "replacement", []) != ref
    with pytest.raises(ValueError):
        staged.save_output("brain", "root", "unit", "attempt", [])
    with pytest.raises(LookupError):
        staged.load_output("brain", "other-root", ref)


def test_data_adapter_captures_writes_in_attempt_scope():
    from src.adapters.data import DataAdapter
    from src.constants.data import TextChunk
    from src.core.saving.ingest_write_buffer import capture_writes

    adapter = DataAdapter()
    adapter.add_client(Mock())
    chunk = TextChunk(text="staged")
    with capture_writes("brain") as operations:
        assert adapter.save_text_chunk(chunk, "brain") is chunk
        assert operations == [{
            "adapter": "data",
            "method": "save_text_chunk",
            "args": {"text_chunk": chunk.model_dump(mode="json")},
        }]
        with pytest.raises(ValueError):
            adapter.save_text_chunk(chunk, "other")
    adapter.data.save_text_chunk.assert_not_called()
    adapter.save_text_chunk(chunk, "brain")
    adapter.data.save_text_chunk.assert_called_once_with(text_chunk=chunk, brain_id="brain")


def test_publication_replays_same_operation_ids_after_failure(monkeypatch):
    from src.core.saving import ingest_publication as publisher

    unit = {"output_ref": "output", "operation_id": "unit", "cursor": 3}
    monkeypatch.setattr(publisher, "next_publication_unit", lambda *_: unit)
    monkeypatch.setattr(publisher, "load_output", lambda *_: ["first", "second"])
    advance = Mock()
    monkeypatch.setattr(publisher, "advance_publication", advance)
    replay = Mock(side_effect=[None, RuntimeError("interrupted"), None, None])

    with pytest.raises(RuntimeError, match="interrupted"):
        publisher.publish_next_unit("brain", "root", replay)
    advance.assert_not_called()
    assert publisher.publish_next_unit("brain", "root", replay)
    assert replay.call_args_list[:2] == replay.call_args_list[2:]
    advance.assert_called_once_with("brain", "root", 3)


def test_staged_vector_write_uses_replayable_identity():
    from src.adapters.embeddings import VectorStoreAdapter
    from src.constants.embeddings import Vector
    from src.core.saving.ingest_publication import replay_vector_operation
    from src.core.saving.ingest_write_buffer import capture_writes
    from src.lib.postgresql.vectors import string_to_int64

    adapter = VectorStoreAdapter()
    client = Mock()
    adapter.add_client(client)
    vector = Vector(id="stable", embeddings=[1.0], metadata={})
    with capture_writes("brain") as operations:
        assert adapter.add_vectors([vector], "data", "brain") == [string_to_int64("stable")]
    client.add_vectors.assert_not_called()

    replay_vector_operation(client, "brain", operations[0])
    replay_vector_operation(client, "brain", operations[0])
    assert client.upsert_staged_vectors.call_count == 2
    client.upsert_staged_vectors.assert_called_with([vector], "data", "brain")


def test_rollback_vector_operation_deletes_int64_primary_keys():
    from src.core.saving.ingest_publication import rollback_vector_operation
    from src.lib.postgresql.vectors import string_to_int64

    client = Mock()
    rollback_vector_operation(
        client,
        "brain",
        {
            "method": "add_vectors",
            "args": {
                "store": "data",
                "vectors": [{"id": "stable", "embeddings": [1.0]}],
            },
        },
    )
    client.remove_vectors.assert_called_once_with(
        [string_to_int64("stable")], "data", "brain"
    )


def test_staged_reference_reads_eager_result_without_get(monkeypatch):
    from src.core.saving import ingest_worker

    class Eager:
        def __init__(self, result, failed=False):
            self.result = result
            self._failed = failed

        def failed(self):
            return self._failed

        def successful(self):
            return not self._failed

        def get(self):
            raise RuntimeError("Never call result.get() within a task!")

    applied = {}

    def apply(*, args=None, kwargs=None, task_id=None, headers=None):
        applied["args"] = args
        applied["kwargs"] = kwargs
        applied["task_id"] = task_id
        applied["headers"] = headers
        return Eager("extracted")

    monkeypatch.setattr(
        ingest_worker,
        "_load_staged_message",
        lambda *_: {"kind": "source", "payload": {"text": "doc"}, "headers": {"trace": "1"}},
    )
    monkeypatch.setattr(
        "src.workers.tasks.ingestion.ingest_data",
        SimpleNamespace(apply=apply),
    )
    monkeypatch.setattr("src.workers.tasks.ingestion.ingest_file", SimpleNamespace(apply=apply))
    monkeypatch.setattr(
        "src.workers.tasks.ingestion.ingest_structured_data", SimpleNamespace(apply=apply)
    )
    monkeypatch.setattr("src.workers.tasks.ingestion.ingest_url", SimpleNamespace(apply=apply))

    assert ingest_worker.ingest_staged_reference("brain", "root", "unit") == "extracted"
    assert applied["task_id"] == "unit"
    assert applied["headers"]["staged_ingestion_root"] == "root"
    assert applied["args"] == [{"text": "doc", "brain_id": "brain"}]


def test_staged_reference_reraises_eager_failure_without_get(monkeypatch):
    from src.core.saving import ingest_worker

    class Eager:
        result = ValueError("extract failed")

        def failed(self):
            return True

        def successful(self):
            return False

        def get(self):
            raise RuntimeError("Never call result.get() within a task!")

    monkeypatch.setattr(
        ingest_worker,
        "_load_staged_message",
        lambda *_: {"kind": "file_discovery", "payload": {"path": "a.pdf"}},
    )
    monkeypatch.setattr(
        "src.workers.tasks.ingestion.ingest_file",
        SimpleNamespace(apply=lambda **_kwargs: Eager()),
    )
    monkeypatch.setattr("src.workers.tasks.ingestion.ingest_data", SimpleNamespace())
    monkeypatch.setattr("src.workers.tasks.ingestion.ingest_structured_data", SimpleNamespace())
    monkeypatch.setattr("src.workers.tasks.ingestion.ingest_url", SimpleNamespace())

    with pytest.raises(ValueError, match="extract failed"):
        ingest_worker.ingest_staged_reference("brain", "root", "unit")


def test_staged_reference_returns_none_when_eager_task_is_ignored(monkeypatch):
    from celery.exceptions import Ignore

    from src.core.saving import ingest_worker

    class Eager:
        result = Ignore()

        def failed(self):
            return False

        def successful(self):
            return False

        def get(self):
            raise RuntimeError("Never call result.get() within a task!")

    monkeypatch.setattr(
        ingest_worker,
        "_load_staged_message",
        lambda *_: {"kind": "source", "payload": {}},
    )
    monkeypatch.setattr(
        "src.workers.tasks.ingestion.ingest_data",
        SimpleNamespace(apply=lambda **_kwargs: Eager()),
    )
    monkeypatch.setattr("src.workers.tasks.ingestion.ingest_file", SimpleNamespace())
    monkeypatch.setattr("src.workers.tasks.ingestion.ingest_structured_data", SimpleNamespace())
    monkeypatch.setattr("src.workers.tasks.ingestion.ingest_url", SimpleNamespace())

    assert ingest_worker.ingest_staged_reference("brain", "root", "unit") is None


def test_worker_commits_only_while_claim_is_current(monkeypatch):
    from src.core.saving import ingest_worker

    monkeypatch.setattr(ingest_worker.ingest_staging, "claim_unit", lambda *_: "attempt")
    renew = Mock(side_effect=[False, True])
    monkeypatch.setattr(ingest_worker.ingest_staging, "renew_claim", renew)
    commit = Mock(return_value=True)
    monkeypatch.setattr(ingest_worker, "commit_output", commit)
    process = Mock()

    assert not ingest_worker.execute_staged_unit("brain", "root", "unit", process)
    commit.assert_not_called()
    assert ingest_worker.execute_staged_unit("brain", "root", "unit", process)
    commit.assert_called_once_with("brain", "root", "unit", "attempt", [])


def test_run_publisher_holds_gate_through_completion(monkeypatch):
    from contextlib import contextmanager
    from src.core.saving import ingest_publication as publisher

    events = []

    @contextmanager
    def gate(brain, root):
        events.append(("enter", brain, root))
        yield
        events.append(("exit", brain, root))

    def publish_unit(brain, root, replay):
        if events[-1][0] == "replay":
            return False
        replay(brain, "op:0", {"adapter": "data"})
        return True

    monkeypatch.setattr(publisher, "publish_next_unit", publish_unit)
    monkeypatch.setattr(
        publisher, "replay_data_operation",
        lambda client, brain, operation: events.append(("replay", brain, operation)),
    )
    monkeypatch.setattr(
        publisher.ingest_cancellation, "_runs",
        lambda brain: SimpleNamespace(find_one=lambda query: {"status": "publishing"}),
    )
    monkeypatch.setattr(
        publisher, "finish_publication",
        lambda brain, root: events.append(("finish", brain, root)) or {"status": "completed"},
    )
    monkeypatch.setattr(
        publisher, "discard_outputs",
        lambda brain, root: events.append(("cleanup", brain, root)),
    )
    monkeypatch.setattr(publisher.ingest_staging, "mark_cleanup_complete", lambda brain, root: None)
    publisher.publish_staged_run("brain", "root", gate, Mock(), Mock())
    assert [event[0] for event in events] == ["enter", "replay", "finish", "cleanup", "exit"]


def test_publish_runs_conflict_check_when_flag_on(monkeypatch):
    from contextlib import contextmanager
    from src.core.saving import ingest_publication as publisher

    events = []

    @contextmanager
    def gate(brain, root):
        yield

    def publish_unit(brain, root, replay):
        if events:
            return False
        replay(
            brain,
            "op:0",
            {
                "adapter": "graph",
                "method": "add_relationship",
                "args": {
                    "predicate": {"uuid": "fact-1"},
                    "subject": {"uuid": "policy-1"},
                },
            },
        )
        events.append("replay")
        return True

    monkeypatch.setattr(publisher, "publish_next_unit", publish_unit)
    monkeypatch.setattr(publisher, "replay_graph_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        publisher.ingest_cancellation,
        "_runs",
        lambda brain: SimpleNamespace(find_one=lambda query: {"status": "publishing"}),
    )
    monkeypatch.setattr(publisher, "finish_publication", lambda brain, root: {"status": "completed"})
    monkeypatch.setattr(publisher, "discard_outputs", lambda brain, root: None)
    monkeypatch.setattr(publisher.ingest_staging, "mark_cleanup_complete", lambda brain, root: None)

    called = {}

    def fake_detect(brain_id, fact_ids, subject_uuids=None):
        called["brain_id"] = brain_id
        called["fact_ids"] = list(fact_ids)
        called["subject_uuids"] = list(subject_uuids or [])

    monkeypatch.setattr(
        "src.core.saving.conflicts.maybe_detect_after_ingest", fake_detect
    )
    monkeypatch.setenv("CONFLICT_DETECT_ON_INGEST", "true")
    publisher.publish_staged_run("brain", "root", gate, Mock(), Mock(), Mock())
    assert called == {
        "brain_id": "brain",
        "fact_ids": ["fact-1"],
        "subject_uuids": ["policy-1"],
    }


def test_publish_includes_subjects_from_units_before_resume(monkeypatch):
    from contextlib import contextmanager
    from src.core.saving import ingest_publication as publisher

    events = []

    @contextmanager
    def gate(brain, root):
        yield

    def publish_unit(brain, root, replay):
        if events:
            return False
        replay(
            brain,
            "op:1",
            {
                "adapter": "graph",
                "method": "add_relationship",
                "args": {
                    "predicate": {"uuid": "fact-2"},
                    "subject": {"uuid": "policy-2"},
                },
            },
        )
        events.append("replay")
        return True

    monkeypatch.setattr(publisher, "publish_next_unit", publish_unit)
    monkeypatch.setattr(publisher, "replay_graph_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        publisher.ingest_cancellation,
        "_runs",
        lambda brain: SimpleNamespace(find_one=lambda query: {"status": "publishing"}),
    )
    monkeypatch.setattr(
        publisher.ingest_staging,
        "published_units_before_cursor",
        lambda brain, root: [{"output_ref": "prior"}],
    )
    monkeypatch.setattr(
        publisher,
        "load_output",
        lambda brain, root, ref: [
            {
                "adapter": "graph",
                "method": "add_relationship",
                "args": {
                    "predicate": {"uuid": "fact-0"},
                    "subject": {"uuid": "policy-0"},
                },
            }
        ]
        if ref == "prior"
        else [],
    )
    monkeypatch.setattr(publisher, "finish_publication", lambda brain, root: {"status": "completed"})
    monkeypatch.setattr(publisher, "discard_outputs", lambda brain, root: None)
    monkeypatch.setattr(publisher.ingest_staging, "mark_cleanup_complete", lambda brain, root: None)

    called = {}

    def fake_detect(brain_id, fact_ids, subject_uuids=None):
        called["fact_ids"] = list(fact_ids)
        called["subject_uuids"] = list(subject_uuids or [])

    monkeypatch.setattr(
        "src.core.saving.conflicts.maybe_detect_after_ingest", fake_detect
    )
    monkeypatch.setenv("CONFLICT_DETECT_ON_INGEST", "true")
    publisher.publish_staged_run("brain", "root", gate, Mock(), Mock(), Mock())
    assert called["fact_ids"] == ["fact-0", "fact-2"]
    assert called["subject_uuids"] == ["policy-0", "policy-2"]


def test_publish_skips_conflict_scan_when_prior_output_unreadable(monkeypatch):
    from contextlib import contextmanager
    from src.core.saving import ingest_publication as publisher

    events = []
    order = []

    @contextmanager
    def gate(brain, root):
        order.append("enter")
        yield
        order.append("exit")

    def publish_unit(brain, root, replay):
        if events:
            return False
        replay(
            brain,
            "op:1",
            {
                "adapter": "graph",
                "method": "add_relationship",
                "args": {
                    "predicate": {"uuid": "fact-2"},
                    "subject": {"uuid": "policy-2"},
                },
            },
        )
        events.append("replay")
        return True

    def prior_units(brain, root):
        order.append("prior")
        return [{"output_ref": "missing"}]

    monkeypatch.setattr(publisher, "publish_next_unit", publish_unit)
    monkeypatch.setattr(publisher, "replay_graph_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        publisher.ingest_cancellation,
        "_runs",
        lambda brain: SimpleNamespace(find_one=lambda query: {"status": "publishing"}),
    )
    monkeypatch.setattr(
        publisher.ingest_staging, "published_units_before_cursor", prior_units
    )
    monkeypatch.setattr(
        publisher, "load_output", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("gone"))
    )
    monkeypatch.setattr(publisher, "finish_publication", lambda brain, root: {"status": "completed"})
    monkeypatch.setattr(publisher, "discard_outputs", lambda brain, root: None)
    monkeypatch.setattr(publisher.ingest_staging, "mark_cleanup_complete", lambda brain, root: None)
    called = {}

    def fake_detect(*args, **kwargs):
        called["ran"] = True

    monkeypatch.setattr("src.core.saving.conflicts.maybe_detect_after_ingest", fake_detect)
    monkeypatch.setenv("CONFLICT_DETECT_ON_INGEST", "true")
    with patch.object(publisher.logger, "exception") as logged:
        finished = publisher.publish_staged_run(
            "brain", "root", gate, Mock(), Mock(), Mock()
        )
    assert finished == {"status": "completed"}
    assert "ran" not in called
    assert order[:2] == ["enter", "prior"]
    logged.assert_called()


def test_publish_logs_conflict_detection_errors(monkeypatch):
    from contextlib import contextmanager
    from src.core.saving import ingest_publication as publisher

    events = []

    @contextmanager
    def gate(brain, root):
        yield

    def publish_unit(brain, root, replay):
        if events:
            return False
        replay(
            brain,
            "op:0",
            {
                "adapter": "graph",
                "method": "add_relationship",
                "args": {
                    "predicate": {"uuid": "fact-1"},
                    "subject": {"uuid": "policy-1"},
                },
            },
        )
        events.append("replay")
        return True

    monkeypatch.setattr(publisher, "publish_next_unit", publish_unit)
    monkeypatch.setattr(publisher, "replay_graph_operation", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        publisher.ingest_cancellation,
        "_runs",
        lambda brain: SimpleNamespace(find_one=lambda query: {"status": "publishing"}),
    )
    monkeypatch.setattr(publisher, "finish_publication", lambda brain, root: {"status": "completed"})
    monkeypatch.setattr(publisher, "discard_outputs", lambda brain, root: None)
    monkeypatch.setattr(publisher.ingest_staging, "mark_cleanup_complete", lambda brain, root: None)
    monkeypatch.setenv("CONFLICT_DETECT_ON_INGEST", "true")

    def boom(*args, **kwargs):
        raise RuntimeError("detect failed")

    monkeypatch.setattr(
        "src.core.saving.conflicts.maybe_detect_after_ingest", boom
    )
    with patch.object(publisher.logger, "exception") as logged:
        publisher.publish_staged_run("brain", "root", gate, Mock(), Mock(), Mock())
    logged.assert_called_once()
    assert "conflict detection after staged publish failed" in logged.call_args.args[0]


def test_maybe_detect_skips_while_writes_are_staged(monkeypatch):
    from src.core.saving.conflicts import maybe_detect_after_ingest
    from src.core.saving.ingest_write_buffer import capture_writes

    fake_tasks = Mock()
    monkeypatch.setenv("CONFLICT_DETECT_ON_INGEST", "true")
    monkeypatch.setattr(
        "src.workers.tasks.conflicts.detect_conflicts_incremental",
        fake_tasks,
        raising=False,
    )
    with patch.dict("sys.modules", {"src.workers.tasks.conflicts": fake_tasks}):
        with capture_writes("brain"):
            maybe_detect_after_ingest("brain", ["fact-1"], subject_uuids=["policy-1"])
    fake_tasks.detect_conflicts_incremental.apply_async.assert_not_called()


def test_http_gate_spans_response_and_allows_task_polling(monkeypatch):
    import asyncio
    from contextlib import contextmanager
    from src.services.api.middlewares import ingest_publication as middleware

    events = []

    @contextmanager
    def gate(brain):
        events.append(("enter", brain))
        yield
        events.append(("exit", brain))

    async def app(scope, receive, send):
        events.append(("response", scope["path"]))

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setattr(middleware, "brain_access", gate)
    guarded = middleware.IngestPublicationMiddleware(app)
    scope = {"type": "http", "method": "GET", "state": {"brain_id": "brain"}}
    asyncio.run(guarded({**scope, "path": "/retrieve"}, None, None))
    asyncio.run(guarded({**scope, "path": "/tasks/task"}, None, None))
    assert events == [
        ("enter", "brain"), ("response", "/retrieve"), ("exit", "brain"),
        ("response", "/tasks/task"),
    ]


def test_staged_index_and_vector_removal_do_not_touch_live_stores():
    from src.adapters.embeddings import VectorStoreAdapter
    from src.adapters.graph import GraphAdapter
    from src.core.saving.ingest_publication import replay_graph_operation, replay_vector_operation
    from src.core.saving.ingest_write_buffer import capture_writes

    graph = GraphAdapter()
    graph.graph = Mock()
    vectors = VectorStoreAdapter()
    vectors.add_client(Mock())

    with capture_writes("brain") as operations:
        graph.refresh_hub_bridges_for_entities(["node"], "brain")
        vectors.remove_vectors(["vector"], "data", "brain")

    graph.graph.refresh_hub_bridges_for_entities.assert_not_called()
    vectors.vector_store.remove_vectors.assert_not_called()
    replay_graph_operation(graph.graph, "brain", operations[0])
    replay_vector_operation(vectors.vector_store, "brain", operations[1])
    graph.graph.refresh_hub_bridges_for_entities.assert_called_once_with("brain", ["node"])
    vectors.vector_store.remove_vectors.assert_called_once_with(["vector"], "data", "brain")


def test_staging_context_can_capture_executor_writes():
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from src.core.saving.ingest_write_buffer import capture_operation, capture_writes

    operation = {"adapter": "vector", "method": "remove_vectors"}
    with capture_writes("brain") as operations, ThreadPoolExecutor() as executor:
        future = executor.submit(copy_context().run, capture_operation, "brain", operation)
        assert future.result()
    assert operations == [operation]


def test_staging_vector_lookup_sees_inserts_and_removals():
    from src.adapters.embeddings import VectorStoreAdapter
    from src.constants.embeddings import Vector
    from src.core.saving.ingest_write_buffer import capture_writes

    adapter = VectorStoreAdapter()
    adapter.add_client(Mock(get_by_ids=Mock(return_value=[])))
    vector = Vector(id="stable", embeddings=[1.0], metadata={})
    with capture_writes("brain"):
        ids = adapter.add_vectors([vector], "relationships", "brain")
        assert adapter.get_by_ids(ids, "relationships", "brain") == [vector]
        adapter.remove_vectors(ids, "relationships", "brain")
        assert adapter.get_by_ids(ids, "relationships", "brain") == []
    adapter.vector_store.get_by_ids.assert_not_called()
    adapter.get_by_ids(ids, "relationships", "brain")
    adapter.vector_store.get_by_ids.assert_called_once_with(ids, "relationships", "brain")
