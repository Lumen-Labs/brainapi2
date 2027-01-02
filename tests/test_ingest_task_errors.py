import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from src.core.saving.ingest_task_errors import (
    MAX_TASK_ERROR_LENGTH,
    format_task_error,
    sanitize_task_error_text,
)

pytestmark = pytest.mark.usefixtures("memory_graph_touches")


def test_format_task_error_includes_class_and_caps_length():
    error = format_task_error(ValueError("x" * 800))
    assert error.startswith("ValueError:")
    assert len(error) <= MAX_TASK_ERROR_LENGTH
    assert error.endswith("...")


def test_sanitize_task_error_redacts_secrets_tokens_ips_and_documents():
    text = (
        "save failed token=super-secret-token "
        "Bearer abc.def.ghi "
        "from 203.0.113.10 "
        "```json\n{\"openapi\": \"3.0\", \"paths\": {\"/v2/posts\": {}}}\n``` "
        + ("{\"linkedin\": true, \"payload\": \"" + ("a" * 300) + "\"}")
    )
    sanitized = sanitize_task_error_text(
        text,
        environ={"OPENAI_API_KEY": "sk-live-secret-value-123456"},
    )
    assert "super-secret-token" not in sanitized
    assert "abc.def.ghi" not in sanitized
    assert "203.0.113.10" not in sanitized
    assert "openapi" not in sanitized
    assert "sk-live-secret-value-123456" not in sanitized
    assert "[redacted]" in sanitized
    assert "[document omitted]" in sanitized


def test_empty_exception_still_records_class_name():
    assert format_task_error(RuntimeError()) == "RuntimeError"


@pytest.fixture
def staged_run(monkeypatch):
    from src.core.saving import ingest_cancellation as cancellation

    documents = {}

    def find_one(query):
        row = documents.get(query["_id"])
        return row.copy() if row else None

    def update_one(query, update, upsert=False):
        task_id = query["_id"]
        if upsert:
            documents.setdefault(task_id, {"_id": task_id, **update["$setOnInsert"]})
        row = documents[task_id]
        if "revision" in query and row["revision"] != query["revision"]:
            return SimpleNamespace(modified_count=0)
        row.update(update.get("$set", {}))
        return SimpleNamespace(modified_count=1)

    monkeypatch.setenv("INGESTION_CANCELLATION_ENABLED", "1")
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setattr(
        cancellation,
        "_runs",
        lambda brain_id: SimpleNamespace(find_one=find_one, update_one=update_one)
        if brain_id == "brain"
        else Mock(find_one=Mock(return_value=None)),
    )
    cancellation.register("brain", "root")
    return documents


def test_save_step_failure_records_error_and_stage(staged_run, monkeypatch, caplog):
    from src.core.saving import ingest_cancellation as cancellation
    from src.core.saving import ingest_staged_output, ingest_staging as staging, ingest_worker

    unit = staging.create_run("brain", "job", message={"payload": {}})
    monkeypatch.setattr(
        ingest_staged_output,
        "save_output",
        Mock(side_effect=TypeError("Staging output is not JSON-compatible: datetime")),
    )
    with caplog.at_level("ERROR"):
        for _ in range(staging.MAX_UNIT_FAILURES):
            with pytest.raises(TypeError, match="JSON-compatible"):
                ingest_worker.execute_staged_unit("brain", "job", unit, lambda: None)
    discarded = staging.finish_discard("brain", "job")
    assert discarded["status"] == "failed"
    assert discarded["stage"] == "save"
    assert discarded["error"]
    assert "TypeError" in discarded["error"]
    assert "JSON-compatible" in discarded["error"]
    state = cancellation.public_state(
        "brain",
        "job",
        {"status": "completed", "stage": "completed", "error": None, "task_id": "job"},
    )
    assert state["status"] == "failed"
    assert state["stage"] == "save"
    assert state["error"]
    assert "TypeError" in state["error"]
    assert any(
        "job" in record.getMessage() and "save" in record.getMessage()
        for record in caplog.records
    )


def test_publish_failure_records_error_and_stage(staged_run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate
    from src.core.saving import ingest_cancellation as cancellation
    from src.core.saving import ingest_recovery, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    staging.create_run("brain", "staged")
    unit = staging.register_unit("brain", "staged", "source", {"payload": {}})
    token = staging.claim_unit("brain", "staged", unit)
    staging.complete_unit("brain", "staged", unit, token, "out")
    staging.seal_units("brain", "staged")
    assert staging.close_staging("brain", "staged")["status"] == "publishing"

    def publish(brain_id, root_id):
        raise RuntimeError("publish write failed")

    def rollback(brain_id, root_id):
        return None

    for _ in range(staging.MAX_SETTLEMENT_FAILURES - 1):
        with pytest.raises(RuntimeError, match="publish write failed"):
            ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
    ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    if stored["status"] == "discarding":
        stored = staging.finish_discard("brain", "staged")
    assert stored["status"] == "failed"
    assert stored["error"]
    assert "RuntimeError" in stored["error"]
    assert stored["stage"] == "save"
    state = cancellation.public_state(
        "brain",
        "staged",
        {"status": "completed", "error": None, "task_id": "staged"},
    )
    assert state["status"] == "failed"
    assert state["error"]
    assert "RuntimeError" in state["error"]
    assert state["stage"] == "save"


def test_finalize_save_failure_records_error_and_stage():
    from src.workers.tasks import ingestion as ingestion_mod

    store = {}

    def fake_get(key, brain_id="default"):
        return store.get((key, brain_id))

    def fake_set(key, value, brain_id="default", expires_in=None):
        store[(key, brain_id)] = value
        return True

    with patch.object(ingestion_mod, "cache_adapter") as cache_adapter, patch.object(
        ingestion_mod, "graph_adapter"
    ), patch.object(
        ingestion_mod,
        "_commit_successful_ingest",
        side_effect=RuntimeError("final save failed"),
    ), patch.object(
        ingestion_mod,
        "_payload_from_commit_snapshot",
        return_value={"brain_id": "b1"},
    ):
        cache_adapter.get.side_effect = fake_get
        cache_adapter.set.side_effect = fake_set
        ingestion_mod.set_ingestion_task_status("t-save", "b1", "persisting")
        with pytest.raises(RuntimeError, match="final save failed"):
            ingestion_mod.finalize_ingestion_task.run.__func__(
                type("Bound", (), {"request": MagicMock(id="child")})(),
                "t-save",
                "b1",
                "completed",
                None,
                None,
                None,
                None,
                {"brain_id": "b1"},
            )
    payload = json.loads(store[("task:t-save", "b1")])
    assert payload["status"] == "failed"
    assert payload["stage"] == "save"
    assert payload["error"]
    assert "RuntimeError" in payload["error"]
    assert "final save failed" in payload["error"]


def test_failed_status_without_error_gets_fallback():
    from src.workers.tasks import ingestion as ingestion_mod

    store = {}

    def fake_get(key, brain_id="default"):
        return store.get((key, brain_id))

    def fake_set(key, value, brain_id="default", expires_in=None):
        store[(key, brain_id)] = value
        return True

    with patch.object(ingestion_mod, "cache_adapter") as cache_adapter:
        cache_adapter.get.side_effect = fake_get
        cache_adapter.set.side_effect = fake_set
        ingestion_mod.set_ingestion_task_status("t-empty", "b1", "failed", stage="save")
    payload = json.loads(store[("task:t-empty", "b1")])
    assert payload["status"] == "failed"
    assert payload["error"] == "Ingestion failed"
    assert payload["stage"] == "save"
