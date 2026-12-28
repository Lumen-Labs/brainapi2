from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from celery.exceptions import Ignore

from src.core.saving import ingest_cancellation as cancellation

pytestmark = pytest.mark.usefixtures("memory_graph_touches")


@pytest.fixture
def run(monkeypatch):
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

    def _matches(row, query):
        for key, value in query.items():
            if key == "$or":
                if not any(_matches(row, item) for item in value):
                    return False
                continue
            actual = row.get(key)
            if isinstance(value, dict):
                if "$in" in value:
                    if actual not in value["$in"]:
                        return False
                elif "$ne" in value:
                    if actual == value["$ne"]:
                        return False
                else:
                    return False
            elif actual != value:
                return False
        return True

    def find(query):
        return [row.copy() for row in documents.values() if _matches(row, query)]

    monkeypatch.setenv("INGESTION_CANCELLATION_ENABLED", "1")
    monkeypatch.setattr(
        cancellation, "_runs",
        lambda brain_id: SimpleNamespace(find_one=find_one, update_one=update_one, find=find)
        if brain_id == "brain" else Mock(find_one=Mock(return_value=None), find=Mock(return_value=[])),
    )
    cancellation.register("brain", "root")
    return documents["root"]


def test_queued_cancellation_blocks_worker_and_is_idempotent(run):
    assert cancellation.request_cancellation("other", "root", "keep_saved") is None
    accepted = cancellation.request_cancellation("brain", "root", "keep_saved")
    assert accepted["status"] == "cancelled"
    assert cancellation.request_cancellation("brain", "root", "keep_saved") == accepted
    callback = Mock()
    worker = cancellation.tracked_worker(lambda: "brain")(callback)
    with pytest.raises(Ignore):
        worker(SimpleNamespace(request=SimpleNamespace(headers={"ingestion_root": "root"})))
    callback.assert_not_called()


def test_running_worker_settles_before_cancellation_finishes(run):
    @cancellation.tracked_worker(lambda: "brain")
    def worker(task):
        accepted = cancellation.request_cancellation("brain", "root", "keep_saved")
        assert accepted["status"] == "cancelling"
        cancellation.record_terminal("brain", "root", "completed")
        cancellation.checkpoint()

    with pytest.raises(Ignore):
        worker(SimpleNamespace(request=SimpleNamespace(headers={"ingestion_root": "root"})))
    assert run["status"] == "cancelled"
    assert not run["workers"]


def test_completion_wins_and_rollback_is_unavailable(run):
    with pytest.raises(cancellation.CancellationConflict):
        cancellation.request_cancellation("brain", "root", "rollback")
    assert run["status"] == "active"
    cancellation.record_terminal("brain", "root", "completed")
    with pytest.raises(cancellation.CancellationConflict):
        cancellation.request_cancellation("brain", "root", "keep_saved")


def test_expired_staging_claim_can_be_redispatched(run, monkeypatch):
    from src.core.saving import ingest_staging as staging

    now = 1000
    monkeypatch.setattr(staging, "time", lambda: now)
    staging.create_run("brain", "staged")
    unit = staging.register_unit("brain", "staged", "page:1", {"task": "page"})
    assert staging.register_unit("brain", "staged", "page:1", {}) == unit
    first = staging.claim_unit("brain", "staged", unit)
    assert staging.claim_unit("brain", "staged", unit) is None
    assert staging.pending_dispatches("brain", "staged") == []

    now += staging.CLAIM_SECONDS
    assert staging.pending_dispatches("brain", "staged") == [(unit, {"task": "page"})]
    second = staging.claim_unit("brain", "staged", unit)
    assert second and first != second
    assert not staging.renew_claim("brain", "staged", unit, first)
    assert not staging.complete_unit("brain", "staged", unit, first, "stale")
    assert staging.complete_unit("brain", "staged", unit, second, "current")


def test_staged_worker_can_renew_a_delayed_claim_before_takeover(run, monkeypatch):
    from src.core.saving import ingest_staging as staging

    now = 1000
    monkeypatch.setattr(staging, "time", lambda: now)
    staging.create_run("brain", "staged")
    unit = staging.register_unit("brain", "staged", "page:1", {"task": "page"})
    attempt = staging.claim_unit("brain", "staged", unit)

    now += staging.CLAIM_SECONDS + 1
    assert staging.pending_dispatches("brain", "staged")
    assert staging.renew_claim("brain", "staged", unit, attempt)
    assert not staging.pending_dispatches("brain", "staged")
    assert staging.claim_unit("brain", "staged", unit) is None
    assert staging.complete_unit("brain", "staged", unit, attempt, "result")


@pytest.mark.parametrize(("mode", "status"), [
    ("keep_saved", "publishing"), ("rollback", "discarding"),
])
def test_staged_cancellation_fences_late_completion(run, mode, status):
    from src.core.saving import ingest_staging as staging

    staging.create_run("brain", "staged")
    unit = staging.register_unit("brain", "staged", "page:1", {})
    claim = staging.claim_unit("brain", "staged", unit)
    assert staging.close_staging("brain", "staged")["status"] == "staging"
    assert staging.close_staging("brain", "staged", mode)["status"] == status
    assert not staging.complete_unit("brain", "staged", unit, claim, "late")
    assert staging.register_unit("brain", "staged", "page:2", {}) is None
    assert staging.pending_dispatches("brain", "staged") == []


def test_publication_waits_for_discovery_and_resumes_from_cursor(run):
    from src.core.saving import ingest_staging as staging

    staging.create_run("brain", "staged")
    for key in ("first", "second"):
        unit = staging.register_unit("brain", "staged", key, {})
        claim = staging.claim_unit("brain", "staged", unit)
        assert staging.complete_unit("brain", "staged", unit, claim, key)

    assert staging.close_staging("brain", "staged")["status"] == "staging"
    staging.seal_units("brain", "staged")
    assert staging.register_unit("brain", "staged", "late", {}) is None
    assert staging.close_staging("brain", "staged")["status"] == "publishing"
    assert staging.close_staging("brain", "staged", "rollback")["mode"] is None

    first = staging.next_publication_unit("brain", "staged")
    assert first["output_ref"] == "first"
    assert staging.next_publication_unit("brain", "staged") == first
    staging.advance_publication("brain", "staged", first["cursor"])
    staging.advance_publication("brain", "staged", first["cursor"])
    second = staging.next_publication_unit("brain", "staged")
    assert second["output_ref"] == "second"
    assert second["operation_id"] != first["operation_id"]
    staging.advance_publication("brain", "staged", second["cursor"])
    assert staging.next_publication_unit("brain", "staged") is None


@pytest.mark.parametrize("mode", ["keep_saved", "rollback"])
def test_staged_cancellation_reports_pending_until_finalized(run, mode):
    from src.core.saving import ingest_staging as staging

    staging.create_run("brain", "staged")
    accepted = cancellation.request_cancellation("brain", "staged", mode)
    assert cancellation.cancellation_status(accepted) == "cancelling"
    assert cancellation.request_cancellation("brain", "staged", mode) == accepted
    other_mode = "keep_saved" if mode == "rollback" else "rollback"
    with pytest.raises(cancellation.CancellationConflict):
        cancellation.request_cancellation("brain", "staged", other_mode)
    finish = staging.finish_discard if mode == "rollback" else staging.finish_publication
    finish("brain", "staged")
    assert cancellation.public_state("brain", "staged", {})["status"] == "cancelled"


def test_reconciler_retries_dispatch_and_discard(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate, ingest_recovery, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)

    staging.create_run("brain", "staged")
    unit = staging.register_unit("brain", "staged", "page:1", {"task": "page"})
    dispatch = Mock()
    publish = Mock()
    ingest_recovery.reconcile_run("brain", "staged", dispatch, publish)
    dispatch.assert_called_once_with("brain", "staged", unit, {"task": "page"})

    discard = Mock(side_effect=[RuntimeError("interrupted"), None])
    monkeypatch.setattr(ingest_recovery, "discard_outputs", discard)
    with gate.brain_access("brain"):
        cancellation.request_cancellation("brain", "staged", "rollback")
        with pytest.raises(gate.BrainPublicationBusy):
            ingest_recovery.reconcile_run("brain", "staged", dispatch, publish)
        discard.assert_not_called()

    with pytest.raises(RuntimeError, match="interrupted"):
        ingest_recovery.reconcile_run("brain", "staged", dispatch, publish)
    assert cancellation.public_state("brain", "staged", {})["status"] == "cancelling"

    ingest_recovery.reconcile_run("brain", "staged", dispatch, publish)
    assert cancellation.public_state("brain", "staged", {})["status"] == "cancelled"
    assert discard.call_count == 2
    assert dispatch.call_count == 1
    publish.assert_not_called()


def test_rollback_failure_is_terminal_and_reopens_access(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate, ingest_recovery, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    monkeypatch.setattr(ingest_recovery, "discard_outputs", Mock(side_effect=RuntimeError("cleanup failed")))

    staging.create_run("brain", "staged", message={"payload": {"text": "private"}})
    cancellation.request_cancellation("brain", "staged", "rollback")
    for _ in range(staging.MAX_ROLLBACK_FAILURES - 1):
        with pytest.raises(RuntimeError, match="cleanup failed"):
            ingest_recovery.reconcile_run("brain", "staged", Mock(), Mock())
        assert cancellation.public_state("brain", "staged", {})["status"] == "cancelling"

    ingest_recovery.reconcile_run("brain", "staged", Mock(), Mock())
    assert cancellation.public_state("brain", "staged", {})["status"] == "rollback_failed"
    assert cancellation.request_cancellation("brain", "staged", "rollback")["status"] == "rollback_failed"
    with gate.brain_access("brain"):
        pass


def test_publication_drains_existing_access_and_rejects_new_access(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate

    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    with gate.brain_access("brain"):
        with pytest.raises(gate.BrainPublicationBusy), gate.publication_gate("brain", "root"):
            pytest.fail("Publication must wait for existing access")
        with pytest.raises(gate.BrainPublicationBusy), gate.brain_access("brain"):
            pytest.fail("Access must be blocked during publication")
    assert gate.reserve_publication("brain", "root")
    assert not gate.reserve_publication("brain", "other")
    gate.release_publication("brain", "other")
    with pytest.raises(gate.BrainPublicationBusy), gate.brain_access("brain"):
        pytest.fail("Another run cannot release the gate")
    with gate.publication_gate("brain", "root"):
        pass
    with gate.brain_access("brain"):
        pass


def test_background_writer_retries_during_publication(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    process = Mock(return_value="completed")
    worker = gate.guard_worker(lambda brain: brain)(process)
    task = Mock()
    task.request.retries = 0
    task.retry.side_effect = RuntimeError("retry scheduled")

    with gate.publication_gate("brain", "root"):
        with pytest.raises(RuntimeError, match="retry scheduled"):
            worker(task, "brain")
        process.assert_not_called()

    assert worker(task, "brain") == "completed"
    task.retry.assert_called_once()


def test_discovery_registers_pages_atomically_and_seals_run(run):
    from src.core.saving import ingest_staging as staging

    staging.create_run("brain", "staged")
    discovery = staging.register_unit("brain", "staged", "discovery", {"kind": "url_discovery"})
    token = staging.claim_unit("brain", "staged", discovery)
    messages = [{"payload": {"text": "page one"}}, {"payload": {"text": "page two"}}]
    result = staging.complete_discovery("brain", "staged", discovery, token, messages)
    assert result["sealed"]
    pending = staging.pending_dispatches("brain", "staged")
    assert [message for _, message in pending] == messages
    assert discovery not in {unit for unit, _ in pending}
    cancellation.request_cancellation("brain", "staged", "rollback")
    assert staging.pending_dispatches("brain", "staged") == []


def test_dispatch_reservation_retries_after_window_without_blocking_worker(run, monkeypatch):
    from src.core.saving import ingest_staging as staging

    now = 1000
    monkeypatch.setattr(staging, "time", lambda: now)
    staging.create_run("brain", "staged")
    message = {"payload": {"text": "one"}}
    unit = staging.register_unit("brain", "staged", "source", message)
    assert staging.reserve_dispatch("brain", "staged", unit) == message
    assert staging.reserve_dispatch("brain", "staged", unit) is None
    assert staging.pending_dispatches("brain", "staged") == []
    now += staging.DISPATCH_RETRY_SECONDS
    assert staging.pending_dispatches("brain", "staged") == [(unit, message)]
    assert staging.reserve_dispatch("brain", "staged", unit) == message
    assert staging.claim_unit("brain", "staged", unit)
    now += staging.DISPATCH_RETRY_SECONDS
    assert staging.reserve_dispatch("brain", "staged", unit) is None


@pytest.mark.parametrize("discovery", [False, True])
def test_staged_submission_survives_initial_dispatch_failure(run, monkeypatch, discovery):
    from celery.exceptions import OperationalError

    from src.core.saving import ingest_staging, ingest_worker
    from src.services.api.routes.ingest import _submit_staged

    now = 1000
    monkeypatch.setattr(ingest_staging, "time", lambda: now)

    def unavailable(brain_id, root_id, unit_id):
        assert ingest_staging.reserve_dispatch(brain_id, root_id, unit_id)["payload"] == {"text": "one"}
        raise OperationalError("broker unavailable")

    monkeypatch.setattr(ingest_worker, "dispatch_staged_source", unavailable)
    _submit_staged("brain", "staged", {"text": "one"}, None, discovery=discovery)

    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["sealed"] is not discovery
    now += ingest_staging.DISPATCH_RETRY_SECONDS
    [(unit_id, message)] = ingest_staging.pending_dispatches("brain", "staged")
    assert ingest_staging.reserve_dispatch("brain", "staged", unit_id) == message


def test_staged_unit_stops_retrying_after_failure_budget(run, monkeypatch):
    from src.core.saving import ingest_staging as staging

    now = 1000
    monkeypatch.setattr(staging, "time", lambda: now)
    staging.create_run("brain", "staged")
    unit = staging.register_unit("brain", "staged", "source", {"payload": {}})
    for _ in range(staging.MAX_UNIT_FAILURES):
        token = staging.claim_unit("brain", "staged", unit)
        assert token
        staging.record_unit_failure("brain", "staged", unit, token)
        assert staging.pending_dispatches("brain", "staged") == []
        now += staging.DISPATCH_RETRY_SECONDS

    assert staging.claim_unit("brain", "staged", unit) is None
    discarded = staging.finish_discard("brain", "staged")
    assert discarded["status"] == "failed"
    assert discarded["units"][unit]["state"] == "failed"
    stored = cancellation.load_run("brain", "staged")
    assert stored["units"][unit]["state"] == "failed"
    assert cancellation.public_state("brain", "staged", {})["status"] == "failed"


def test_remote_ocr_callback_cannot_revive_cancelled_run(run):
    from src.core.saving import ingest_staging as staging

    staging.create_run("brain", "ocr", callback_deadline=1000)
    assert staging.is_remote_ocr_run("brain", "ocr")
    cancellation.request_cancellation("brain", "ocr", "rollback")
    assert staging.register_unit("brain", "ocr", "source", {"payload": {}}, seal=True) is None
    assert staging.pending_dispatches("brain", "ocr") == []


def test_batch_has_one_cancellation_cutoff_for_every_unit(run):
    from src.core.saving import ingest_staging as staging

    staging.create_batch_run("brain", "batch", [{"payload": {}}, {"payload": {}}])
    [(first, _), (second, _)] = staging.pending_dispatches("brain", "batch")
    claim = staging.claim_unit("brain", "batch", first)
    assert staging.complete_unit("brain", "batch", first, claim, "first-output")
    assert staging.close_staging("brain", "batch")["status"] == "staging"
    cancellation.request_cancellation("brain", "batch", "keep_saved")
    assert staging.claim_unit("brain", "batch", second) is None
    assert staging.next_publication_unit("brain", "batch")["output_ref"] == "first-output"


def test_ocr_callback_registers_work_and_rejects_late_payload(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.saving import ingest_staging, ingest_worker
    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    ingest_staging.create_run("brain", "ocr", callback_deadline=10**12)
    dispatch = Mock()
    set_status = Mock()
    monkeypatch.setattr(ingest_worker, "dispatch_staged_source", dispatch)
    monkeypatch.setattr(ingest, "set_ingestion_task_status", set_status)

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    api = TestClient(app)
    payload = {"data": {"data_type": "text", "text_data": "Extracted document"}}
    headers = {"Task-Identifier": "ocr"}

    accepted = api.post("/ingest/", json=payload, headers=headers)
    assert accepted.status_code == 202
    assert accepted.json()["task_id"] == "ocr"
    [(unit, message)] = ingest_staging.pending_dispatches("brain", "ocr")
    assert message["payload"]["data"]["text_data"] == "Extracted document"
    dispatch.assert_called_once_with("brain", "ocr", unit)
    stored = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert not stored.get("sealed")
    assert stored["ocr_pages_accepted"] == 1

    second_page = api.post(
        "/ingest/",
        json={"data": {"data_type": "text", "text_data": "Page two"}},
        headers=headers,
    )
    assert second_page.status_code == 202
    assert dispatch.call_count == 2
    units = cancellation._runs("brain").find_one({"_id": "ocr"})["units"]
    assert set(units) == {
        ingest_staging.ocr_unit_id("ocr", 0),
        ingest_staging.ocr_unit_id("ocr", 1),
    }

    blank_page = api.post(
        "/ingest/",
        json={
            "status": "failed",
            "error": "Ingestion produced no text",
            "brain_id": "brain",
        },
        headers=headers,
    )
    assert blank_page.status_code == 202
    assert dispatch.call_count == 2
    after_blank = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert after_blank["status"] == "staging"
    assert after_blank["ocr_pages_failed"] == 1
    assert after_blank["ocr_pages_accepted"] == 2

    cancellation.request_cancellation("brain", "ocr", "rollback")
    late = api.post("/ingest/", json=payload, headers=headers)
    assert late.status_code == 409
    assert dispatch.call_count == 2
    set_status.assert_not_called()


def test_reconcile_expires_remote_ocr_and_fails_cached_status(run, monkeypatch):
    from src.core.saving import ingest_recovery, ingest_staging as staging

    monkeypatch.setattr(staging, "time", lambda: 2000)
    marked = {}

    def fake_mark(brain_id, task_id, error):
        marked["payload"] = {
            "status": "failed",
            "stage": "failed",
            "error": error,
            "task_id": task_id,
        }
        return marked["payload"]

    monkeypatch.setattr(staging, "_mark_remote_ocr_failed", fake_mark)
    staging.create_run("brain", "ocr", callback_deadline=1000)
    ingest_recovery.reconcile_run("brain", "ocr", Mock(), Mock())
    stored = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert stored["status"] == "failed"
    assert stored["error"] == staging.REMOTE_OCR_TIMEOUT_ERROR
    assert cancellation.public_state("brain", "ocr", {"status": "queued"})["status"] == "failed"
    assert marked["payload"]["status"] == "failed"
    assert marked["payload"]["error"] == staging.REMOTE_OCR_TIMEOUT_ERROR


def test_expired_upload_cleanup_failure_is_terminal_and_reopens_access(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate, ingest_recovery, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    monkeypatch.setattr(staging, "time", lambda: 2000)
    monkeypatch.setattr(ingest_recovery, "discard_outputs", Mock(side_effect=RuntimeError("cleanup failed")))

    staging.create_run("brain", "expired", upload_deadline=1000)

    for _ in range(staging.MAX_SETTLEMENT_FAILURES - 1):
        with pytest.raises(RuntimeError, match="cleanup failed"):
            ingest_recovery.reconcile_run("brain", "expired", Mock(), Mock())
        assert cancellation.public_state("brain", "expired", {})["status"] == "processing"

    ingest_recovery.reconcile_run("brain", "expired", Mock(), Mock())
    stored = cancellation._runs("brain").find_one({"_id": "expired"})
    assert stored["status"] == "failed"
    assert stored["pending_cleanup"] is True
    assert cancellation.public_state("brain", "expired", {})["status"] == "failed"
    with gate.brain_access("brain"):
        pass


def test_publication_replay_failure_is_terminal_and_reopens_access(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate, ingest_recovery, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)

    staging.create_run("brain", "staged")
    unit = staging.register_unit("brain", "staged", "source", {"payload": {}})
    claim = staging.claim_unit("brain", "staged", unit)
    assert staging.complete_unit("brain", "staged", unit, claim, "output")
    staging.seal_units("brain", "staged")
    assert staging.close_staging("brain", "staged")["status"] == "publishing"

    def publish(brain, root):
        with gate.publication_gate(brain, root):
            raise RuntimeError("replay failed")

    for _ in range(staging.MAX_SETTLEMENT_FAILURES - 1):
        with pytest.raises(RuntimeError, match="replay failed"):
            ingest_recovery.reconcile_run("brain", "staged", Mock(), publish)
        assert cancellation.public_state("brain", "staged", {})["status"] == "processing"

    ingest_recovery.reconcile_run("brain", "staged", Mock(), publish)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "failed"
    assert stored["pending_cleanup"] is True
    assert cancellation.public_state("brain", "staged", {})["status"] == "failed"
    with gate.brain_access("brain"):
        pass


class _MemoryCollection:
    def __init__(self, documents):
        self.documents = documents

    def update_one(self, query, update, upsert=False):
        identity = query["_id"]
        if upsert and identity not in self.documents:
            self.documents[identity] = {"_id": identity, **update.get("$setOnInsert", {})}
        return SimpleNamespace(modified_count=0)

    def find_one(self, query):
        return self.documents.get(query["_id"])

    def delete_one(self, query):
        self.documents.pop(query["_id"], None)
        return SimpleNamespace(deleted_count=1)


class _MemoryOutputs:
    def __init__(self):
        self.documents = {}

    def update_one(self, query, update, upsert=False):
        identity = query["_id"]
        if upsert and identity not in self.documents:
            self.documents[identity] = {"_id": identity, **update.get("$setOnInsert", {})}
        return SimpleNamespace(modified_count=0)

    def find_one(self, query):
        row = self.documents.get(query["_id"])
        if row is None:
            return None
        if any(row.get(key) != value for key, value in query.items()):
            return None
        return row

    def delete_many(self, query):
        kept = {
            key: row for key, row in self.documents.items()
            if any(row.get(field) != value for field, value in query.items())
        }
        deleted = len(self.documents) - len(kept)
        self.documents = kept
        return SimpleNamespace(deleted_count=deleted)


def _memory_data_client():
    collections = {}

    class DataClient:
        def get_collection(self, name, database):
            assert database == "brain"
            collections.setdefault(name, {})
            return _MemoryCollection(collections[name])

    return DataClient(), collections


def _complete_publishing_run(staging, root, refs):
    staging.create_run("brain", root)
    for index, ref in enumerate(refs):
        unit = staging.register_unit("brain", root, f"unit-{index}", {"payload": {}})
        claim = staging.claim_unit("brain", root, unit)
        assert staging.complete_unit("brain", root, unit, claim, ref)
    staging.seal_units("brain", root)
    assert staging.close_staging("brain", root)["status"] == "publishing"


def test_publish_budget_exhaustion_rolls_back_applied_units(run, monkeypatch, tmp_path):
    from src.constants.data import TextChunk
    from src.core.saving import ingest_access_gate as gate, ingest_publication, ingest_recovery, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)

    data, collections = _memory_data_client()
    applied = TextChunk(id="applied", text="live from unit 0")
    failed = TextChunk(id="failed", text="never committed")
    outputs = {
        "first": [{"adapter": "data", "method": "save_text_chunk", "args": {"text_chunk": applied.model_dump(mode="json")}}],
        "second": [{"adapter": "data", "method": "save_text_chunk", "args": {"text_chunk": failed.model_dump(mode="json")}}],
    }
    monkeypatch.setattr(ingest_publication, "load_output", lambda brain, root, ref: outputs[ref])
    real_replay = ingest_publication.replay_data_operation

    def replay(client, brain, operation):
        if operation["args"]["text_chunk"]["id"] == "failed":
            raise RuntimeError("replay failed")
        return real_replay(client, brain, operation)

    monkeypatch.setattr(ingest_publication, "replay_data_operation", replay)
    _complete_publishing_run(staging, "staged", ["first", "second"])

    def publish(brain, root):
        ingest_publication.publish_staged_run(brain, root, gate.publication_gate, data, Mock(), None)

    def rollback(brain, root):
        held = cancellation._runs("brain").find_one({"_id": "publication"})
        assert held and held.get("publication") == root
        ingest_publication.rollback_published_run(brain, root, data, Mock(), None)

    for _ in range(staging.MAX_SETTLEMENT_FAILURES - 1):
        with pytest.raises(RuntimeError, match="replay failed"):
            ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
        assert cancellation.public_state("brain", "staged", {})["status"] == "processing"
        assert "applied" in collections["text_chunks"]
        assert "failed" not in collections["text_chunks"]

    ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "failed"
    assert stored["pending_cleanup"] is True
    assert cancellation.public_state("brain", "staged", {})["status"] == "failed"
    assert stored["publication_cursor"] == 1
    assert "applied" not in collections["text_chunks"]
    assert "failed" not in collections["text_chunks"]
    with gate.brain_access("brain"):
        pass


def test_publish_rollback_failure_keeps_staged_data(run, monkeypatch, tmp_path):
    from src.constants.data import TextChunk
    from src.core.saving import (
        ingest_access_gate as gate,
        ingest_publication,
        ingest_recovery,
        ingest_runtime,
        ingest_staged_input,
        ingest_staged_output,
        ingest_staging as staging,
    )

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)

    data, collections = _memory_data_client()
    applied = TextChunk(id="applied", text="live from unit 0")
    first_ops = [{"adapter": "data", "method": "save_text_chunk", "args": {"text_chunk": applied.model_dump(mode="json")}}]
    second_ops = [{"adapter": "data", "method": "save_text_chunk", "args": {"text_chunk": TextChunk(id="failed", text="no").model_dump(mode="json")}}]
    outputs = _MemoryOutputs()
    outputs.update_one({"_id": "first"}, {"$setOnInsert": {"import_id": "staged", "operations": first_ops}}, upsert=True)
    outputs.update_one({"_id": "second"}, {"$setOnInsert": {"import_id": "staged", "operations": second_ops}}, upsert=True)
    monkeypatch.setattr(ingest_staged_output, "collection", lambda brain, name: outputs)
    monkeypatch.setattr(ingest_staged_input, "discard_inputs", lambda *args: None)
    real_replay = ingest_publication.replay_data_operation

    def replay(client, brain, operation):
        if operation["args"]["text_chunk"]["id"] == "failed":
            raise RuntimeError("replay failed")
        return real_replay(client, brain, operation)

    monkeypatch.setattr(ingest_publication, "replay_data_operation", replay)
    _complete_publishing_run(staging, "staged", ["first", "second"])

    def publish(brain, root):
        ingest_publication.publish_staged_run(brain, root, gate.publication_gate, data, Mock(), None)

    def rollback(brain, root):
        raise RuntimeError("undo failed")

    for _ in range(staging.MAX_SETTLEMENT_FAILURES - 1):
        with pytest.raises(RuntimeError, match="replay failed"):
            ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
        assert cancellation.public_state("brain", "staged", {})["status"] == "processing"

    with pytest.raises(RuntimeError, match="undo failed"):
        ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "publish_partial"
    assert stored.get("pending_cleanup") is not True
    assert cancellation.public_state("brain", "staged", {})["status"] == "publish_partial"
    assert "applied" in collections["text_chunks"]
    assert all(unit.get("output_ref") for unit in stored["units"].values())

    for _ in range(staging.MAX_SETTLEMENT_FAILURES - 2):
        with pytest.raises(RuntimeError, match="undo failed"):
            ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
        assert cancellation.public_state("brain", "staged", {})["status"] == "publish_partial"

    ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "rollback_failed"
    assert stored["pending_cleanup"] is False
    assert cancellation.public_state("brain", "staged", {})["status"] == "rollback_failed"
    assert stored["publication_cursor"] == 1
    assert all(unit.get("output_ref") for unit in stored["units"].values())
    assert "applied" in collections["text_chunks"]
    ingest_runtime.recover_brain("brain", data, Mock(), Mock())
    assert ingest_publication.load_output("brain", "staged", "first") == first_ops
    assert outputs.find_one({"_id": "first", "import_id": "staged"})["operations"] == first_ops
    with gate.brain_access("brain"):
        pass


def test_deterministic_conflict_rolls_back_partial_unit_and_keeps_existing_record(run, monkeypatch, tmp_path):
    from src.constants.data import TextChunk
    from src.core.saving import ingest_access_gate as gate, ingest_publication, ingest_recovery, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)

    data, collections = _memory_data_client()
    applied = TextChunk(id="applied", text="from first unit")
    partial = TextChunk(id="partial", text="from failing unit")
    conflict = TextChunk(id="conflict", text="staged replacement")
    collections["text_chunks"] = {
        "conflict": {"_id": "conflict", **conflict.model_dump(mode="json"), "text": "already present"},
    }
    outputs = {
        "first": [{"adapter": "data", "method": "save_text_chunk", "args": {"text_chunk": applied.model_dump(mode="json")}}],
        "second": [
            {"adapter": "data", "method": "save_text_chunk", "args": {"text_chunk": partial.model_dump(mode="json")}},
            {"adapter": "data", "method": "save_text_chunk", "args": {"text_chunk": conflict.model_dump(mode="json")}},
        ],
    }
    monkeypatch.setattr(ingest_publication, "load_output", lambda brain, root, ref: outputs[ref])
    _complete_publishing_run(staging, "staged", ["first", "second"])

    def publish(brain, root):
        ingest_publication.publish_staged_run(brain, root, gate.publication_gate, data, Mock(), None)

    def rollback(brain, root):
        ingest_publication.rollback_published_run(brain, root, data, Mock(), None)

    with pytest.raises(ValueError, match="Staged data conflicts with an existing record"):
        ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
    assert "applied" in collections["text_chunks"]
    assert "partial" in collections["text_chunks"]
    assert collections["text_chunks"]["conflict"]["text"] == "already present"

    for _ in range(staging.MAX_SETTLEMENT_FAILURES - 2):
        with pytest.raises(ValueError, match="Staged data conflicts with an existing record"):
            ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)

    ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "failed"
    assert stored["pending_cleanup"] is True
    assert cancellation.public_state("brain", "staged", {})["status"] == "failed"
    assert "applied" not in collections["text_chunks"]
    assert "partial" not in collections["text_chunks"]
    assert collections["text_chunks"]["conflict"]["text"] == "already present"


def test_recover_brain_cleans_only_pending_cleanup_rows(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate, ingest_recovery, ingest_runtime, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    discard = Mock()
    monkeypatch.setattr(ingest_recovery, "discard_outputs", discard)

    staging.create_run("brain", "kept")
    cancellation._runs("brain").update_one(
        {"_id": "kept"},
        {"$set": {"status": "rollback_failed", "pending_cleanup": False}},
    )
    staging.create_run("brain", "dirty")
    cancellation._runs("brain").update_one(
        {"_id": "dirty"},
        {"$set": {"status": "failed", "pending_cleanup": True}},
    )

    ingest_runtime.recover_brain("brain", Mock(), Mock(), Mock())
    discard.assert_called_once_with("brain", "dirty")
    assert cancellation._runs("brain").find_one({"_id": "dirty"})["pending_cleanup"] is False
    assert cancellation._runs("brain").find_one({"_id": "kept"})["pending_cleanup"] is False
    ingest_runtime.recover_brain("brain", Mock(), Mock(), Mock())
    assert discard.call_count == 1


def test_rollback_failed_cleanup_is_retryable_and_idempotent(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate, ingest_recovery, ingest_runtime, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)

    staging.create_run("brain", "staged", message={"payload": {"text": "private"}})
    cancellation.request_cancellation("brain", "staged", "rollback")
    monkeypatch.setattr(ingest_recovery, "discard_outputs", Mock(side_effect=RuntimeError("cleanup failed")))
    for _ in range(staging.MAX_SETTLEMENT_FAILURES - 1):
        with pytest.raises(RuntimeError, match="cleanup failed"):
            ingest_recovery.reconcile_run("brain", "staged", Mock(), Mock())
    ingest_recovery.reconcile_run("brain", "staged", Mock(), Mock())
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "rollback_failed"
    assert stored["pending_cleanup"] is True

    attempts = []

    def discard(brain, root):
        attempts.append(root)
        if len(attempts) == 1:
            raise RuntimeError("still held")

    monkeypatch.setattr(ingest_recovery, "discard_outputs", discard)
    ingest_runtime.recover_brain("brain", Mock(), Mock(), Mock())
    assert attempts == ["staged"]
    assert cancellation._runs("brain").find_one({"_id": "staged"})["pending_cleanup"] is True
    ingest_runtime.recover_brain("brain", Mock(), Mock(), Mock())
    assert attempts == ["staged", "staged"]
    assert cancellation._runs("brain").find_one({"_id": "staged"})["pending_cleanup"] is False
    ingest_runtime.recover_brain("brain", Mock(), Mock(), Mock())
    assert attempts == ["staged", "staged"]


def test_publisher_does_not_discard_outputs_after_status_changes(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate, ingest_publication, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    discard = Mock()
    monkeypatch.setattr(ingest_publication, "discard_outputs", discard)
    _complete_publishing_run(staging, "staged", ["first"])
    cancellation._runs("brain").update_one(
        {"_id": "staged"},
        {"$set": {"status": "publish_partial", "publication_cursor": 1}},
    )
    ingest_publication.publish_staged_run("brain", "staged", gate.publication_gate, Mock(), Mock(), None)
    discard.assert_not_called()
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "publish_partial"


def test_successful_publish_keeps_live_data_if_output_cleanup_fails(run, monkeypatch, tmp_path):
    from src.constants.data import TextChunk
    from src.core.saving import ingest_access_gate as gate, ingest_publication, ingest_recovery, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    data, collections = _memory_data_client()
    applied = TextChunk(id="applied", text="live")
    monkeypatch.setattr(
        ingest_publication, "load_output",
        lambda brain, root, ref: [{"adapter": "data", "method": "save_text_chunk", "args": {"text_chunk": applied.model_dump(mode="json")}}],
    )
    monkeypatch.setattr(ingest_publication, "discard_outputs", Mock(side_effect=RuntimeError("cleanup failed")))
    _complete_publishing_run(staging, "staged", ["first"])
    rollback = Mock()

    def publish(brain, root):
        ingest_publication.publish_staged_run(brain, root, gate.publication_gate, data, Mock(), None)

    with pytest.raises(RuntimeError, match="cleanup failed"):
        ingest_recovery.reconcile_run("brain", "staged", Mock(), publish, rollback)
    stored = cancellation._runs("brain").find_one({"_id": "staged"})
    assert stored["status"] == "completed"
    assert stored["pending_cleanup"] is True
    assert "applied" in collections["text_chunks"]
    rollback.assert_not_called()


def test_rollback_data_raises_without_inverse():
    from src.constants.data import TextChunk
    from src.core.saving.ingest_publication import rollback_data_operation

    with pytest.raises(ValueError, match="collection or SQL"):
        rollback_data_operation(SimpleNamespace(), "brain", {
            "method": "save_text_chunk",
            "args": {"text_chunk": TextChunk(id="x", text="t").model_dump(mode="json")},
        })


def test_rollback_data_deletes_matching_postgres_row():
    from src.constants.data import TextChunk
    from src.core.saving.ingest_publication import rollback_data_operation

    chunk = TextChunk(id="applied", text="live")
    rows = {"applied": chunk.model_dump(mode="json")}

    class Cursor:
        def __init__(self, conn):
            self.conn = conn
            self.row = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            if sql.strip().startswith("SELECT"):
                self.row = self.conn.rows.get(params[0])
            elif sql.strip().startswith("DELETE"):
                self.conn.rows.pop(params[0], None)

        def fetchone(self):
            return None if self.row is None else (self.row,)

    class Conn:
        def __init__(self, documents):
            self.rows = documents

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return Cursor(self)

        def commit(self):
            return None

    class Client:
        def _brain_connection(self, brain_id):
            assert brain_id == "brain"
            return Conn(rows)

    rollback_data_operation(Client(), "brain", {
        "method": "save_text_chunk",
        "args": {"text_chunk": chunk.model_dump(mode="json")},
    })
    assert "applied" not in rows
    rows["conflict"] = {**chunk.model_dump(mode="json"), "id": "conflict", "text": "already present"}
    rollback_data_operation(Client(), "brain", {
        "method": "save_text_chunk",
        "args": {"text_chunk": {**chunk.model_dump(mode="json"), "id": "conflict"}},
    })
    assert rows["conflict"]["text"] == "already present"


class _CreatedGraphClient:
    def __init__(self):
        self.remove_nodes = Mock()
        self.remove_relationships = Mock()
        self.update_properties = Mock()

    def list_incident_relationship_uuids(self, uuids, brain_id):
        return {uuid: [] for uuid in uuids}


def test_rollback_graph_uses_public_remove_methods():
    from src.core.saving.ingest_publication import rollback_graph_operation

    client = _CreatedGraphClient()
    rollback_graph_operation(client, "brain", {
        "method": "add_nodes",
        "args": {"nodes": [{"uuid": "n1", "name": "A"}]},
        "touches": [{"kind": "node", "uuid": "n1", "created": True, "prior": None, "changed": ["name"]}],
    })
    client.remove_nodes.assert_called_once_with(["n1"], "brain")
    rollback_graph_operation(client, "brain", {
        "method": "add_relationship",
        "args": {
            "subject": {"uuid": "n1"},
            "predicate": {"uuid": "r1", "name": "rel"},
            "to_object": {"uuid": "n2"},
        },
        "touches": [{"kind": "edge", "uuid": "r1", "created": True, "prior": None, "changed": []}],
    })
    client.remove_relationships.assert_called_once_with(
        [({"uuid": "n1"}, {"uuid": "r1", "name": "rel"}, {"uuid": "n2"})],
        "brain",
    )


def test_rollback_graph_raises_when_undo_is_unavailable():
    from src.core.saving.ingest_publication import rollback_graph_operation

    with pytest.raises(ValueError, match="created/reused markers"):
        rollback_graph_operation(SimpleNamespace(), "brain", {
            "method": "add_nodes",
            "args": {"nodes": [{"uuid": "n1"}]},
        })
    with pytest.raises(ValueError, match="remove_nodes"):
        rollback_graph_operation(SimpleNamespace(), "brain", {
            "method": "add_nodes",
            "args": {"nodes": [{"uuid": "n1"}]},
            "touches": [{"kind": "node", "uuid": "n1", "created": True, "prior": None, "changed": []}],
        })
    with pytest.raises(ValueError, match="created/reused markers"):
        rollback_graph_operation(Mock(), "brain", {
            "method": "update_properties",
            "args": {"uuid": "n1", "updating": "node", "new_properties": {}, "properties_to_remove": []},
        })
    with pytest.raises(ValueError, match="created/reused markers"):
        rollback_graph_operation(Mock(), "brain", {
            "method": "deprecate_relationship",
            "args": {"subject": {}, "predicate": {}, "to_object": {}},
        })


def test_recover_brain_continues_when_cleanup_index_fails(run, monkeypatch, tmp_path):
    from src.core.saving import ingest_access_gate as gate, ingest_recovery, ingest_runtime, ingest_staging as staging

    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(gate, "_gates", cancellation._runs)
    discard = Mock()
    monkeypatch.setattr(ingest_recovery, "discard_outputs", discard)
    inner = cancellation._runs

    def runs(brain_id):
        store = inner(brain_id)
        store.create_index = Mock(side_effect=RuntimeError("not authorized"))
        return store

    monkeypatch.setattr(cancellation, "_runs", runs)
    staging.create_run("brain", "dirty")
    cancellation._runs("brain").update_one(
        {"_id": "dirty"},
        {"$set": {"status": "failed", "pending_cleanup": True}},
    )
    ingest_runtime.recover_brain("brain", Mock(), Mock(), Mock())
    discard.assert_called_once_with("brain", "dirty")


def test_register_ocr_callback_rejects_expired_deadline_and_duplicates(run):
    from src.core.saving import ingest_staging as staging

    staging.create_run("brain", "ocr", callback_deadline=1)
    assert staging.register_ocr_callback("brain", "ocr", {"payload": {}}) is None
    stored = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert stored["status"] == "staging"
    assert stored["units"] == {}

    staging.create_run("brain", "live", callback_deadline=10**12)
    first = staging.register_ocr_callback("brain", "live", {"payload": {"n": 1}})
    second = staging.register_ocr_callback("brain", "live", {"payload": {"n": 2}})
    assert first == (staging.ocr_unit_id("live", 0), True)
    assert second == (staging.ocr_unit_id("live", 1), True)
    stored = cancellation._runs("brain").find_one({"_id": "live"})
    assert not stored.get("sealed")
    assert stored["ocr_pages_accepted"] == 2
    extra = staging.register_unit("brain", "live", "source", {"payload": {"n": 3}}, seal=True)
    assert extra
    assert extra not in {first[0], second[0]}


def test_ocr_callback_after_deadline_is_rejected(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.saving import ingest_staging, ingest_worker
    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    ingest_staging.create_run("brain", "ocr", callback_deadline=1)
    dispatch = Mock()
    monkeypatch.setattr(ingest_worker, "dispatch_staged_source", dispatch)
    monkeypatch.setattr(ingest, "set_ingestion_task_status", Mock())

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    late = TestClient(app).post(
        "/ingest/",
        json={"data": {"data_type": "text", "text_data": "too late"}},
        headers={"Task-Identifier": "ocr"},
    )
    assert late.status_code == 409
    dispatch.assert_not_called()
    assert cancellation._runs("brain").find_one({"_id": "ocr"})["status"] == "failed"

    ingest_staging.create_run("brain", "late-reg", callback_deadline=1)
    monkeypatch.setattr(ingest_staging, "expire_remote_ocr", lambda *args, **kwargs: None)
    skipped_expire = TestClient(app).post(
        "/ingest/",
        json={"data": {"data_type": "text", "text_data": "too late"}},
        headers={"Task-Identifier": "late-reg"},
    )
    assert skipped_expire.status_code == 409
    dispatch.assert_not_called()
    leftover = cancellation._runs("brain").find_one({"_id": "late-reg"})
    assert leftover["status"] == "staging"
    assert leftover["units"] == {}


def test_file_level_ocr_failure_fails_when_no_pages_accepted(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.saving import ingest_staging, ingest_worker
    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    ingest_staging.create_run("brain", "ocr", callback_deadline=10**12)
    dispatch = Mock()
    monkeypatch.setattr(ingest_worker, "dispatch_staged_source", dispatch)
    monkeypatch.setattr(ingest, "set_ingestion_task_status", Mock())

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    failed = TestClient(app).post(
        "/ingest/",
        json={
            "status": "failed",
            "error": "Unsupported file format: File format not allowed: note.txt",
            "brain_id": "brain",
        },
        headers={"Task-Identifier": "ocr"},
    )
    assert failed.status_code == 202
    dispatch.assert_not_called()
    stored = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert stored["status"] == "failed"
    assert "Unsupported file format" in stored["error"]


def test_timeout_failure_after_success_does_not_flip_run(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.saving import ingest_staging, ingest_worker
    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    ingest_staging.create_run("brain", "ocr", callback_deadline=10**12)
    dispatch = Mock()
    monkeypatch.setattr(ingest_worker, "dispatch_staged_source", dispatch)
    monkeypatch.setattr(ingest, "set_ingestion_task_status", Mock())

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    api = TestClient(app)
    headers = {"Task-Identifier": "ocr"}
    accepted = api.post(
        "/ingest/",
        json={"data": {"data_type": "text", "text_data": "page one"}},
        headers=headers,
    )
    assert accepted.status_code == 202
    followup = api.post(
        "/ingest/",
        json={
            "status": "failed",
            "error": "Success callback failed: HTTPConnectionPool timed out",
            "brain_id": "brain",
        },
        headers=headers,
    )
    assert followup.status_code == 202
    stored = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert stored["status"] == "staging"
    assert stored["ocr_pages_accepted"] == 1
    assert dispatch.call_count == 1
    rejected = api.post(
        "/ingest/",
        json={
            "status": "failed",
            "error": "Success callback rejected: HTTP 503",
            "brain_id": "brain",
        },
        headers=headers,
    )
    assert rejected.status_code == 202
    stored = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert stored["status"] == "staging"
    assert stored["ocr_pages_failed"] == 2


def test_expire_seals_accepted_ocr_pages_instead_of_failing(run, monkeypatch):
    from src.core.saving import ingest_staging as staging

    now = {"value": 500}
    monkeypatch.setattr(staging, "time", lambda: now["value"])
    staging.create_run("brain", "ocr", callback_deadline=1000)
    registered = staging.register_ocr_callback("brain", "ocr", {"payload": {"n": 1}})
    unit_id = staging.ocr_unit_id("ocr", 0)
    assert registered == (unit_id, True)
    now["value"] = 2000
    expired = staging.expire_remote_ocr("brain", "ocr")
    assert expired["status"] == "staging"
    assert expired["sealed"] is True
    assert expired["units"][unit_id]["message"]["payload"]["n"] == 1
    cached = staging.fail_expired_remote_ocr(
        "brain",
        "ocr",
        {"status": "queued", "remote_ocr_deadline": 10, "ocr_pages_accepted": True},
    )
    assert cached["status"] == "queued"


def test_failed_callback_without_ocr_run_requires_data(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    response = TestClient(app).post(
        "/ingest/",
        json={"status": "failed", "error": "nope", "brain_id": "brain"},
    )
    assert response.status_code == 422


def test_staged_upload_max_bytes_falls_back_on_invalid_values(run, monkeypatch, caplog):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.delenv("STAGED_UPLOAD_MAX_BYTES", raising=False)
    assert ingest.staged_upload_max_bytes() == ingest.DEFAULT_STAGED_UPLOAD_MAX_BYTES
    for raw in ("abc", "12.5", "0", "-1"):
        monkeypatch.setenv("STAGED_UPLOAD_MAX_BYTES", raw)
        assert ingest.staged_upload_max_bytes() == ingest.DEFAULT_STAGED_UPLOAD_MAX_BYTES
    assert "STAGED_UPLOAD_MAX_BYTES" in caplog.text
    monkeypatch.setenv("STAGED_UPLOAD_MAX_BYTES", "4096")
    assert ingest.staged_upload_max_bytes() == 4096

    monkeypatch.setenv("STAGED_UPLOAD_MAX_BYTES", "not-an-int")
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setenv("STAGED_ENRICHMENT_ENABLED", "1")
    monkeypatch.setattr(ingest.config, "ocr_mode", "docling")
    monkeypatch.setattr(ingest, "set_ingestion_task_status", Mock())
    monkeypatch.setattr("src.core.saving.ingest_staged_input.save_file", lambda *args, **kwargs: 1)
    monkeypatch.setattr("src.core.saving.ingest_worker.dispatch_staged_source", Mock())
    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    accepted = TestClient(app).post("/ingest/file", files={"file": ("ok.txt", b"hello")})
    assert accepted.status_code == 202


def test_staged_file_upload_rejects_oversize_and_ignores_limit_when_disabled(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.setenv("STAGED_UPLOAD_MAX_BYTES", "10")
    monkeypatch.setattr(ingest.config, "ocr_mode", "docling")
    monkeypatch.setattr(ingest, "set_ingestion_task_status", Mock())
    monkeypatch.setattr("src.core.saving.ingest_staged_input.save_file", lambda *args, **kwargs: 1)
    dispatch = Mock()
    queued = Mock()
    monkeypatch.setattr("src.core.saving.ingest_worker.dispatch_staged_source", dispatch)
    monkeypatch.setattr(ingest.ingest_file_task, "apply_async", queued)
    assert ingest.staged_upload_max_bytes() == 10
    monkeypatch.delenv("STAGED_UPLOAD_MAX_BYTES")
    assert ingest.staged_upload_max_bytes() == ingest.DEFAULT_STAGED_UPLOAD_MAX_BYTES
    monkeypatch.setenv("STAGED_UPLOAD_MAX_BYTES", "10")

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    api = TestClient(app)

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setenv("STAGED_ENRICHMENT_ENABLED", "1")
    oversized = api.post("/ingest/file", files={"file": ("big.txt", b"01234567890")})
    assert oversized.status_code == 413
    dispatch.assert_not_called()

    accepted = api.post("/ingest/file", files={"file": ("ok.txt", b"0123456789")})
    assert accepted.status_code == 202
    dispatch.assert_called_once()

    monkeypatch.delenv("STAGED_INGESTION_ENABLED")
    monkeypatch.delenv("STAGED_ENRICHMENT_ENABLED")
    queued_text = Mock()
    monkeypatch.setattr(ingest.ingest_data_task, "apply_async", queued_text)
    unstaged = api.post("/ingest/file", files={"file": ("big.txt", b"01234567890")})
    assert unstaged.status_code == 413
    queued.assert_not_called()
    queued_text.assert_not_called()


def test_staged_structured_batch_uses_configured_upload_limit(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setenv("STAGED_ENRICHMENT_ENABLED", "1")
    monkeypatch.setenv("STAGED_UPLOAD_MAX_BYTES", "80")
    monkeypatch.setattr(ingest, "set_ingestion_task_status", Mock())

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    api = TestClient(app)
    payload = [{
        "data": [{
            "event": {"name": "Purchase", "type": "EVENT"},
            "event_obj": {"name": "TARGETED"},
            "object": {"name": "Widget", "type": "PRODUCT"},
        }],
    }]
    assert api.post("/ingest/structured/batch", json=payload).status_code == 413
    monkeypatch.setenv("STAGED_UPLOAD_MAX_BYTES", "10000")
    accepted = api.post("/ingest/structured/batch", json=payload)
    assert accepted.status_code == 202


def _complete_pending_units(staging, root):
    run = cancellation._runs("brain").find_one({"_id": root})
    for unit_id, unit in list((run.get("units") or {}).items()):
        if unit.get("state") == "complete":
            continue
        claim = staging.claim_unit("brain", root, unit_id)
        assert claim
        assert staging.complete_unit("brain", root, unit_id, claim, f"out-{unit_id}")


def test_ocr_unit_ids_are_unique_per_run(run):
    from src.core.saving import ingest_staging as staging

    first = staging.ocr_unit_id("run-a", 0)
    second = staging.ocr_unit_id("run-b", 0)
    assert first != second
    assert first != "ocr:0"
    assert second != "ocr:0"
    assert first == staging.ocr_unit_id("run-a", 0)


def test_three_page_ocr_seals_when_last_page_arrives_not_at_deadline(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.saving import ingest_staging, ingest_worker
    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    ingest_staging.create_run("brain", "ocr", callback_deadline=10**12)
    dispatch = Mock()
    monkeypatch.setattr(ingest_worker, "dispatch_staged_source", dispatch)
    monkeypatch.setattr(ingest, "set_ingestion_task_status", Mock())

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    api = TestClient(app)
    headers = {"Task-Identifier": "ocr"}

    first = api.post(
        "/ingest/",
        json={
            "data": {"data_type": "text", "text_data": "page one"},
            "page_index": 0,
            "total_pages": 3,
        },
        headers=headers,
    )
    assert first.status_code == 202
    after_first = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert not after_first.get("sealed")
    assert after_first["status"] == "staging"
    replay = api.post(
        "/ingest/",
        json={
            "data": {"data_type": "text", "text_data": "page one"},
            "page_index": 0,
            "total_pages": 3,
        },
        headers=headers,
    )
    assert replay.status_code == 202
    assert dispatch.call_count == 1
    assert len(cancellation._runs("brain").find_one({"_id": "ocr"})["units"]) == 1

    blank = api.post(
        "/ingest/",
        json={
            "status": "failed",
            "error": "Ingestion produced no text",
            "brain_id": "brain",
            "page_index": 1,
            "total_pages": 3,
        },
        headers=headers,
    )
    assert blank.status_code == 202
    after_blank = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert after_blank["status"] == "staging"
    assert not after_blank.get("sealed")
    assert after_blank["ocr_pages_accepted"] == 1
    assert after_blank["ocr_pages_failed"] == 1

    last = api.post(
        "/ingest/",
        json={
            "data": {"data_type": "text", "text_data": "page three"},
            "page_index": 2,
            "total_pages": 3,
        },
        headers=headers,
    )
    assert last.status_code == 202
    after_last = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert after_last["sealed"] is True
    assert after_last["ocr_partial"] is True
    assert after_last["status"] == "staging"
    assert after_last["callback_deadline"] == 10**12
    _complete_pending_units(ingest_staging, "ocr")
    published = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert published["status"] == "publishing"
    assert published["sealed"] is True

    closed_replay = api.post(
        "/ingest/",
        json={
            "data": {"data_type": "text", "text_data": "page one"},
            "page_index": 0,
            "total_pages": 3,
        },
        headers=headers,
    )
    assert closed_replay.status_code == 409


def test_ocr_idle_close_without_total_pages(run, monkeypatch):
    from src.core.saving import ingest_staging as staging

    now = {"value": 1000}
    monkeypatch.setattr(staging, "time", lambda: now["value"])
    staging.create_run("brain", "ocr", callback_deadline=10_000)
    registered = staging.register_ocr_callback("brain", "ocr", {"payload": {"n": 1}})
    assert registered[1] is True
    stored = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert not stored.get("sealed")
    now["value"] = 1000 + staging.OCR_PAGE_IDLE_SECONDS
    expired = staging.expire_remote_ocr("brain", "ocr")
    assert expired["status"] == "staging"
    assert expired["sealed"] is True


def test_whole_document_ocr_error_fails_single_page_run(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.saving import ingest_staging, ingest_worker
    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    ingest_staging.create_run("brain", "ocr", callback_deadline=10**12)
    monkeypatch.setattr(ingest_worker, "dispatch_staged_source", Mock())
    monkeypatch.setattr(ingest, "set_ingestion_task_status", Mock())

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    failed = TestClient(app).post(
        "/ingest/",
        json={
            "status": "failed",
            "error": "Unsupported file format: File format not allowed: note.txt",
            "brain_id": "brain",
            "page_index": 0,
            "total_pages": 1,
        },
        headers={"Task-Identifier": "ocr"},
    )
    assert failed.status_code == 202
    stored = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert stored["status"] == "failed"
    assert "Unsupported file format" in stored["error"]


def test_later_callback_cannot_lower_total_pages(run, monkeypatch):
    from src.core.saving import ingest_staging as staging

    staging.create_run("brain", "ocr", callback_deadline=10**12)
    first = staging.register_ocr_callback(
        "brain", "ocr", {"payload": {"n": 1}}, page_index=0, total_pages=3,
    )
    assert first[1] is True
    after_first = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert after_first["ocr_total_pages"] == 3
    assert not after_first.get("sealed")
    second = staging.register_ocr_callback(
        "brain", "ocr", {"payload": {"n": 2}}, page_index=1, total_pages=2,
    )
    assert second[1] is True
    stored = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert stored["ocr_total_pages"] == 3
    assert not stored.get("sealed")
    assert stored["ocr_pages_accepted"] == 2


def test_missing_pages_at_deadline_are_partial_failed(run, monkeypatch):
    from src.core.saving import ingest_staging as staging

    now = {"value": 1000}
    monkeypatch.setattr(staging, "time", lambda: now["value"])
    staging.create_run("brain", "ocr", callback_deadline=2000)
    staging.register_ocr_callback(
        "brain", "ocr", {"payload": {"n": 1}}, page_index=0, total_pages=3,
    )
    now["value"] = 2500
    expired = staging.expire_remote_ocr("brain", "ocr")
    assert expired["sealed"] is True
    assert expired["ocr_partial"] is True
    assert expired["ocr_pages_accepted"] == 1
    refreshed = staging.fail_expired_remote_ocr(
        "brain",
        "ocr",
        {"status": "started", "ocr_pages_accepted": 1, "ocr_total_pages": 3},
    )
    assert refreshed["status"] == "partial_failed"
    assert refreshed["ocr_pages_accepted"] == 1
    assert refreshed["ocr_total_pages"] == 3


def test_small_ocr_deadline_starts_on_first_page(run, monkeypatch):
    from src.core.saving import ingest_staging as staging

    now = {"value": 1000}
    monkeypatch.setattr(staging, "time", lambda: now["value"])
    staging.create_run(
        "brain",
        "ocr",
        callback_deadline=1000 + staging.REMOTE_OCR_DEADLINE_SECONDS,
        small_remote_ocr=True,
    )
    before = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert before["callback_deadline"] == 1000 + staging.REMOTE_OCR_DEADLINE_SECONDS
    now["value"] = 1300
    staging.register_ocr_callback(
        "brain", "ocr", {"payload": {"n": 1}}, page_index=0, total_pages=2,
    )
    after = cancellation._runs("brain").find_one({"_id": "ocr"})
    assert after["callback_deadline"] == 1300 + staging.SMALL_REMOTE_OCR_DEADLINE_SECONDS
    assert not after.get("sealed")


def test_text_batch_request_limits_and_document_errors(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest, ingest_batch, tasks

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.include_router(tasks.tasks_router)
    app.dependency_overrides[get_brain_id] = lambda: "brain"
    monkeypatch.setattr(tasks.cache_adapter, "get_task", lambda *a, **k: None)
    api = TestClient(app)
    doc = {"source_id": "doc1", "text": "é"}
    path = "/ingest/batch"

    monkeypatch.delenv("STAGED_INGESTION_ENABLED", raising=False)
    assert api.post(path, json={"documents": [doc]}).status_code == 404
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.delenv("STAGED_ENRICHMENT_ENABLED", raising=False)
    assert api.post(path, json={"documents": [doc]}).status_code == 409
    monkeypatch.setenv("STAGED_ENRICHMENT_ENABLED", "1")

    assert api.post(path, json={"documents": []}).status_code == 422
    assert api.post(path, json={"documents": [doc] * 65}).status_code == 422
    assert api.post(path, content=b"{bad").status_code == 422
    assert api.post(path, json={"documents": [doc], "callback": "forbidden"}).status_code == 422
    monkeypatch.setenv("STAGED_UPLOAD_MAX_BYTES", "20")
    assert api.post(path, json={"documents": [doc]}).status_code == 413
    monkeypatch.delenv("STAGED_UPLOAD_MAX_BYTES")
    assert api.post(path, content=b" " * (ingest_batch.MAX_BODY_BYTES + 1)).status_code == 413

    docs = [doc, {**doc, "source_id": "two", "text": "é" * (ingest_batch.MAX_TEXT_BYTES // 2 + 1)},
            doc, {"text": "missing source_id"}, {"source_id": "nul", "text": "a\x00b"},
            {"source_id": "blank", "text": " "}, {"source_id": "bad-date", "text": "x", "source_timestamp": "not a date"}]
    accepted = api.post(path, json={"documents": docs})
    assert accepted.status_code == 202
    status = api.get("/tasks/" + accepted.json()["task_id"]).json()
    assert [item.get("error") for item in status["items"]] == [
        None, "document_too_large", "duplicate_source_id", *["invalid_document"] * 4]
    assert [i["index"] for i in status["items"]] == list(range(len(docs)))
    assert status["items"][0]["status"] == "pending"
    assert "doc1" not in str(status)
    schema = app.openapi()["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert schema["properties"]["documents"]["maxItems"] == 64


def test_text_batch_all_failed_and_settlement_uncertainty(run):
    from src.core.saving import ingest_staging as staging
    from src.core.saving.ingest_batch import public_items

    staging.create_batch_run("brain", "none", [{"error": "invalid_document"}], text_batch=True)
    assert staging.pending_dispatches("brain", "none") == []
    closed = staging.close_staging("brain", "none")
    assert closed["status"] == "failed"
    assert closed["pending_cleanup"]
    assert staging.next_publication_unit("brain", "none") is None
    assert public_items(closed) == [{"index": 0, "status": "failed", "error": "invalid_document"}]
    sample = {"units": {"x": {"ordinal": 0, "state": "complete"}}}
    for status in ("publish_partial", "rollback_failed"):
        assert public_items({**sample, "status": status})[0]["status"] == "publication_unconfirmed"
    assert public_items({**sample, "status": "failed"})[0]["status"] == "not_published"


def test_commit_output_failure_releases_then_fails_the_claim(run, monkeypatch):
    from src.core.saving import ingest_staged_output, ingest_staging as staging, ingest_worker

    unit = staging.create_run("brain", "job", message={"payload": {}})
    monkeypatch.setattr(
        ingest_staged_output,
        "save_output",
        Mock(side_effect=ValueError("Staging attempt already has different output")),
    )
    with pytest.raises(ValueError, match="different output"):
        ingest_worker.execute_staged_unit("brain", "job", unit, lambda: None)
    released = cancellation._runs("brain").find_one({"_id": "job"})["units"][unit]
    assert released["state"] == "pending"
    assert released["expires_at"] == 0
    assert released["failures"] == 1
    for _ in range(staging.MAX_UNIT_FAILURES - 1):
        with pytest.raises(ValueError, match="different output"):
            ingest_worker.execute_staged_unit("brain", "job", unit, lambda: None)
    failed = cancellation._runs("brain").find_one({"_id": "job"})
    assert failed["status"] == "discarding"
    assert failed["discard_result"] == "failed"
    assert staging.claim_unit("brain", "job", unit) is None


def test_text_batch_immutable_output_failure_exhausts_only_one_item(run, monkeypatch):
    from src.core.saving import ingest_staging as staging
    from src.core.saving import ingest_worker

    staging.create_batch_run("brain", "batch", [{"payload": {}}] * 2, text_batch=True)
    first, second = [u for u, _ in staging.pending_dispatches("brain", "batch")]
    monkeypatch.setattr(ingest_worker, "commit_output", Mock(side_effect=RuntimeError("storage error")))
    for _ in range(staging.MAX_UNIT_FAILURES):
        with pytest.raises(RuntimeError, match="storage error"):
            ingest_worker.execute_staged_unit("brain", "batch", first, lambda: None)
    assert staging.claim_unit("brain", "batch", first) is None
    assert staging.reserve_dispatch("brain", "batch", first) is None
    assert [u for u, _ in staging.pending_dispatches("brain", "batch")] == [second]
    token = staging.claim_unit("brain", "batch", second)
    assert staging.complete_unit("brain", "batch", second, token, "ok")
    assert staging.close_staging("brain", "batch")["status"] == "publishing"



@pytest.mark.parametrize(("flag", "expected"), [("0", 2), ("1", 1)])
def test_nested_worker_admission_preserves_flag_off_behavior(monkeypatch, flag, expected):
    from src.core.saving import ingest_access_gate as gate

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setenv("INGEST_EFFECTIVE_DATES_ENABLED", flag)
    entries = []

    @contextmanager
    def access(brain_id):
        entries.append(brain_id)
        yield

    monkeypatch.setattr(gate, "brain_access", access)
    wrap = gate.guard_worker(lambda _brain_id: _brain_id)
    inner = wrap(lambda _task, brain: brain)
    outer = wrap(lambda task, brain: inner(task, brain))
    assert outer(Mock(), "brain") == "brain"
    assert entries == ["brain"] * expected


@pytest.mark.parametrize("lock_busy", [False, True])
def test_staged_revision_changed_basis_or_busy_lock_never_replays_writes(
    run, monkeypatch, lock_busy,
):
    from src.constants.data import TextChunk
    from src.core.saving import ingest_publication, ingest_staging, source_revision_lock

    root_id = "revision-check"
    unit_id = ingest_staging.create_run("brain", root_id, message={"payload": {}})
    token = ingest_staging.claim_unit("brain", root_id, unit_id)
    assert ingest_staging.complete_unit("brain", root_id, unit_id, token, "out")
    assert ingest_staging.close_staging("brain", root_id)["status"] == "publishing"

    marker = {"adapter": "revision", "method": "check_basis",
              "args": {"source_key": "source", "chunk_ids": ["prepared"]}}
    write = {"adapter": "data", "method": "save_text_chunk", "args": {}}
    monkeypatch.setattr(ingest_publication, "load_output", lambda *_: [marker, write])
    monkeypatch.setattr(ingest_publication, "discard_outputs", Mock())
    replay_data = Mock()
    monkeypatch.setattr(ingest_publication, "replay_data_operation", replay_data)

    @contextmanager
    def guard(brain, source):
        assert (brain, source) == ("brain", "source")
        if lock_busy:
            raise source_revision_lock.SourceRevisionLockUnavailable(source_revision_lock.LOCK_TIMEOUT)
        yield

    monkeypatch.setattr(source_revision_lock, "source_revision_guard", guard)
    get_chunks = Mock(return_value=([TextChunk(id="changed", text="changed")], 1))
    ingest_publication.publish_staged_run(
        "brain", root_id, lambda *_: nullcontext(),
        SimpleNamespace(get_text_chunks=get_chunks), Mock(),
    )
    state = cancellation.public_state("brain", root_id, {})
    replay_data.assert_not_called()
    if lock_busy:
        assert state["status"] == "failed"
        assert state["error_code"] == source_revision_lock.LOCK_TIMEOUT
        assert state["retryable"] is True and "Retry" in state["error"]
        get_chunks.assert_not_called()
    else:
        assert state["status"] == "completed"
        assert state["revision_status"] == "skipped_ambiguous"
        assert "revision_override=true" in state["revision_hint"]
        get_chunks.assert_called_once()
