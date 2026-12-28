from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from celery.canvas import Signature
from celery.exceptions import Ignore, Retry

from src.core.backups import fence
from src.core.saving import ingest_access_gate as gate
from src.core.saving import ingest_worker
from src.workers.tasks import ingestion


@pytest.fixture
def publishing(monkeypatch):
    attempts = []

    @contextmanager
    def busy(brain_id):
        attempts.append(brain_id)
        raise gate.BrainPublicationBusy
        yield

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setattr(fence, "fence_needed", lambda: False)
    monkeypatch.setattr(gate, "brain_access", busy)
    return attempts


@pytest.fixture
def sent(monkeypatch):
    messages = []
    monkeypatch.setattr(
        Signature, "apply_async", lambda self, *args, **kwargs: messages.append(self.options)
    )
    return messages


@pytest.mark.parametrize("task", [ingestion.finalize_url_sync, ingestion.undo_url_sync])
def test_waiting_for_a_publication_does_not_use_up_the_retries_of_a_task(publishing, sent, task):
    payload = {"brain_id": "brain"}
    for retries in (0, 2):
        task.push_request(
            id="task", args=[payload], kwargs={}, retries=retries, called_directly=False
        )
        try:
            with pytest.raises(Retry):
                task.run(payload)
        finally:
            task.pop_request()
    assert [options["retries"] for options in sent] == [0, 2]
    assert [options["countdown"] for options in sent] == [fence.RETRY_SECONDS] * 2


@pytest.mark.parametrize("kind", ["source", "structured", "url_discovery", "file_discovery"])
def test_a_staged_unit_stops_after_one_attempt_and_is_left_for_recovery(
    publishing, sent, monkeypatch, kind
):
    payload = {"content_b64": "", "filename": "a.txt"} if kind == "file_discovery" else {}
    monkeypatch.setattr(
        ingest_worker, "_load_staged_message", lambda *args: {"kind": kind, "payload": payload}
    )
    claim = Mock()
    monkeypatch.setattr(ingest_worker.ingest_staging, "claim_unit", claim)
    assert ingest_worker.ingest_staged_reference("brain", "root", "unit") is None
    assert publishing == ["brain"]
    assert sent == []
    claim.assert_not_called()


def test_a_queued_staged_unit_does_not_add_copies_of_itself(publishing, sent):
    task = ingestion.ingest_batch_extract
    payload = {"brain_id": "brain"}
    task.push_request(
        id="unit", args=[payload], kwargs={}, retries=0, called_directly=False,
        headers={"staged_ingestion_root": "root"},
    )
    try:
        with pytest.raises(Ignore):
            task.run(payload)
    finally:
        task.pop_request()
    assert sent == []
