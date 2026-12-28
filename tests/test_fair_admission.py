import threading
import time

from src.core.saving.fair_admission import FairAdmission
from src.workers.queues import selected_worker_queue_names


def test_small_ingest_is_admitted_while_a_large_import_holds_capacity():
    gate = FairAdmission(capacity_tokens=1000, slots=2)
    assert gate.admit("large", 800, timeout=0.1)
    started = time.perf_counter()
    assert gate.admit("small", 50, timeout=0.2)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.2
    assert gate.admit("another-large", 800, timeout=0.05) is False
    gate.release("large", 800)
    assert gate.admit("another-large", 800, timeout=0.2)


def test_one_brain_can_use_idle_capacity():
    gate = FairAdmission(capacity_tokens=1000, slots=4)
    assert gate.admit("only", 900, timeout=0.1)
    assert gate.used_tokens() == 900


def test_extract_and_publish_workers_consume_separate_queues(monkeypatch):
    declared = ("ingest_extract", "ingest_publish", "conflict_scan")
    monkeypatch.setenv("CELERY_WORKER_ROLE", "extract")
    assert selected_worker_queue_names(declared) == ("ingest_extract",)
    monkeypatch.setenv("CELERY_WORKER_ROLE", "publish")
    assert selected_worker_queue_names(declared) == ("ingest_publish",)


def test_small_request_is_not_blocked_by_a_slow_release():
    gate = FairAdmission(capacity_tokens=1000, slots=2)
    gate.admit("large", 700, timeout=0.1)
    result = {}

    def small():
        result["ok"] = gate.admit("small", 40, timeout=0.3)

    thread = threading.Thread(target=small)
    thread.start()
    thread.join(0.2)
    assert result.get("ok") is True
