from __future__ import annotations

import os
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from redis import Redis
from starlette.testclient import TestClient

from src.core.backups import fence
from src.core.backups.errors import BackupError

BROKER = dict(
    host=os.getenv("REDIS_BROKER_HOST") or os.getenv("REDIS_HOST") or "localhost",
    port=int(os.getenv("REDIS_BROKER_PORT") or os.getenv("REDIS_PORT") or 6379),
    password=os.getenv("REDIS_BROKER_PASSWORD") or os.getenv("REDIS_PASSWORD") or None,
)


def redis_available() -> bool:
    try:
        return bool(Redis(**BROKER, socket_connect_timeout=1).ping())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not redis_available(), reason="needs Redis")


@pytest.fixture(autouse=True)
def redis(monkeypatch):
    client = Redis(**BROKER)
    monkeypatch.setattr(fence, "_redis", lambda: client)
    monkeypatch.setattr(fence, "fence_needed", lambda: True)
    monkeypatch.setattr(fence, "POLL_SECONDS", 0.01)
    return client


@pytest.fixture
def brain(redis):
    name = f"fence{uuid.uuid4().hex[:10]}"
    yield name
    redis.delete(*fence._keys(name))


def refused(brain):
    try:
        with fence.write_access(brain):
            return False
    except fence.BrainFenced:
        return True


def test_writes_are_refused_during_a_backup_and_work_again_after_it(brain):
    assert not refused(brain)
    with fence.write_fence(brain) as check:
        assert refused(brain)
        assert not refused(f"{brain}other")
        check()
    assert not refused(brain)


def test_a_backup_waits_for_running_writes_and_refuses_new_ones(brain):
    writing, finish, events = threading.Event(), threading.Event(), []

    def writer():
        with fence.write_access(brain):
            writing.set()
            finish.wait(5)
            events.append("written")

    def backup():
        with fence.write_fence(brain):
            events.append("copied")

    threads = [threading.Thread(target=writer), threading.Thread(target=backup)]
    threads[0].start()
    assert writing.wait(5)
    threads[1].start()
    deadline = time.monotonic() + 5
    while not refused(brain) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert refused(brain)
    assert events == []
    finish.set()
    for thread in threads:
        thread.join(5)
    assert events == ["written", "copied"]


def test_a_backup_gives_up_when_a_write_does_not_finish(brain, monkeypatch):
    monkeypatch.setattr(fence, "DRAIN_SECONDS", 0.05)
    with fence.write_access(brain):
        with pytest.raises(BackupError) as error:
            with fence.write_fence(brain):
                pytest.fail("copied during a write")
        assert error.value.code == "BRAIN_WRITES_BUSY"
        assert not refused(brain)


def test_a_waiting_write_continues_after_the_backup(brain):
    done = threading.Event()

    def writer():
        with fence.write_access(brain, wait_seconds=5):
            done.set()

    thread = threading.Thread(target=writer)
    with fence.write_fence(brain):
        thread.start()
        assert not done.wait(0.1)
    thread.join(5)
    assert done.is_set()


def test_the_leases_of_killed_processes_expire(brain, redis, monkeypatch):
    monkeypatch.setattr(fence, "LEASE_SECONDS", 1)
    writers, closed = fence._keys(brain)
    assert redis.eval(fence._ADMIT, 2, writers, closed, "killed-writer", 1)
    with fence.write_fence(brain):
        pass
    redis.set(closed, "killed-backup", ex=1)
    assert refused(brain)
    with fence.write_access(brain, wait_seconds=5):
        pass


def test_leases_are_renewed_while_the_work_runs(brain, monkeypatch):
    monkeypatch.setattr(fence, "LEASE_SECONDS", 1)
    monkeypatch.setattr(fence, "RENEW_SECONDS", 0.2)
    monkeypatch.setattr(fence, "DRAIN_SECONDS", 0.05)
    with fence.write_access(brain):
        time.sleep(1.5)
        with pytest.raises(BackupError, match="still being written"):
            with fence.write_fence(brain):
                pass
    with fence.write_fence(brain) as check:
        time.sleep(1.5)
        assert refused(brain)
        check()


def test_a_backup_fails_when_its_lock_was_lost(brain, redis):
    writers, closed = fence._keys(brain)
    with fence.write_fence(brain) as check:
        redis.delete(closed)
        with pytest.raises(BackupError) as error:
            check()
    assert error.value.code == "BACKUP_LOCK_LOST"
    with fence.write_fence(brain) as check:
        redis.eval(fence._RENEW_WRITER, 1, writers, "returned-writer", 5)
        with pytest.raises(BackupError):
            check()
        redis.delete(writers)


def test_two_backups_of_one_brain_cannot_overlap(brain):
    with fence.write_fence(brain):
        with pytest.raises(BackupError) as error:
            with fence.write_fence(brain):
                pass
        assert error.value.code == "BRAIN_BACKUP_RUNNING"
        assert refused(brain)


class Retried(Exception):
    pass


def test_a_worker_task_is_retried_later_and_nested_tasks_still_run(brain):
    calls = []
    task = SimpleNamespace(
        retry=Mock(return_value=Retried()), request=SimpleNamespace(retries=0)
    )

    @fence.pause_during_backup(lambda args: args["brain_id"])
    def inner(self, args):
        calls.append("inner")

    @fence.pause_during_backup(lambda args: args["brain_id"])
    def outer(self, args):
        calls.append("outer")
        inner(self, args)

    args = {"brain_id": brain}
    with fence.write_fence(brain):
        with pytest.raises(Retried):
            outer(task, args)
    assert calls == []
    assert task.retry.call_args.kwargs["countdown"] == fence.RETRY_SECONDS
    outer(task, args)
    assert calls == ["outer", "inner"]


def api(brain):
    from src.services.api.middlewares import backup_fence

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    guarded = backup_fence.BackupFenceMiddleware(app)

    async def with_brain(scope, receive, send):
        scope.setdefault("state", {})["brain_id"] = brain
        await guarded(scope, receive, send)

    return TestClient(with_brain)


@pytest.mark.parametrize("method, path, status", [
    ("POST", "/ingest/", 503),
    ("PUT", "/model/entity", 503),
    ("DELETE", "/ingest/crawl-spec", 503),
    ("POST", "/plugins/anything", 503),
    ("GET", "/retrieve/context", 200),
    ("POST", "/retrieve/context", 200),
    ("POST", "/memory/find", 200),
    ("POST", "/tasks/abc/cancel", 200),
    ("POST", "/system/brains", 200),
])
def test_the_api_refuses_only_writes(brain, monkeypatch, method, path, status):
    from src.services.api.middlewares import backup_fence

    monkeypatch.setattr(backup_fence, "fence_needed", lambda: True)
    client = api(brain)
    assert client.request(method, path).status_code == 200
    with fence.write_fence(brain):
        response = client.request(method, path)
    assert response.status_code == status
    if status == 503:
        assert response.json()["error"]["code"] == "BRAIN_BACKUP_RUNNING"
        assert int(response.headers["Retry-After"]) > 0


def test_every_mcp_write_tool_is_refused(brain, monkeypatch):
    import asyncio

    from src.core.read_replica.mode import READ_ONLY_MCP_WRITE_TOOLS
    from src.services.mcp import intent_tools, main

    monkeypatch.setattr(intent_tools, "_resolve", lambda brain_id: brain_id)
    monkeypatch.setattr(intent_tools, "_graph_and_data", lambda: (Mock(), Mock()))
    calls = {
        "verify_fact": lambda: main.verify_fact("f", brain),
        "reject_fact": lambda: main.reject_fact("f", brain),
        "reset_fact_verification": lambda: main.reset_fact_verification("f", brain),
        "resolve_conflict": lambda: main.resolve_conflict(brain, "c"),
        "dismiss_conflict": lambda: main.dismiss_conflict(brain, "c"),
        "reopen_conflict": lambda: main.reopen_conflict(brain, "c"),
        "update_brain_settings": lambda: main.update_brain_settings(brain, "off"),
        "brainapi_remember": lambda: intent_tools.brainapi_remember("a fact", "a source", brain_id=brain),
        "brainapi_correct": lambda: intent_tools.brainapi_correct("a reason", fact_id="f", brain_id=brain),
    }
    assert set(calls) == READ_ONLY_MCP_WRITE_TOOLS - {"source_sync_approve_deletes"}
    with fence.write_fence(brain):
        for name, call in calls.items():
            try:
                answer = str(asyncio.run(call()))
            except Exception as error:
                answer = str(error)
            assert "being backed up" in answer, name


def test_every_task_that_writes_a_brain_is_paused(brain):
    from src.workers.app import ingestion_app
    from src.workers.tasks import backups, conflicts, explore, help_center, ingestion

    for module in (backups, conflicts, explore, help_center, ingestion):
        assert module
    unguarded = {
        name
        for name, task in ingestion_app.tasks.items()
        if name.startswith("src.") and not hasattr(task.run, "pauses_during_backup")
    }
    assert unguarded == {
        "src.workers.tasks.backups.back_up_offsite",
        "src.workers.tasks.backups.export_brain",
        "src.workers.tasks.backups.import_brain",
        "src.workers.tasks.backups.restore_offsite",
        "src.workers.tasks.explore.build_atlas",
        "src.workers.tasks.help_center.run_due_help_center_crawls",
        "src.workers.tasks.ingestion.mark_ingestion_chain_failed",
    }


def test_waiting_for_a_backup_does_not_use_up_the_retries_of_a_task(brain, monkeypatch):
    from celery.canvas import Signature
    from celery.exceptions import Retry

    from src.workers.tasks.ingestion import finalize_url_sync

    sent = []
    monkeypatch.setattr(
        Signature, "apply_async", lambda self, *args, **kwargs: sent.append(self.options)
    )
    payload = {"brain_id": brain}
    with fence.write_fence(brain):
        for retries in (0, 2):
            finalize_url_sync.push_request(
                id="task", args=[payload], kwargs={}, retries=retries, called_directly=False
            )
            try:
                with pytest.raises(Retry):
                    finalize_url_sync.run(payload)
            finally:
                finalize_url_sync.pop_request()
    assert [options["retries"] for options in sent] == [0, 2]
    assert [options["countdown"] for options in sent] == [fence.RETRY_SECONDS] * 2


def test_a_staged_import_waits_in_the_queue_and_not_inside_the_worker(brain, monkeypatch):
    from celery.exceptions import Retry

    from src.workers import app as workers
    from src.workers.tasks import ingestion

    runs = []
    monkeypatch.setattr(ingestion, "_ingest_data", lambda *args, **kwargs: runs.append("inner"))
    monkeypatch.setattr(
        workers, "ingest_staged_reference",
        lambda brain_id, root_id, unit_id: ingestion.ingest_data.apply(
            args=[{"brain_id": brain_id}]
        ).get(),
    )
    task = workers.ingestion_app.tasks["src.core.saving.ingest_worker.ingest_staged_reference"]
    monkeypatch.setattr(task, "retry", Mock(return_value=Retry()))
    with fence.write_fence(brain):
        with pytest.raises(Retry):
            task.run(brain, "root", "unit")
    assert runs == []
    task.run(brain, "root", "unit")
    assert runs == ["inner"]


def test_staged_publishing_skips_a_brain_during_a_backup(brain, monkeypatch):
    from src.core.saving import ingest_runtime

    recovered = []
    monkeypatch.setattr(ingest_runtime, "_recover_brain", lambda *args: recovered.append(args[0]))
    with fence.write_fence(brain):
        ingest_runtime.recover_brain(brain, None, None, None)
    assert recovered == []
    ingest_runtime.recover_brain(brain, None, None, None)
    assert recovered == [brain]


def test_a_single_database_never_uses_the_fence(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(fence.config, "data_db", "postgresql")
    monkeypatch.setattr(fence.config, "graph_db", "networkx")
    monkeypatch.setattr(fence.config, "vector_db", "postgresql")
    monkeypatch.setattr(fence, "_redis", Mock(side_effect=AssertionError("used Redis")))
    with fence.write_fence("any") as check, fence.write_access("any"):
        check()
