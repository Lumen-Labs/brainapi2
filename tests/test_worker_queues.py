from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.workers.queues import (
    CONFLICT_SCAN_QUEUE,
    CONFLICT_SCAN_TASK_NAMES,
    CORE_WORKER_QUEUE_NAMES,
    apply_worker_queue_selection,
    conflict_scan_dedicated_worker_enabled,
    conflict_scan_worker_concurrency,
    selected_worker_queue_names,
    should_run_ingest_side_effects,
    worker_role,
    worker_service_name,
)
from src.workers.run_worker import build_celery_worker_argv


DECLARED = CORE_WORKER_QUEUE_NAMES + ("source_sync", "source_sync_dead")


@pytest.fixture
def isolated_worker_env(monkeypatch):
    for key in (
        "CONFLICT_SCAN_DEDICATED_WORKER",
        "CONFLICT_SCAN_WORKER_CONCURRENCY",
        "CELERY_WORKER_ROLE",
    ):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_dedicated_toggle_defaults_false(isolated_worker_env):
    assert conflict_scan_dedicated_worker_enabled() is False
    names = selected_worker_queue_names(DECLARED)
    assert CONFLICT_SCAN_QUEUE in names
    assert "ingest_data" in names
    assert "source_sync" in names
    assert worker_role() == "ingest"
    assert worker_service_name() == "brainapi-worker"
    assert should_run_ingest_side_effects() is True


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "on"])
def test_dedicated_toggle_excludes_conflict_scan_from_ingest(isolated_worker_env, value):
    isolated_worker_env.setenv("CONFLICT_SCAN_DEDICATED_WORKER", value)
    assert conflict_scan_dedicated_worker_enabled() is True
    names = selected_worker_queue_names(DECLARED)
    assert CONFLICT_SCAN_QUEUE not in names
    assert "ingest_data" in names
    assert "source_sync" in names
    assert "source_sync_dead" in names


@pytest.mark.parametrize("value", ["false", "0", "off", ""])
def test_dedicated_toggle_false_keeps_conflict_scan_on_ingest(isolated_worker_env, value):
    isolated_worker_env.setenv("CONFLICT_SCAN_DEDICATED_WORKER", value)
    names = selected_worker_queue_names(DECLARED)
    assert CONFLICT_SCAN_QUEUE in names


def test_conflict_role_consumes_only_conflict_scan(isolated_worker_env):
    isolated_worker_env.setenv("CONFLICT_SCAN_DEDICATED_WORKER", "true")
    isolated_worker_env.setenv("CELERY_WORKER_ROLE", "conflict_scan")
    assert selected_worker_queue_names(DECLARED) == (CONFLICT_SCAN_QUEUE,)
    assert worker_service_name() == "brainapi-conflict-worker"
    assert should_run_ingest_side_effects() is False


def test_conflict_alias_role(isolated_worker_env):
    isolated_worker_env.setenv("CELERY_WORKER_ROLE", "conflict")
    assert worker_role() == "conflict_scan"
    assert selected_worker_queue_names(DECLARED) == (CONFLICT_SCAN_QUEUE,)


def test_conflict_concurrency_default_and_override(isolated_worker_env):
    assert conflict_scan_worker_concurrency() == 1
    isolated_worker_env.setenv("CONFLICT_SCAN_WORKER_CONCURRENCY", "3")
    assert conflict_scan_worker_concurrency() == 3
    isolated_worker_env.setenv("CONFLICT_SCAN_WORKER_CONCURRENCY", "0")
    assert conflict_scan_worker_concurrency() == 1
    isolated_worker_env.setenv("CONFLICT_SCAN_WORKER_CONCURRENCY", "nope")
    assert conflict_scan_worker_concurrency() == 1


def test_run_worker_argv_default_includes_conflict_scan(isolated_worker_env):
    argv = build_celery_worker_argv(declared_queue_names=DECLARED)
    queues = argv[argv.index("-Q") + 1].split(",")
    assert CONFLICT_SCAN_QUEUE in queues
    assert "ingest_data" in queues


def test_run_worker_argv_selects_ingest_queues_when_dedicated(isolated_worker_env):
    isolated_worker_env.setenv("CONFLICT_SCAN_DEDICATED_WORKER", "true")
    isolated_worker_env.setenv("CELERY_WORKER_ROLE", "ingest")
    argv = build_celery_worker_argv(
        extra_args=["--concurrency=2"],
        declared_queue_names=DECLARED,
    )
    assert argv[argv.index("-Q") + 1].split(",") == [
        name for name in DECLARED if name != CONFLICT_SCAN_QUEUE
    ]
    assert "--hostname=brainapi-worker@%h" in argv
    assert "--concurrency=2" in argv
    assert CONFLICT_SCAN_QUEUE not in argv[argv.index("-Q") + 1]


def test_run_worker_argv_conflict_role_defaults_concurrency(isolated_worker_env):
    isolated_worker_env.setenv("CELERY_WORKER_ROLE", "conflict_scan")
    argv = build_celery_worker_argv(declared_queue_names=DECLARED)
    assert argv[argv.index("-Q") + 1] == CONFLICT_SCAN_QUEUE
    assert "--hostname=brainapi-conflict-worker@%h" in argv
    assert "--concurrency=1" in argv


def test_apply_queue_selection_skips_when_cli_queues_set(isolated_worker_env):
    isolated_worker_env.setenv("CONFLICT_SCAN_DEDICATED_WORKER", "true")
    select = Mock()
    instance = SimpleNamespace(app=SimpleNamespace(amqp=SimpleNamespace(queues=SimpleNamespace(select=select))))
    result = apply_worker_queue_selection(
        instance,
        options={"queues": "ingest_data"},
        declared_queue_names=DECLARED,
    )
    assert result is None
    select.assert_not_called()


def test_apply_queue_selection_without_cli_queues(isolated_worker_env):
    isolated_worker_env.setenv("CONFLICT_SCAN_DEDICATED_WORKER", "true")
    select = Mock()
    instance = SimpleNamespace(app=SimpleNamespace(amqp=SimpleNamespace(queues=SimpleNamespace(select=select))))
    result = apply_worker_queue_selection(
        instance,
        options={},
        declared_queue_names=DECLARED,
    )
    assert CONFLICT_SCAN_QUEUE not in result
    select.assert_called_once_with(result)


def test_conflict_tasks_route_to_conflict_scan_queue():
    from src.workers.app import TASK_ROUTES, ingestion_app

    for name in CONFLICT_SCAN_TASK_NAMES:
        assert TASK_ROUTES[name]["queue"] == CONFLICT_SCAN_QUEUE
        route = ingestion_app.amqp.router.route({}, name)
        assert route["queue"].name == CONFLICT_SCAN_QUEUE
        assert route["queue"].name in {
            queue.name for queue in ingestion_app.conf.task_queues
        }


def test_ingest_data_stays_on_ingest_queue():
    from src.workers.app import ingestion_app

    route = ingestion_app.amqp.router.route({}, "src.workers.tasks.ingestion.ingest_data")
    assert route["queue"].name == "ingest_data"


def test_help_center_ticker_skips_conflict_role(isolated_worker_env):
    from celery.utils.dispatch import Signal
    from unittest.mock import patch

    from src.workers.app import _register_help_center_ticker

    isolated_worker_env.setenv("CELERY_WORKER_ROLE", "conflict_scan")
    ready = Signal(name="test-conflict-help-center-ready")
    shutdown = Signal(name="test-conflict-help-center-shutdown")
    thread = Mock()
    with patch("src.workers.app.config") as cfg, patch(
        "threading.Thread", return_value=thread
    ):
        cfg.crawler_is_configured = True
        cfg.help_center_crawl_tick_seconds = 30
        _register_help_center_ticker(ready, shutdown)
        ready.send(sender=None)
    thread.start.assert_not_called()


def test_every_engine_task_reaches_a_queue_a_worker_reads():
    from src.workers import app as workers

    workers.ingestion_app.loader.import_default_modules()
    tasks = {name for name in workers.ingestion_app.tasks if name.startswith("src.workers.tasks.")}
    sent_with_explicit_queue = {"src.workers.tasks.explore.build_atlas"}
    readable = {*CORE_WORKER_QUEUE_NAMES, workers.BATCH_EXTRACT_QUEUE}
    routed = {name: workers.TASK_ROUTES.get(name, {}).get("queue") for name in tasks - sent_with_explicit_queue}
    assert "src.workers.tasks.ingestion.finalize_url_sync" in routed
    assert {name: queue for name, queue in routed.items() if queue not in readable} == {}
