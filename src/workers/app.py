"""
File: /celery.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Thursday February 19th 2026 7:45:12 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import os
import warnings
from pathlib import Path

import dotenv

_project_root = Path(__file__).resolve().parent.parent.parent
dotenv.load_dotenv(_project_root / ".env")

from src.lib.disable_langchain_tracing import disable_langchain_tracing

disable_langchain_tracing()

warnings.filterwarnings(
    "ignore",
    message=r"Unrecognized FinishReason enum value",
    category=UserWarning,
)

from src.workers.kombu_redis_patch import apply_kombu_redis_unblocked_patch

apply_kombu_redis_unblocked_patch()

from celery import Celery
from celery.signals import (
    celeryd_init,
    worker_process_init,
    worker_ready,
    worker_shutdown,
)
from kombu import Queue

from src.config import config
from src.core.backups.fence import pause_during_backup
from src.core.saving.batch_resolve_lock import BATCH_EXTRACT_QUEUE, batch_enabled
from src.core.plugins.celery_discovery import (
    default_plugin_dirs,
    discover_plugin_celery,
)
from src.core.plugins.celery_gate import install_celery_gate
from src.lib.tracing import start_runtime_monitoring
from src.lib.tracing.workers import install_celery_tracing
from src.workers.broker import BROKER_TRANSPORT_OPTIONS, BROKER_URL, RESULT_BACKEND
from src.workers.queues import (
    CONFLICT_SCAN_QUEUE,
    CORE_WORKER_QUEUE_NAMES,
    apply_worker_queue_selection,
    should_run_ingest_side_effects,
    worker_service_name,
)

os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "1")

ingestion_app = Celery(
    "ingestion_app",
    broker=BROKER_URL,
    backend=RESULT_BACKEND,
    include=[
        "src.workers.tasks.ingestion",
        "src.workers.tasks.explore",
        "src.workers.tasks.conflicts",
        "src.workers.tasks.help_center",
        "src.core.saving.ingest_worker",
        "src.workers.tasks.backups",
    ],
)

from src.core.saving.ingest_worker import ingest_staged_reference


@ingestion_app.task(
    bind=True, name="src.core.saving.ingest_worker.ingest_staged_reference"
)
@pause_during_backup(lambda brain_id, root_id, unit_id: brain_id)
def _ingest_staged_reference(self, brain_id, root_id, unit_id):
    return ingest_staged_reference(brain_id, root_id, unit_id)


install_celery_gate(ingestion_app)

_PLUGIN_QUEUES, _PLUGIN_ROUTES, _PLUGIN_BEAT = discover_plugin_celery(
    default_plugin_dirs(_project_root)
)

_EXTRACT_QUEUES = (BATCH_EXTRACT_QUEUE,) if batch_enabled() else ()
CELERY_WORKER_QUEUE_NAMES = CORE_WORKER_QUEUE_NAMES + _EXTRACT_QUEUES + tuple(
    getattr(queue, "name")
    for queue in _PLUGIN_QUEUES
    if getattr(queue, "name", None)
)

TASK_QUEUES = tuple(
    Queue(name, routing_key=name) for name in CORE_WORKER_QUEUE_NAMES + _EXTRACT_QUEUES
) + _PLUGIN_QUEUES

TASK_ROUTES = {
    "src.workers.tasks.ingestion.ingest_url": {"queue": "ingest_data"},
    "src.workers.tasks.ingestion.mark_ingestion_chain_failed": {"queue": "ingest_data"},
    "src.workers.tasks.ingestion.ingest_data": {"queue": "ingest_data"},
    "src.workers.tasks.ingestion.ingest_batch_extract": {"queue": BATCH_EXTRACT_QUEUE},
    "src.workers.tasks.ingestion.process_architect_relationships": {
        "queue": "process_architect_relationships"
    },
    "src.workers.tasks.ingestion.ingest_structured_data": {
        "queue": "ingest_structured_data"
    },
    "src.workers.tasks.ingestion.consolidate_graph_async": {
        "queue": "consolidate_graph"
    },
    "src.workers.tasks.ingestion.finalize_ingestion_task": {
        "queue": "finalize_ingestion"
    },
    "src.workers.tasks.ingestion.finalize_url_sync": {"queue": "finalize_ingestion"},
    "src.workers.tasks.ingestion.undo_url_sync": {"queue": "finalize_ingestion"},
    "src.workers.tasks.ingestion.ingest_file": {"queue": "ingest_extract"},
    "src.workers.tasks.ingestion.publish_staged_ingestion": {"queue": "ingest_publish"},
    "src.core.saving.ingest_worker.ingest_staged_reference": {"queue": "ingest_extract"},
    "src.workers.tasks.backups.export_brain": {"queue": "consolidate_graph"},
    "src.workers.tasks.backups.import_brain": {"queue": "consolidate_graph"},
    "src.workers.tasks.backups.back_up_offsite": {"queue": "consolidate_graph"},
    "src.workers.tasks.backups.restore_offsite": {"queue": "consolidate_graph"},
    "src.workers.tasks.conflicts.scan_conflicts": {"queue": CONFLICT_SCAN_QUEUE},
    "src.workers.tasks.conflicts.backfill_conflict_keys": {
        "queue": CONFLICT_SCAN_QUEUE
    },
    "src.workers.tasks.conflicts.detect_conflicts_incremental": {
        "queue": CONFLICT_SCAN_QUEUE
    },
    "src.workers.tasks.help_center.recrawl_help_center": {"queue": "ingest_data"},
    "src.workers.tasks.help_center.run_due_help_center_crawls": {"queue": "ingest_data"},
    **_PLUGIN_ROUTES,
}

ingestion_app.conf.update(
    task_queues=TASK_QUEUES,
    task_routes=TASK_ROUTES,
    beat_schedule=_PLUGIN_BEAT,
    worker_max_tasks_per_child=50,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_pool="threads",
    worker_concurrency=int(config.celery.worker_concurrency),
    broker_pool_limit=100,
    broker_connection_retry_on_startup=True,
    broker_connection_timeout=10,
    result_expires=3600 * 24 * 7,
    task_track_started=True,
    task_time_limit=86400,
    task_soft_time_limit=86400,
    broker_transport_options=BROKER_TRANSPORT_OPTIONS,
    worker_redirect_stdouts=True,
    worker_redirect_stdouts_level="DEBUG",
)
_WORKER_SERVICE_NAME = worker_service_name()
install_celery_tracing(service_name=_WORKER_SERVICE_NAME)
start_runtime_monitoring(service_name=_WORKER_SERVICE_NAME)


@celeryd_init.connect
def _select_worker_queues(**kwargs):
    from src.core.read_replica.mode import is_read_only_replica

    if is_read_only_replica():
        raise SystemExit(
            "READ_ONLY_REPLICA=true cannot run Celery ingestion workers"
        )
    apply_worker_queue_selection(
        kwargs.get("instance"),
        options=kwargs.get("options"),
        declared_queue_names=CELERY_WORKER_QUEUE_NAMES,
    )


@worker_process_init.connect
def _reset_postgres_pools_after_fork(**_kwargs):
    from src.lib.postgresql._provisioning import reset_pools_after_fork

    reset_pools_after_fork()


def _start_help_center_ticker():
    _register_help_center_ticker(worker_ready, worker_shutdown)


def _register_help_center_ticker(ready, shutdown):
    import logging
    from threading import Event, Thread

    stop = Event()
    tick = max(30, int(getattr(config, "help_center_crawl_tick_seconds", 900) or 900))

    def _tick():
        from src.workers.tasks.help_center import run_due_help_center_crawls

        while not stop.is_set():
            try:
                run_due_help_center_crawls.apply_async(args=[{}])
            except Exception:
                logging.getLogger(__name__).exception("Could not enqueue help-center recrawls")
            stop.wait(tick)

    def _start_help_center_recrawl(**_kwargs):
        if not should_run_ingest_side_effects():
            return
        if not config.crawler_is_configured:
            return
        stop.clear()
        Thread(target=_tick, name="help-center-recrawl", daemon=True).start()

    def _stop_help_center_recrawl(**_kwargs):
        stop.set()

    ready.connect(_start_help_center_recrawl, weak=False)
    shutdown.connect(_stop_help_center_recrawl, weak=False)
    return _start_help_center_recrawl, _stop_help_center_recrawl


_start_help_center_ticker()


if os.getenv("STAGED_INGESTION_ENABLED") == "1":
    import logging
    from threading import Event, Thread

    _recovery_stop = Event()

    def _recover_ingestion():
        from src.core.instances import data_adapter, graph_adapter, vector_store_adapter
        from src.core.saving.ingest_runtime import recover_brain

        while not _recovery_stop.is_set():
            try:
                for brain in data_adapter.get_brains_list():
                    recover_brain(
                        brain.name_key, data_adapter.data,
                        vector_store_adapter.vector_store, graph_adapter.graph,
                    )
            except Exception:
                logging.getLogger(__name__).exception("Could not scan staged ingestions")
            _recovery_stop.wait(5)

    def _start_ingestion_recovery(**_kwargs):
        if not should_run_ingest_side_effects():
            return
        _recovery_stop.clear()
        Thread(target=_recover_ingestion, name="ingestion-recovery", daemon=True).start()

    def _stop_ingestion_recovery(**_kwargs):
        _recovery_stop.set()

    worker_ready.connect(_start_ingestion_recovery, weak=False)
    worker_shutdown.connect(_stop_ingestion_recovery, weak=False)
