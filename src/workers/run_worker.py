"""Start a Celery worker with role-based queue selection."""

from __future__ import annotations

import os
import sys

from src.workers.queues import (
    CONFLICT_SCAN_WORKER_ROLE,
    conflict_scan_worker_concurrency,
    selected_worker_queue_names,
    worker_role,
    worker_service_name,
)


def declared_worker_queue_names() -> tuple[str, ...]:
    from src.workers.app import CELERY_WORKER_QUEUE_NAMES

    return CELERY_WORKER_QUEUE_NAMES


def _has_concurrency_flag(args: list[str]) -> bool:
    return any(arg == "--concurrency" or arg.startswith("--concurrency=") for arg in args)


def build_celery_worker_argv(
    extra_args: list[str] | None = None,
    declared_queue_names: tuple[str, ...] | None = None,
) -> list[str]:
    extra = list(extra_args or [])
    names = declared_queue_names
    if names is None:
        names = declared_worker_queue_names()
    queues = ",".join(selected_worker_queue_names(names))
    argv = [
        "-m",
        "celery",
        "-A",
        "src.workers.app",
        "worker",
        "--loglevel=info",
        "--pool=threads",
        "--without-gossip",
        "--without-mingle",
        "--max-tasks-per-child=50",
        f"--hostname={worker_service_name()}@%h",
        "-Q",
        queues,
    ]
    if not _has_concurrency_flag(extra) and worker_role() == CONFLICT_SCAN_WORKER_ROLE:
        extra = [f"--concurrency={conflict_scan_worker_concurrency()}", *extra]
    return argv + extra


def main(argv: list[str] | None = None) -> None:
    extra = list(sys.argv[1:] if argv is None else argv)
    celery_argv = build_celery_worker_argv(extra)
    os.execv(sys.executable, [sys.executable, *celery_argv])


if __name__ == "__main__":
    main()
