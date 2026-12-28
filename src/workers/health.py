"""Container health check that never loads the application."""

from __future__ import annotations

import os
import socket
import sys

from celery import Celery

from src.workers.broker import (
    BROKER_TRANSPORT_OPTIONS,
    BROKER_URL,
    REDIS_BROKER_URL,
    USES_RABBITMQ,
)
from src.workers.queues import INGEST_WORKER_ROLE, worker_role, worker_service_name

PING_TIMEOUT_SECONDS = 5
INGEST_QUEUE = "ingest_data"


def worker_node_name() -> str:
    return f"{worker_service_name()}@{socket.gethostname()}"


def worker_answers(node: str) -> bool:
    app = Celery("worker_health", broker=BROKER_URL)
    app.conf.broker_transport_options = BROKER_TRANSPORT_OPTIONS
    replies = app.control.ping(destination=[node], timeout=PING_TIMEOUT_SECONDS) or []
    return any(node in reply for reply in replies)


def queue_has_room() -> bool:
    if USES_RABBITMQ or worker_role() != INGEST_WORKER_ROLE:
        return True
    import redis

    waiting = redis.Redis.from_url(
        REDIS_BROKER_URL, socket_timeout=PING_TIMEOUT_SECONDS
    ).llen(INGEST_QUEUE)
    return waiting < int(os.getenv("CELERY_QUEUE_HEALTH_THRESHOLD", "50"))


def main() -> int:
    node = worker_node_name()
    if not worker_answers(node):
        print(f"{node} did not answer", file=sys.stderr)
        return 1
    if not queue_has_room():
        print(f"{INGEST_QUEUE} is over the health threshold", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
