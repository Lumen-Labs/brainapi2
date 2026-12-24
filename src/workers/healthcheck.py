"""Lightweight readiness probe for the ingest Celery worker.

Do not import the application: the probe is run alongside the resident worker
inside the light profile's CPU and memory limits. Contact the same broker and
require an answer from this container's worker, not any other online worker.
"""

from __future__ import annotations

import os
import socket
import sys

import redis
from celery import Celery
from kombu.exceptions import OperationalError

from src.workers.queues import worker_service_name
from src.workers.redis_url import redis_connection_url


def check_ingest_worker() -> tuple[bool, str]:
    url = redis_connection_url(
        os.getenv("REDIS_HOST", "localhost"),
        os.getenv("REDIS_PORT", "6379"),
        os.getenv("REDIS_PASSWORD"),
    )
    target = f"{worker_service_name()}@{socket.gethostname()}"
    app = Celery("worker_healthcheck", broker=url)
    app.conf.update(
        broker_connection_retry=False,
        broker_connection_timeout=2,
        broker_transport_options={"fanout_prefix": True, "fanout_patterns": True},
    )
    try:
        replies = app.control.ping(destination=[target], timeout=5)
        if not any(reply.get(target, {}).get("ok") == "pong" for reply in replies):
            return False, "local worker did not answer ping"
        threshold = int(os.getenv("CELERY_QUEUE_HEALTH_THRESHOLD", "50"))
        with redis.Redis.from_url(url, socket_timeout=1, socket_connect_timeout=1) as broker:
            if broker.llen("ingest_data") >= threshold:
                return False, "ingest queue reached health threshold"
        return True, "local worker answered and ingest queue is below threshold"
    except (redis.RedisError, OperationalError, OSError, ValueError) as exc:
        # Never include broker credentials in container healthcheck diagnostics.
        return False, f"worker health probe failed ({type(exc).__name__})"
    finally:
        app.close()


def main() -> int:
    healthy, detail = check_ingest_worker()
    print(detail, file=sys.stdout if healthy else sys.stderr)
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
