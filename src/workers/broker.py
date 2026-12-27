"""Broker settings shared by the workers and their health check."""

from __future__ import annotations

import os

from src.workers.redis_url import redis_connection_url
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = os.getenv("REDIS_PORT", "6379")
REDIS_URL = redis_connection_url(
    REDIS_HOST,
    REDIS_PORT,
    os.getenv("REDIS_PASSWORD"),
)
REDIS_BROKER_URL = redis_connection_url(
    os.getenv("REDIS_BROKER_HOST", REDIS_HOST),
    os.getenv("REDIS_BROKER_PORT", REDIS_PORT),
    os.getenv("REDIS_BROKER_PASSWORD", os.getenv("REDIS_PASSWORD")),
)
USES_RABBITMQ = os.getenv("CELERY_BACKEND") == "rabbitmq"
BROKER_URL = "amqp://kalo:kalo@localhost:5672/" if USES_RABBITMQ else REDIS_BROKER_URL
RESULT_BACKEND = "rpc://" if USES_RABBITMQ else REDIS_BROKER_URL
BROKER_TRANSPORT_OPTIONS = {
    "visibility_timeout": 86400,
    "fanout_prefix": True,
    "fanout_patterns": True,
}
