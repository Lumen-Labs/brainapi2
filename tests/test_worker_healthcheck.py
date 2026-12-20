from pathlib import Path
from unittest.mock import MagicMock

import yaml

from src.workers import healthcheck


def _mocks(monkeypatch, replies, queue_length):
    monkeypatch.setenv("REDIS_HOST", "broker")
    monkeypatch.setenv("REDIS_PORT", "6380")
    monkeypatch.setenv("REDIS_PASSWORD", "a:b@c")
    monkeypatch.setenv("CELERY_WORKER_ROLE", "ingest")
    monkeypatch.setenv("CELERY_QUEUE_HEALTH_THRESHOLD", "50")
    monkeypatch.setattr(healthcheck.socket, "gethostname", lambda: "local")
    app = MagicMock()
    app.control.ping.return_value = replies
    factory = MagicMock(return_value=app)
    broker = MagicMock()
    broker.__enter__.return_value.llen.return_value = queue_length
    redis_factory = MagicMock(return_value=broker)
    monkeypatch.setattr(healthcheck, "Celery", factory)
    monkeypatch.setattr(healthcheck.redis.Redis, "from_url", redis_factory)
    return app, factory, broker, redis_factory


def test_healthy_local_worker_and_queue(monkeypatch):
    app, factory, broker, redis_factory = _mocks(
        monkeypatch, [{"brainapi-worker@local": {"ok": "pong"}}], 49
    )
    assert healthcheck.check_ingest_worker()[0]
    url = "redis://:a%3Ab%40c@broker:6380/0"
    factory.assert_called_once_with("worker_healthcheck", broker=url)
    app.control.ping.assert_called_once_with(destination=["brainapi-worker@local"], timeout=5)
    redis_factory.assert_called_once_with(url, socket_timeout=1, socket_connect_timeout=1)
    broker.__enter__.return_value.llen.assert_called_once_with("ingest_data")
    app.close.assert_called_once()


def test_other_worker_cannot_mask_local_failure(monkeypatch):
    app, _, _, redis_factory = _mocks(
        monkeypatch, [{"brainapi-conflict-worker@other": {"ok": "pong"}}], 0
    )
    assert not healthcheck.check_ingest_worker()[0]
    redis_factory.assert_not_called()
    app.close.assert_called_once()


def test_backlog_at_threshold_remains_unhealthy(monkeypatch):
    _mocks(monkeypatch, [{"brainapi-worker@local": {"ok": "pong"}}], 50)
    assert not healthcheck.check_ingest_worker()[0]


def test_broker_error_fails_without_exposing_credentials(monkeypatch):
    app, _, _, _ = _mocks(monkeypatch, [], 0)
    app.control.ping.side_effect = healthcheck.OperationalError("credential must not appear")
    healthy, detail = healthcheck.check_ingest_worker()
    assert not healthy
    assert "OperationalError" in detail
    assert "credential" not in detail
    app.close.assert_called_once()


def test_light_profile_uses_probe_without_relaxing_timeout():
    root = Path(__file__).resolve().parents[1]
    compose = yaml.safe_load((root / "deploy/docker-compose.light.yaml").read_text())
    probe = compose["services"]["brainapi-worker"]["healthcheck"]
    assert probe["test"] == ["CMD", "python", "-m", "src.workers.healthcheck"]
    assert probe["timeout"] == "10s"
