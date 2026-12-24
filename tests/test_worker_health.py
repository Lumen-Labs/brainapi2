from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.workers import health

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ping(monkeypatch):
    calls = []
    replies = {"value": []}

    class Control:
        def ping(self, destination, timeout):
            calls.append((destination, timeout))
            return replies["value"]

    monkeypatch.setattr(health.Celery, "control", Control())
    monkeypatch.setattr(health.socket, "gethostname", lambda: "box")
    monkeypatch.setattr(health, "queue_has_room", lambda: True)
    return calls, replies


@pytest.mark.parametrize(
    "role,node", [("ingest", "brainapi-worker@box"), ("conflict_scan", "brainapi-conflict-worker@box")]
)
def test_only_this_containers_worker_counts(monkeypatch, ping, role, node):
    calls, replies = ping
    monkeypatch.setenv("CELERY_WORKER_ROLE", role)
    replies["value"] = [{"someone-else@box": {"ok": "pong"}}]
    assert health.main() == 1
    replies["value"] = [{node: {"ok": "pong"}}]
    assert health.main() == 0
    assert calls == [([node], health.PING_TIMEOUT_SECONDS)] * 2


def test_a_full_queue_only_fails_the_ingest_worker(monkeypatch):
    import redis

    class Queue:
        def llen(self, name):
            assert name == "ingest_data"
            return 50

    monkeypatch.setattr(redis.Redis, "from_url", lambda *args, **kwargs: Queue())
    monkeypatch.setattr(health, "USES_RABBITMQ", False)
    monkeypatch.setenv("CELERY_WORKER_ROLE", "ingest")
    monkeypatch.delenv("CELERY_QUEUE_HEALTH_THRESHOLD", raising=False)
    assert not health.queue_has_room()
    monkeypatch.setenv("CELERY_QUEUE_HEALTH_THRESHOLD", "51")
    assert health.queue_has_room()
    monkeypatch.setenv("CELERY_QUEUE_HEALTH_THRESHOLD", "1")
    monkeypatch.setenv("CELERY_WORKER_ROLE", "conflict_scan")
    assert health.queue_has_room()


def test_the_check_does_not_load_the_application():
    code = (
        "import sys, src.workers.health; "
        "print([name for name in sys.modules if name in {'src.config', 'src.workers.app'} "
        "or name.startswith(('src.core', 'src.services', 'src.lib'))])"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize(
    "path", ["deploy/docker-compose.light.yaml", "deploy/docker-compose.heavy.yaml", "example-docker-compose.yaml"]
)
def test_both_workers_use_the_light_check(path):
    services = yaml.safe_load((ROOT / path).read_text())["services"]
    for name in ("brainapi-worker", "brainapi-conflict-worker"):
        assert services[name]["healthcheck"]["test"] == ["CMD", "python", "-m", "src.workers.health"]
