import shutil
import subprocess
import time

import pytest
import redis


def _redis_server():
    return shutil.which("redis-server")


pytestmark = pytest.mark.skipif(_redis_server() is None, reason="redis-server is required")


def _start(port, policy, maxmemory):
    proc = subprocess.Popen(
        [
            _redis_server(),
            "--port",
            str(port),
            "--save",
            "",
            "--appendonly",
            "no",
            "--maxmemory",
            maxmemory,
            "--maxmemory-policy",
            policy,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = redis.Redis(port=port)
    for _ in range(50):
        try:
            if client.ping():
                return proc, client
        except Exception:
            time.sleep(0.05)
    proc.kill()
    raise RuntimeError(f"redis on {port} did not start")


def test_filling_the_cache_does_not_drop_queued_broker_tasks():
    cache_proc, cache = _start(6391, "allkeys-lru", "2mb")
    broker_proc, broker = _start(6392, "noeviction", "8mb")
    try:
        assert cache.config_get("maxmemory-policy")["maxmemory-policy"] == "allkeys-lru"
        broker.lpush("celery", "queued-ingest-task")
        for index in range(2000):
            try:
                cache.set(f"cache:{index}", "x" * 1000)
            except redis.exceptions.ResponseError:
                break
        assert broker.lrange("celery", 0, -1) == [b"queued-ingest-task"]
        assert cache.info("stats").get("evicted_keys", 0) > 0
    finally:
        cache_proc.kill()
        broker_proc.kill()
        cache_proc.wait(timeout=5)
        broker_proc.wait(timeout=5)
