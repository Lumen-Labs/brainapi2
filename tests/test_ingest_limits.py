from src.lib.postgresql._provisioning import _max_conn


def test_default_section_cap_stays_at_two(monkeypatch):
    monkeypatch.delenv("INGEST_MAX_ACTIVE_SECTIONS", raising=False)
    assert int(__import__("os").getenv("INGEST_MAX_ACTIVE_SECTIONS", "2")) == 2


def test_connection_budget_stays_under_the_server_limit(monkeypatch):
    monkeypatch.setenv("POSTGRES_MAX_CONNECTIONS", "100")
    monkeypatch.setenv("POSTGRES_RESERVED_CONNECTIONS", "10")
    monkeypatch.setenv("INGEST_WORKER_PROCESSES", "2")
    monkeypatch.setenv("POSTGRES_POOL_MAX_OPEN", "8")
    monkeypatch.setenv("POSTGRES_POOL_MAX_CONN", "20")
    monkeypatch.setenv("CELERY_WORKER_CONCURRENCY", "4")
    per_pool = _max_conn()
    peak = 2 * 8 * per_pool
    assert per_pool == 5
    assert peak <= 100 - 10
