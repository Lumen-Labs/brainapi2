"""Regression tests for staged crawl retries and discarded unit state."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.core.saving import ingest_cancellation as cancellation
from src.core.saving import ingest_staging as staging
from src.lib.crawler.errors import CrawlerFailedError, CrawlerTimeoutError
from src.workers.tasks import ingestion as ingestion_mod

pytest_plugins = ["test_ingest_cancellation"]


@pytest.mark.usefixtures("run")
def test_discard_marks_running_units_failed():
    """Fail units that are still running when a staged run is discarded."""
    staging.create_run("brain", "staged")
    unit = staging.register_unit("brain", "staged", "source", {"payload": {}})
    token = staging.claim_unit("brain", "staged", unit)
    assert token
    running = cancellation.load_run("brain", "staged")
    assert running["units"][unit]["state"] == "running"
    cancellation.request_cancellation("brain", "staged", "rollback")
    discarded = staging.finish_discard("brain", "staged")
    assert discarded["status"] == "cancelled"
    assert discarded["units"][unit] == {"state": "failed", "ordinal": 0}
    stored = cancellation.load_run("brain", "staged")
    assert stored["units"][unit]["state"] == "failed"


@pytest.mark.usefixtures("run")
def test_staged_crawl_retry_uses_a_new_idempotency_key_after_cancellation(monkeypatch):
    """Retry a cancelled staged crawl with a fresh per-attempt idempotency key."""
    now = 1000
    monkeypatch.setattr(staging, "time", lambda: now)
    unit = staging.create_run(
        "brain", "staged", message={"kind": "url_discovery", "payload": {}}, discovery=True,
    )
    keys = []
    crawler = MagicMock()

    def crawl(request):
        keys.append(request.idempotency_key)
        if len(keys) == 1:
            raise CrawlerTimeoutError("Timed out waiting for crawl cleanup")
        raise CrawlerFailedError("Crawl ended with status cancelled")

    crawler.crawl_pages.side_effect = crawl
    bound = SimpleNamespace(request=SimpleNamespace(
        id=unit, headers={"staged_ingestion_root": "staged"},
    ))
    args = {"brain_id": "brain", "url": "https://example.com", "max_pages": 250}

    with patch("src.core.instances.crawler_adapter", crawler):
        with pytest.raises(CrawlerTimeoutError):
            ingestion_mod.ingest_url.run.__func__(bound, args)
        first = cancellation.load_run("brain", "staged")
        assert first["units"][unit]["failures"] == 1
        assert first["units"][unit]["state"] == "pending"
        assert staging.crawl_attempt_idempotency_key(unit, "brain", "staged", unit) == f"{unit}:1"
        now += staging.DISPATCH_RETRY_SECONDS
        with pytest.raises(CrawlerFailedError, match="cancelled"):
            ingestion_mod.ingest_url.run.__func__(bound, args)

    assert keys == [f"{unit}:0", f"{unit}:1"]
    second = cancellation.load_run("brain", "staged")
    assert second["units"][unit]["failures"] == 2


@pytest.mark.usefixtures("run")
def test_staged_sync_retry_uses_a_new_idempotency_key_after_cancellation(monkeypatch):
    """Retry a cancelled staged source-sync crawl with a fresh idempotency key."""
    now = 1000
    monkeypatch.setattr(staging, "time", lambda: now)
    unit = staging.create_run(
        "brain", "staged", message={"kind": "url_discovery", "payload": {}}, discovery=True,
    )
    keys = []

    def plan_sync(_brain_id, _import_id, args, _crawler, **_kwargs):
        keys.append(args["crawl_idempotency_key"])
        if len(keys) == 1:
            raise CrawlerTimeoutError("Timed out waiting for crawl cleanup")
        raise CrawlerFailedError("Crawl ended with status cancelled")

    monkeypatch.setattr("src.core.saving.url_sync.plan_sync", plan_sync)
    bound = SimpleNamespace(request=SimpleNamespace(
        id=unit, headers={"staged_ingestion_root": "staged"},
    ))
    args = {
        "brain_id": "brain", "url": "https://example.com", "max_pages": 250, "sync": True,
    }

    with pytest.raises(CrawlerTimeoutError):
        ingestion_mod.ingest_url.run.__func__(bound, args)
    first = cancellation.load_run("brain", "staged")
    assert first["units"][unit]["failures"] == 1
    now += staging.DISPATCH_RETRY_SECONDS
    with pytest.raises(CrawlerFailedError, match="cancelled"):
        ingestion_mod.ingest_url.run.__func__(bound, args)

    assert keys == ["staged:0", "staged:1"]
