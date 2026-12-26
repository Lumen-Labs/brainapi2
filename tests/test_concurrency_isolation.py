import asyncio
import threading
import time
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.services.api.concurrency import (
    ConcurrencyLimitMiddleware,
    reset_inflight_gates,
)
from src.services.api.readiness import (
    mark_loop_tick,
    start_loop_heartbeat,
    stop_loop_heartbeat,
)
from src.services.api.routes.public import public_router


def _probe_app() -> FastAPI:
    app = FastAPI()
    app.include_router(public_router)
    return app


def test_health_and_ready_stay_responsive_during_slow_handler():
    app = _probe_app()
    started = threading.Event()
    release = threading.Event()

    @app.get("/retrieve/slow")
    def slow_retrieve():
        started.set()
        assert release.wait(5)
        return {"ok": True}

    async def check():
        with patch("src.services.api.routes.public.probe_data_store"):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                slow = asyncio.create_task(client.get("/retrieve/slow"))
                try:
                    assert await asyncio.to_thread(started.wait, 2)
                    health = await asyncio.wait_for(client.get("/health"), timeout=1)
                    ready = await asyncio.wait_for(client.get("/ready"), timeout=1)
                    assert health.status_code == 200
                    assert ready.status_code == 200
                    assert not slow.done()
                finally:
                    release.set()
                    response = await slow
                assert response.status_code == 200

    asyncio.run(check())


def test_ingest_backpressure_does_not_starve_retrieval(monkeypatch):
    monkeypatch.setenv("API_INGEST_MAX_INFLIGHT", "1")
    monkeypatch.setenv("API_RETRIEVAL_MAX_INFLIGHT", "4")
    monkeypatch.setenv("API_BACKPRESSURE_RETRY_AFTER", "2")
    reset_inflight_gates()

    app = FastAPI()
    app.add_middleware(ConcurrencyLimitMiddleware)
    started = threading.Event()
    release = threading.Event()

    @app.post("/ingest/")
    def ingest():
        started.set()
        assert release.wait(5)
        return {"accepted": True}

    @app.post("/retrieve/context")
    def retrieve():
        return {"hits": []}

    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = asyncio.create_task(client.post("/ingest/"))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                saturated = await client.post("/ingest/")
                retrieval = await asyncio.wait_for(
                    client.post("/retrieve/context"), timeout=1
                )
                assert saturated.status_code == 503
                assert saturated.headers["Retry-After"] == "2"
                assert retrieval.status_code == 200
                assert not first.done()
            finally:
                release.set()
                accepted = await first
            assert accepted.status_code == 200

    try:
        asyncio.run(check())
    finally:
        reset_inflight_gates()


def test_ready_returns_503_when_database_ping_fails():
    app = _probe_app()
    with patch(
        "src.services.api.routes.public.probe_data_store",
        side_effect=RuntimeError("db down"),
    ):
        response = TestClient(app).get("/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_ready_returns_503_when_database_ping_times_out(monkeypatch):
    monkeypatch.setenv("API_READY_TIMEOUT_SECONDS", "0.2")
    app = _probe_app()

    def slow_probe():
        time.sleep(1)

    with patch("src.services.api.routes.public.probe_data_store", side_effect=slow_probe):
        started = time.monotonic()
        response = TestClient(app).get("/ready")
        elapsed = time.monotonic() - started
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert elapsed < 0.9


def test_ready_returns_503_when_event_loop_is_lagging(monkeypatch):
    monkeypatch.setenv("API_READY_LOOP_LAG_SECONDS", "0.2")
    app = _probe_app()

    async def check():
        start_loop_heartbeat()
        try:
            mark_loop_tick()
            time.sleep(0.35)
            with patch("src.services.api.routes.public.probe_data_store"):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client:
                    response = await client.get("/ready")
            assert response.status_code == 503
            assert response.json()["status"] == "degraded"
        finally:
            stop_loop_heartbeat()

    asyncio.run(check())
