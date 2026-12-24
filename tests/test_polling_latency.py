"""Slow task storage must not block other requests on the API event loop."""
import asyncio
import threading

import httpx
import pytest
from fastapi import FastAPI

from src.services.api.routes import tasks


@pytest.mark.parametrize("endpoint", ["/tasks/", "/tasks/abc"])
def test_polling_does_not_block_health(monkeypatch, endpoint):
    app = FastAPI()
    app.include_router(tasks.tasks_router)
    app.dependency_overrides[tasks.get_brain_id] = lambda: "test"
    started = threading.Event()
    release = threading.Event()

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return []

    monkeypatch.setattr(tasks.cache_adapter, "get_task_keys", slow)
    monkeypatch.setattr(tasks.cache_adapter, "get_task", slow)
    monkeypatch.setattr(tasks, "_polled_task_state", lambda *_: {"status": "completed"})

    @app.get("/health")
    async def health():
        return {"ok": True}

    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            poll = asyncio.create_task(client.get(endpoint))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert (await client.get("/health")).status_code == 200
                assert not poll.done()
            finally:
                release.set()
                response = await poll
            assert response.status_code == 200

    asyncio.run(check())
