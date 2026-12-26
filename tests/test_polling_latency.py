"""Slow task storage must not block other requests on the API event loop."""
import asyncio
import hashlib
import hmac
import threading
import time
from unittest.mock import DEFAULT, Mock

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.core.saving import ingest_manifest, pipeline_store
from src.services.api.controllers import search
from src.services.api.routes import retrieve, tasks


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


def _token(action):
    stamp = str(int(time.time()))
    message = f"ingest-control:importer:abc:{action}:{stamp}".encode()
    return f"{stamp}.{hmac.new(b'test', message, hashlib.sha256).hexdigest()}"


@pytest.fixture
def progressive_api(monkeypatch):
    monkeypatch.setenv("USAGE_CONTEXT_SECRET", "test")
    app = FastAPI()
    app.include_router(tasks.tasks_router)
    app.include_router(retrieve.retrieve_router)

    def brain_id(request: Request):
        return "reader" if request.url.path.startswith("/retrieve/") else "importer"

    app.dependency_overrides[tasks.get_brain_id] = brain_id
    events = Mock()
    events.find.return_value.sort.return_value.limit.return_value = [{"_id": "next"}]
    monkeypatch.setattr(pipeline_store, "collection", lambda *_: events)
    return app, events


@pytest.mark.parametrize("operation", ["usage", "ack", "snapshot", "dispatch", "activity"])
def test_slow_ingest_does_not_delay_evidence(monkeypatch, progressive_api, operation):
    app, events = progressive_api
    data = Mock(spec=["search_evidence"])
    data.search_evidence.return_value = [("chapter", "Hibernation means slowing down during winter.")]
    monkeypatch.setattr(search.config, "search_enabled", True)
    monkeypatch.setattr(search.config, "data_db", "postgresql")
    monkeypatch.setattr(search.data_adapter, "data", data)

    started = threading.Event()
    release = threading.Event()

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return DEFAULT

    snapshot = Mock(return_value={"sections": []})
    monkeypatch.setattr(ingest_manifest, "manifest_snapshot", snapshot)
    dispatch = Mock()
    monkeypatch.setattr(ingest_manifest, "dispatch_sections", dispatch)
    blocked = {
        "usage": events.find,
        "ack": events.update_many,
        "snapshot": snapshot,
        "dispatch": dispatch,
        "activity": snapshot,
    }
    blocked[operation].side_effect = slow

    async def poll(client):
        if operation == "activity":
            return await client.get("/tasks/abc/activity")
        if operation in ("usage", "ack"):
            body = {"token": _token("usage")}
            if operation == "ack":
                body["ack_ids"] = ["previous"]
            return await client.post("/tasks/abc/usage", json=body)
        return await client.post(
            "/tasks/abc/control",
            json={"action": operation, "token": _token(operation), "section_ids": ["one"]},
        )

    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            pending = asyncio.create_task(poll(client))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                response = await client.post(
                    "/retrieve/search", json={"query": "hibernation", "mode": "evidence"}
                )
                assert response.status_code == 200
                assert response.json()["hits"][0]["id"] == "chapter"
                data.search_evidence.assert_called_once_with(["hibernation"], "reader")
                assert not pending.done()
            finally:
                release.set()
                result = await pending
            assert result.status_code == 200
            if operation in ("usage", "ack"):
                assert result.json() == {"events": [{"id": "next"}], "next_offset": None}
                events.find.assert_called_once_with({"operation_id": "abc", "exported": {"$ne": True}})
            if operation == "ack":
                events.update_many.assert_called_once_with(
                    {"operation_id": "abc", "_id": {"$in": ["previous"]}},
                    {"$set": {"exported": True}},
                )

    asyncio.run(check())


def test_control_and_usage_reject_untrusted_or_oversized_requests(progressive_api):
    app, events = progressive_api
    with TestClient(app) as client:
        for route, action, field in (
            ("control", "dispatch", "section_ids"),
            ("usage", "usage", "ack_ids"),
        ):
            path = f"/tasks/abc/{route}"
            assert client.post(path, json={"action": action, "token": _token("snapshot")}).status_code == 403
            for ids in (["id"] * 101, ["id", 1], "id"):
                body = {"action": action, "token": _token(action), field: ids}
                assert client.post(path, json=body).status_code == 422
    assert not events.mock_calls


def test_usage_always_drains_first_unexported_page(progressive_api):
    app, events = progressive_api
    events.find.return_value.sort.return_value.limit.side_effect = [
        [{"_id": str(i)} for i in range(100)], [{"_id": "last"}],
    ]
    with TestClient(app) as client:
        token = _token("usage")
        first = client.post("/tasks/abc/usage", json={"token": token, "offset": 700}).json()
        assert first["next_offset"] == 0
        ids = [row["id"] for row in first["events"]]
        assert ids == [str(i) for i in range(100)]
        final = client.post("/tasks/abc/usage", json={"token": token, "ack_ids": ids}).json()
        assert final == {"events": [{"id": "last"}], "next_offset": None}
    events.update_many.assert_called_once_with(
        {"operation_id": "abc", "_id": {"$in": ids}}, {"$set": {"exported": True}}
    )
