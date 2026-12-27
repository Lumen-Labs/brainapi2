"""Staged publication integration using an isolated Mongo database."""

import os
import subprocess
import sys
from uuid import uuid4

import pytest
from pymongo import MongoClient

from src.adapters.data import DataAdapter
from src.constants.data import TextChunk
from src.core.saving import (
    ingest_access_gate,
    ingest_cancellation,
    ingest_runtime,
    ingest_staged_input,
    ingest_staged_output,
    ingest_staging,
    ingest_worker,
)


@pytest.mark.parametrize("mode", ["keep_saved", "rollback"])
def test_cancel_staged_run_with_durable_mongo_storage(mode, monkeypatch, tmp_path):
    uri = os.getenv("INGEST_TEST_MONGO_URI")
    if not uri:
        pytest.skip("Set INGEST_TEST_MONGO_URI to run the Mongo staging integration")
    client = MongoClient(uri, serverSelectionTimeoutMS=3000)
    brain = f"ingest_test_{uuid4().hex}"
    database = client[brain]
    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setattr(ingest_cancellation, "_runs", lambda _: database.ingest_runs)
    monkeypatch.setattr(ingest_cancellation, "_graph_touches", lambda _: database.ingest_graph_touches)
    monkeypatch.setattr(ingest_access_gate, "_gates", lambda _: database.ingest_access_gates)
    monkeypatch.setattr(ingest_staged_output, "collection", lambda *_: database.ingest_staged_outputs)
    monkeypatch.setattr(ingest_staged_input, "collection", lambda *_: database.ingest_staged_inputs)

    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient
    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import tasks

    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setattr(tasks.cache_adapter, "get_task", lambda *args, **kwargs: None)

    def brain_from_request(request: Request):
        return request.headers["X-Brain-ID"]

    app = FastAPI()
    app.include_router(tasks.tasks_router)
    app.dependency_overrides[get_brain_id] = brain_from_request
    api = TestClient(app, headers={"X-Brain-ID": brain})
    other = f"{brain}_other"
    monkeypatch.setattr(ingest_cancellation, "_runs", lambda key: client[key].ingest_runs)
    monkeypatch.setattr(ingest_cancellation, "_graph_touches", lambda key: client[key].ingest_graph_touches)

    class DataClient:
        def get_collection(self, name, database):
            return client[database][name]

    adapter = DataAdapter()
    adapter.add_client(DataClient())
    try:
        database.text_chunks.insert_one({"_id": "shared", "text": "already present"})
        ingest_staging.create_batch_run(brain, "root", [{"payload": {}}, {"payload": {}}])
        [(first, _), (second, _)] = ingest_staging.pending_dispatches(brain, "root")
        assert ingest_worker.execute_staged_unit(
            brain, "root", first,
            lambda: adapter.save_text_chunk(TextChunk(id="staged", text="new data"), brain),
        )
        assert database.text_chunks.count_documents({}) == 1
        assert api.get("/tasks/root").json()["cancellation_modes"] == ["keep_saved", "rollback"]
        unauthorized = api.post("/tasks/root/cancel", json={"mode": mode}, headers={"X-Brain-ID": other})
        assert unauthorized.status_code == 404
        accepted = api.post("/tasks/root/cancel", json={"mode": mode})
        assert accepted.status_code == 202
        assert accepted.json()["status"] == "cancelling"
        assert ingest_staging.claim_unit(brain, "root", second) is None

        # Simulate a publisher dying after persisting the reservation.
        assert ingest_access_gate.reserve_publication(brain, "root")
        code = (
            "import fcntl, os, sys; "
            "lock = open(sys.argv[1], 'a'); "
            "fcntl.flock(lock, fcntl.LOCK_EX); "
            "os._exit(7)"
        )
        import hashlib

        lock_path = tmp_path / hashlib.sha256(brain.encode()).hexdigest()
        interrupted = subprocess.run([sys.executable, "-c", code, str(lock_path)], check=False)
        assert interrupted.returncode == 7
        with pytest.raises(ingest_access_gate.BrainPublicationBusy), ingest_access_gate.brain_access(brain):
            pytest.fail("The durable reservation must survive publisher exit")

        ingest_runtime.recover_brain(brain, adapter.data, None, None)
        assert api.get("/tasks/root").json()["status"] == "cancelled"
        assert database.ingest_staged_outputs.count_documents({"import_id": "root"}) == 0
        root = database.ingest_runs.find_one({"_id": "root"})
        assert all("message" not in unit for unit in root["units"].values())
        assert database.text_chunks.find_one({"_id": "shared"})["text"] == "already present"
        assert bool(database.text_chunks.find_one({"_id": "staged"})) == (mode == "keep_saved")
        with ingest_access_gate.brain_access(brain):
            pass
    finally:
        client.drop_database(brain)
        client.close()


def test_large_docling_file_uses_durable_input_and_discards_it_on_cancel(monkeypatch, tmp_path):
    import base64
    from unittest.mock import Mock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.services.api.dependencies import get_brain_id
    from src.services.api.routes import ingest

    uri = os.getenv("INGEST_TEST_MONGO_URI")
    if not uri:
        pytest.skip("Set INGEST_TEST_MONGO_URI to run the Mongo staging integration")
    client = MongoClient(uri, serverSelectionTimeoutMS=3000)
    brain = f"ingest_test_{uuid4().hex}"
    database = client[brain]
    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setenv("STAGED_ENRICHMENT_ENABLED", "1")
    monkeypatch.setenv("STAGED_UPLOAD_MAX_BYTES", str(32 * 1024 * 1024))
    monkeypatch.setattr(ingest.config, "ocr_mode", "docling")
    monkeypatch.setattr(ingest, "set_ingestion_task_status", Mock())
    monkeypatch.setattr(ingest_cancellation, "_runs", lambda _: database.ingest_runs)
    monkeypatch.setattr(ingest_cancellation, "_graph_touches", lambda _: database.ingest_graph_touches)
    monkeypatch.setattr(ingest_access_gate, "_gates", lambda _: database.ingest_access_gates)
    monkeypatch.setattr(ingest_staged_output, "collection", lambda *_: database.ingest_staged_outputs)
    monkeypatch.setattr(ingest_staged_input, "collection", lambda *_: database.ingest_staged_inputs)
    dispatch = Mock()
    monkeypatch.setattr(ingest_worker, "dispatch_staged_source", dispatch)

    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.dependency_overrides[get_brain_id] = lambda: brain
    file = b"x" * (13 * 1024 * 1024)
    try:
        response = TestClient(app).post("/ingest/file", files={"file": ("large.pdf", file)})
        assert response.status_code == 202
        root = response.json()["task_id"]
        [(unit_id, message)] = ingest_staging.pending_dispatches(brain, root)
        dispatch.assert_called_once_with(brain, root, unit_id)
        payload = message["payload"]
        assert not payload["content_b64"]
        assert payload["content_parts"] > 1
        assert base64.b64decode(ingest_staged_input.load_file(brain, root, payload["content_parts"])) == file

        ingest_cancellation.request_cancellation(brain, root, "rollback")
        ingest_runtime.recover_brain(brain, None, None, None)
        assert database.ingest_runs.find_one({"_id": root})["status"] == "cancelled"
        assert database.ingest_staged_inputs.count_documents({"import_id": root}) == 0

        ingest_staging.create_run(brain, "interrupted", upload_deadline=1)
        ingest_staged_input.save_file(brain, "interrupted", "cGFydGlhbA==")
        ingest_runtime.recover_brain(brain, None, None, None)
        assert database.ingest_runs.find_one({"_id": "interrupted"})["status"] == "failed"
        assert database.ingest_staged_inputs.count_documents({"import_id": "interrupted"}) == 0
    finally:
        client.drop_database(brain)
        client.close()


def test_text_batch_pat_to_one_publication_and_retry_subset(monkeypatch, tmp_path):
    """Real Mongo, staging ledger, text task wrapper, flock and publisher; no model/broker."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    from src.services.api.middlewares import auth
    from src.services.api.middlewares.ingest_publication import (
        IngestPublicationMiddleware,
    )
    from src.services.api.routes import ingest, tasks
    from src.workers.tasks import ingestion

    uri = os.getenv("INGEST_TEST_MONGO_URI")
    if not uri:
        pytest.skip("Set INGEST_TEST_MONGO_URI for the isolated batch publication test")
    client = MongoClient(uri, serverSelectionTimeoutMS=3000)
    brain = f"batch{uuid4().hex}"
    db = client[brain]
    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.delenv("STAGED_ENRICHMENT_ENABLED", raising=False)
    monkeypatch.setattr(ingest_cancellation, "_runs", lambda key: client[key].ingest_runs)
    monkeypatch.setattr(ingest_cancellation, "_graph_touches", lambda key: client[key].ingest_graph_touches)
    monkeypatch.setattr(ingest_access_gate, "_gates", lambda key: client[key].ingest_access_gates)
    monkeypatch.setattr(ingest_staged_output, "collection", lambda key, name: client[key][name])
    monkeypatch.setattr(ingest_staged_input, "collection", lambda key, name: client[key][name])
    monkeypatch.setattr(tasks.cache_adapter, "get_task", lambda *a, **k: None)

    def fake_cache(key, brain_id):
        return {f"brainpat:{brain}": "synthetic-pat", f"brainpat-scopes:{brain}": "[]"}.get(key)
    monkeypatch.setattr(auth.cache_adapter, "get", fake_cache)
    monkeypatch.setattr(auth.data_adapter, "get_brain", lambda name_key: None)
    app = FastAPI()
    app.include_router(ingest.ingest_router)
    app.include_router(tasks.tasks_router)
    app.add_middleware(IngestPublicationMiddleware)
    app.add_middleware(auth.BrainPATMiddleware)

    @app.middleware("http")
    async def identify(request: Request, call_next):
        request.state.brain_id = request.headers.get("X-Brain-ID")
        return await call_next(request)

    api = TestClient(app, headers={"X-Brain-ID": brain, "BrainPAT": "synthetic-pat"})
    adapter = DataAdapter()
    adapter.add_client(SimpleNamespace(get_collection=lambda name, database: client[database][name]))
    def process(task, args, *, staged):
        assert staged and args["brain_id"] == brain
        doc = args["meta_keys"]["source_id"]
        # Also prove writes captured before failure do not go live.
        adapter.save_text_chunk(TextChunk(id=doc, text=args["data"]["text_data"]), brain)
        if args["data"]["text_data"] == "fail":
            raise ValueError("synthetic extraction error")

    monkeypatch.setattr(ingestion, "_ingest_data", process)
    deliveries = []
    def enqueue(args, task_id, headers):
        deliveries.append((args, task_id, headers))
    monkeypatch.setattr(ingestion.ingest_data, "apply_async", enqueue)

    def enqueue_reference(name, kwargs=None, task_id=None, headers=None, **_ignored):
        from src.core.saving.ingest_worker import _load_staged_message

        message = _load_staged_message(kwargs["brain_id"], kwargs["root_id"], kwargs["unit_id"])
        payload = {**message["payload"], "brain_id": kwargs["brain_id"]}
        deliveries.append(([payload], task_id, headers))

    monkeypatch.setattr(
        "src.workers.app.ingestion_app.send_task",
        enqueue_reference,
    )
    real_gate = ingest_access_gate.publication_gate
    publications = []
    @contextmanager
    def counted(brain_id, root_id):
        with real_gate(brain_id, root_id):
            publications.append(root_id)
            yield
    monkeypatch.setattr(ingest_access_gate, "publication_gate", counted)
    monkeypatch.setattr(ingest_staging, "DISPATCH_RETRY_SECONDS", 0)

    def recover():
        ingest_runtime.recover_brain(brain, adapter.data, None, None)

    def process_deliveries():
        while deliveries:
            args, task_id, headers = deliveries.pop(0)
            ingestion.ingest_data.push_request(id=task_id, headers=headers)
            try:
                if args[0]["data"]["text_data"] == "fail":
                    with pytest.raises(ValueError, match="synthetic extraction error"):
                        ingestion.ingest_data.run(*args)
                else:
                    ingestion.ingest_data.run(*args)
            finally:
                ingestion.ingest_data.pop_request()

    try:
        docs = [{"source_id": key, "text": value}
                for key, value in [("A", "first"), ("B", "fail"), ("C", "last")]]
        payload = {"documents": docs, "skip_enrichment": True}
        assert api.post("/ingest/batch", json=payload, headers={"BrainPAT": "invalid"}).status_code == 401
        accepted = api.post("/ingest/batch", json=payload)
        assert accepted.status_code == 202
        task = accepted.json()["task_id"]
        for _ in range(ingest_staging.MAX_UNIT_FAILURES):
            recover()
            process_deliveries()
        assert db.text_chunks.count_documents({}) == 0
        assert api.get("/tasks/" + task, headers={"X-Brain-ID": brain + "other"}).status_code == 401
        recover()
        recover()  # another reconciliation must not publish the same root again
        status = api.get("/tasks/" + task).json()
        assert publications == [task]
        assert status["status"] == "partial_failed"
        assert [i["status"] for i in status["items"]] == ["published", "failed", "published"]
        assert {d["_id"] for d in db.text_chunks.find()} == {"A", "C"}
        [retry] = [docs[i["index"]] for i in status["items"] if i["status"] == "failed"]
        retry = {**retry, "text": "recovered"}
        new = api.post("/ingest/batch", json={**payload, "documents": [retry]}).json()["task_id"]
        recover()
        process_deliveries()
        recover()
        assert api.get("/tasks/" + new).json()["status"] == "completed"
        assert publications == [task, new]
        assert {d["_id"] for d in db.text_chunks.find()} == {"A", "B", "C"}
    finally:
        client.drop_database(brain)
        client.close()
