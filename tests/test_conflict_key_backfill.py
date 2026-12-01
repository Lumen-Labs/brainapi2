from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.constants.data import Brain
from src.core.saving.conflict_key_backfill import (
    backfill_status_for,
    maybe_enqueue_on_conflict_detect_enable,
    run_conflict_key_backfill,
)
from src.services.api.errors import install_error_handlers
from src.services.api.middlewares.auth import BrainPATMiddleware
from src.services.api.routes.system import system_router
from test_brain_settings import FakeBrainStore


class FakeGraph:
    def __init__(self, node_counts: list[int], rel_counts: list[int]):
        self.node_counts = list(node_counts)
        self.rel_counts = list(rel_counts)
        self.calls: list[dict] = []

    def backfill_conflict_keys(self, brain_id, *, batch_size=500, max_batches=None):
        self.calls.append(
            {
                "brain_id": brain_id,
                "batch_size": batch_size,
                "max_batches": max_batches,
            }
        )
        nodes = self.node_counts.pop(0) if self.node_counts else 0
        rels = self.rel_counts.pop(0) if self.rel_counts else 0
        return {"nodes": nodes, "relationships": rels, "batches": 1}


class GraphAdapterShim:
    def __init__(self, graph):
        self.graph = graph


def test_job_fills_keys_over_multiple_batches():
    store = FakeBrainStore([Brain(name_key="demo")])
    graph = FakeGraph([2, 2, 0], [2, 1, 0])
    summary = run_conflict_key_backfill(
        graph, store, "demo", batch_size=2, max_batches=None
    )
    assert summary["nodes"] == 4
    assert summary["relationships"] == 3
    assert summary["batches"] == 3
    assert summary["status"] == "done"
    assert store.get_brain("demo").conflict_keys_backfill == "done"
    assert len(graph.calls) == 3
    assert all(call["max_batches"] == 1 for call in graph.calls)
    assert all(call["batch_size"] == 2 for call in graph.calls)


def test_job_is_idempotent_on_rerun():
    store = FakeBrainStore(
        [Brain(name_key="demo", conflict_keys_backfill="done")]
    )
    graph = FakeGraph([], [])
    first = run_conflict_key_backfill(graph, store, "demo", max_batches=5)
    assert first["nodes"] == 0
    assert first["relationships"] == 0
    assert first["status"] == "done"
    second = run_conflict_key_backfill(graph, store, "demo", max_batches=5)
    assert second["nodes"] == 0
    assert second["status"] == "done"
    assert store.get_brain("demo").conflict_keys_backfill == "done"


def test_job_resumes_after_interruption_and_persists_marker():
    store = FakeBrainStore([Brain(name_key="demo")])
    graph = FakeGraph([2, 2, 0], [2, 0, 0])
    interrupted = run_conflict_key_backfill(
        graph, store, "demo", batch_size=2, max_batches=1
    )
    assert interrupted["status"] == "running"
    assert interrupted["nodes"] == 2
    assert store.get_brain("demo").conflict_keys_backfill == "running"
    resumed = run_conflict_key_backfill(
        graph, store, "demo", batch_size=2, max_batches=None
    )
    assert resumed["status"] == "done"
    assert resumed["nodes"] == 2
    assert store.get_brain("demo").conflict_keys_backfill == "done"
    assert backfill_status_for(store.get_brain("demo")) == "done"


def test_job_marks_done_when_graph_has_no_stored_keys():
    store = FakeBrainStore([Brain(name_key="demo")])
    summary = run_conflict_key_backfill(object(), store, "demo")
    assert summary["status"] == "done"
    assert summary["batches"] == 0
    assert store.get_brain("demo").conflict_keys_backfill == "done"


def test_job_uses_inner_graph_client():
    store = FakeBrainStore([Brain(name_key="demo")])
    inner = FakeGraph([0], [0])
    summary = run_conflict_key_backfill(GraphAdapterShim(inner), store, "demo")
    assert summary["status"] == "done"
    assert inner.calls


def test_maybe_enqueue_only_on_enable_when_not_done():
    pending = Brain(name_key="demo", conflict_keys_backfill="pending")
    done = Brain(name_key="demo", conflict_keys_backfill="done")
    with patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="t1",
    ) as enqueue:
        assert maybe_enqueue_on_conflict_detect_enable(pending, "off", "scan") == "t1"
        enqueue.assert_called_once_with("demo")
        enqueue.reset_mock()
        assert maybe_enqueue_on_conflict_detect_enable(pending, "scan", "scan_llm") is None
        enqueue.assert_not_called()
        assert maybe_enqueue_on_conflict_detect_enable(pending, "off", "off") is None
        enqueue.assert_not_called()
        assert maybe_enqueue_on_conflict_detect_enable(done, "off", "scan") is None
        enqueue.assert_not_called()


def test_system_backfill_route_requires_system_pat_and_enqueues():
    import os

    store = FakeBrainStore([Brain(name_key="demo", pat="brain-pat")])
    app = FastAPI()
    install_error_handlers(app)
    app.add_middleware(BrainPATMiddleware)
    app.include_router(system_router)
    with patch.dict(os.environ, {"BRAINPAT_TOKEN": "system-token"}), patch(
        "src.services.api.controllers.system.data_adapter", store
    ), patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="task-123",
    ) as enqueue:
        client = TestClient(app)
        missing = client.post("/system/brains/demo/backfill-conflict-keys")
        assert missing.status_code == 401
        brain_pat = client.post(
            "/system/brains/demo/backfill-conflict-keys",
            headers={"BrainPAT": "brain-pat"},
        )
        assert brain_pat.status_code == 401
        accepted = client.post(
            "/system/brains/demo/backfill-conflict-keys",
            headers={"BrainPAT": "system-token"},
        )
        assert accepted.status_code == 202, accepted.text
        body = accepted.json()
        assert body["task_id"] == "task-123"
        assert body["brain_id"] == "demo"
        assert body["backfill_status"] == "pending"
        enqueue.assert_called_once_with("demo")


def test_system_backfill_route_404_for_missing_brain():
    import os

    store = FakeBrainStore([])
    app = FastAPI()
    install_error_handlers(app)
    app.add_middleware(BrainPATMiddleware)
    app.include_router(system_router)
    with patch.dict(os.environ, {"BRAINPAT_TOKEN": "system-token"}), patch(
        "src.services.api.controllers.system.data_adapter", store
    ):
        response = TestClient(app).post(
            "/system/brains/missing/backfill-conflict-keys",
            headers={"BrainPAT": "system-token"},
        )
    assert response.status_code == 404


def test_celery_route_registers_backfill_task():
    from src.workers.app import TASK_ROUTES

    assert (
        TASK_ROUTES["src.workers.tasks.conflicts.backfill_conflict_keys"]["queue"]
        == "conflict_scan"
    )


def test_ensure_database_does_not_run_conflict_key_backfill():
    from src.lib.neo4j.client import (
        Neo4jClient,
        reset_conflict_key_index_cache,
        reset_validity_index_cache,
    )

    reset_validity_index_cache()
    reset_conflict_key_index_cache()

    class _Driver:
        def __init__(self):
            self.calls = []

        def execute_query(self, query, parameters_=None, database_=None):
            self.calls.append((query, dict(parameters_ or {}), database_))

            class _Result:
                records = []

            return _Result()

    client = Neo4jClient.__new__(Neo4jClient)
    client.driver = _Driver()
    client._verify_database_accessible = MagicMock(return_value=True)
    client.ensure_database("braina")
    joined = "\n".join(query for query, _p, _d in client.driver.calls)
    assert "n['name_key'] IS NULL" not in joined
    assert "r['pred_key'] IS NULL" not in joined
    client.backfill_conflict_keys = MagicMock(
        return_value={"nodes": 1, "relationships": 1, "batches": 1}
    )
    client.ensure_database("braina")
    client.backfill_conflict_keys.assert_not_called()


def test_cli_runs_until_done_or_returns_2_when_interrupted():
    from scripts.backfill_conflict_keys import main

    done_store = FakeBrainStore([Brain(name_key="demo")])
    with patch(
        "scripts.backfill_conflict_keys._adapters",
        return_value=(done_store, FakeGraph([0], [0])),
    ):
        assert main(["--brain-id", "demo"]) == 0
    assert done_store.get_brain("demo").conflict_keys_backfill == "done"

    interrupted_store = FakeBrainStore([Brain(name_key="demo")])
    with patch(
        "scripts.backfill_conflict_keys._adapters",
        return_value=(interrupted_store, FakeGraph([2], [2])),
    ):
        assert main(["--brain-id", "demo", "--max-batches", "1"]) == 2
    assert interrupted_store.get_brain("demo").conflict_keys_backfill == "running"


def test_cli_enqueue_prints_task_id():
    from scripts.backfill_conflict_keys import main

    with patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="task-cli",
    ) as enqueue:
        assert main(["--brain-id", "demo", "--enqueue"]) == 0
        enqueue.assert_called_once_with("demo")


def test_put_settings_succeeds_when_enqueue_fails():
    from fastapi import Request

    from src.services.api.routes.retrieve import retrieve_router

    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    app = FastAPI()
    install_error_handlers(app)

    @app.middleware("http")
    async def inject_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        return await call_next(request)

    app.include_router(retrieve_router)
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        side_effect=RuntimeError("broker down"),
    ):
        updated = TestClient(app).put(
            "/retrieve/settings", json={"conflict_detect": "scan"}
        )
    assert updated.status_code == 200, updated.text
    assert updated.json()["conflict_detect"] == "scan"
    assert store.get_brain("demo").conflict_detect == "scan"
