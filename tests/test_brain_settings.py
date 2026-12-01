import os
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.constants.conflicts import (
    CONFLICT_DETECT_LARGE_BRAIN_WARNING,
    conflict_detect_large_brain_warning,
    parse_conflict_detect_mode,
)
from src.constants.data import Brain
from src.core.auth.scopes import (
    CONFLICTS_LLM_PERMISSION_DENIED,
    CONFLICTS_LLM_SCOPE,
    SCAN_LLM_HOST_DENIED,
)
from src.core.saving.conflicts import (
    ingest_conflict_detect_warning,
    invalidate_brain_conflict_detect_cache,
    reset_brain_conflict_detect_cache,
)
from src.services.api.errors import install_error_handlers
from src.services.api.middlewares.auth import BrainPATMiddleware
from src.services.api.routes.retrieve import retrieve_router
from src.services.mcp.conflicts import read_brain_settings, update_brain_settings_tool


class FakeBrainStore:
    def __init__(self, brains: list[Brain]):
        self.brains = {brain.name_key: brain for brain in brains}

    def get_brain(self, name_key: str):
        return self.brains.get(name_key)

    def update_brain_settings(self, name_key: str, *, conflict_detect: str) -> Brain:
        mode = parse_conflict_detect_mode(conflict_detect)
        brain = self.brains.get(name_key)
        if brain is None:
            raise KeyError(name_key)
        updated = brain.model_copy(update={"conflict_detect": mode})
        self.brains[name_key] = updated
        return updated

    def set_conflict_keys_backfill(self, name_key: str, *, status: str) -> Brain:
        from src.constants.conflicts import parse_conflict_keys_backfill

        marker = parse_conflict_keys_backfill(status)
        brain = self.brains.get(name_key)
        if brain is None:
            raise KeyError(name_key)
        updated = brain.model_copy(update={"conflict_keys_backfill": marker})
        self.brains[name_key] = updated
        return updated


def _enqueue_patch():
    return patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="backfill-task",
    )


class FakeGraph:
    def __init__(self, total: int):
        self.total = total
        self.calls = 0

    def search_relationships(self, brain_id, limit=10, skip=0):
        self.calls += 1
        return type("Result", (), {"total": self.total, "results": []})()


def test_brain_conflict_detect_defaults_off():
    brain = Brain(name_key="demo")
    assert brain.conflict_detect == "off"
    assert brain.conflict_keys_backfill == "pending"
    missing = Brain.model_validate({"name_key": "legacy", "pat": "x"})
    assert missing.conflict_detect == "off"
    assert missing.conflict_keys_backfill == "pending"
    invalid = Brain.model_validate(
        {"name_key": "legacy", "pat": "x", "conflict_detect": "always"}
    )
    assert invalid.conflict_detect == "off"


def test_get_and_put_settings():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    app = FastAPI()
    install_error_handlers(app)

    @app.middleware("http")
    async def inject_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        request.state.principal = "brainpat:demo"
        request.state.scopes = ["brainapi"]
        return await call_next(request)

    app.include_router(retrieve_router)
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), _enqueue_patch():
        client = TestClient(app)
        listed = client.get("/retrieve/settings")
        assert listed.status_code == 200, listed.text
        body = listed.json()
        assert body["brain_id"] == "demo"
        assert body["conflict_detect"] == "off"
        assert body["backfill_status"] == "pending"

        updated = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan"}
        )
        assert updated.status_code == 200, updated.text
        assert updated.json()["conflict_detect"] == "scan"
        assert updated.json()["backfill_status"] == "pending"
        assert store.get_brain("demo").conflict_detect == "scan"

        denied = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan_llm"}
        )
        assert denied.status_code == 403, denied.text
        assert denied.json()["detail"] == "conflicts-llm scope is required"
        assert denied.json()["error"]["code"] == CONFLICTS_LLM_PERMISSION_DENIED
        assert store.get_brain("demo").conflict_detect == "scan"

        off = client.put("/retrieve/settings", json={"conflict_detect": "off"})
        assert off.status_code == 200
        assert off.json()["conflict_detect"] == "off"
        assert "warning" not in off.json()


def test_put_settings_rejects_invalid_mode():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    app = FastAPI()
    install_error_handlers(app)

    @app.middleware("http")
    async def inject_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        return await call_next(request)

    app.include_router(retrieve_router)
    with patch("src.services.api.controllers.settings.data_adapter", store), _enqueue_patch():
        client = TestClient(app)
        response = client.put(
            "/retrieve/settings", json={"conflict_detect": "always"}
        )
    assert response.status_code == 422
    assert store.get_brain("demo").conflict_detect == "off"


def test_settings_require_brain_pat():
    store = FakeBrainStore(
        [Brain(name_key="demo", pat="brain-pat", conflict_detect="off")]
    )
    app = FastAPI()
    install_error_handlers(app)

    app.add_middleware(BrainPATMiddleware)
    app.include_router(retrieve_router)

    @app.middleware("http")
    async def inject_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        return await call_next(request)

    with patch.dict(os.environ, {"BRAINPAT_TOKEN": "system-token"}), patch(
        "src.services.api.middlewares.auth.cache_adapter.get", return_value=None
    ), patch(
        "src.services.api.middlewares.auth.cache_adapter.set", return_value=None
    ), patch(
        "src.services.api.middlewares.auth.data_adapter", store
    ), patch(
        "src.services.api.controllers.settings.data_adapter", store
    ), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), _enqueue_patch():
        client = TestClient(app)
        missing = client.get("/retrieve/settings")
        assert missing.status_code == 401

        wrong = client.put(
            "/retrieve/settings",
            json={"conflict_detect": "scan"},
            headers={"BrainPAT": "other-brain-pat"},
        )
        assert wrong.status_code == 401
        assert store.get_brain("demo").conflict_detect == "off"

        allowed = client.put(
            "/retrieve/settings",
            json={"conflict_detect": "scan"},
            headers={"BrainPAT": "brain-pat"},
        )
        assert allowed.status_code == 200, allowed.text
        assert allowed.json()["conflict_detect"] == "scan"

        system = client.put(
            "/retrieve/settings",
            json={"conflict_detect": "scan_llm"},
            headers={"BrainPAT": "system-token"},
        )
        assert system.status_code == 200, system.text
        assert system.json()["conflict_detect"] == "scan_llm"


def test_mcp_settings_require_authorization():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    denied = read_brain_settings(store, "demo", authorized=False)
    assert denied == "Unauthorized"
    denied_write = update_brain_settings_tool(
        store, "demo", authorized=False, conflict_detect="scan"
    )
    assert denied_write == "Unauthorized"
    assert store.get_brain("demo").conflict_detect == "off"


def test_mcp_settings_read_and_update():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    listed = read_brain_settings(store, "demo", authorized=True)
    assert listed == {
        "brain_id": "demo",
        "conflict_detect": "off",
        "backfill_status": "pending",
    }
    with patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), _enqueue_patch():
        updated = update_brain_settings_tool(
            store, "demo", authorized=True, conflict_detect="scan"
        )
    assert updated == {
        "brain_id": "demo",
        "conflict_detect": "scan",
        "backfill_status": "pending",
    }
    invalid = update_brain_settings_tool(
        store, "demo", authorized=True, conflict_detect="always"
    )
    assert invalid.startswith("Error:")
    assert store.get_brain("demo").conflict_detect == "scan"
    missing = update_brain_settings_tool(
        store, "missing", authorized=True, conflict_detect="scan"
    )
    assert missing == "Error: brain not found"


def test_large_brain_warning_threshold():
    assert conflict_detect_large_brain_warning("off", 200_000) is None
    assert conflict_detect_large_brain_warning("scan", 49_999) is None
    assert conflict_detect_large_brain_warning("scan", 50_000) == (
        CONFLICT_DETECT_LARGE_BRAIN_WARNING
    )
    assert conflict_detect_large_brain_warning("scan_llm", 200_000) == (
        CONFLICT_DETECT_LARGE_BRAIN_WARNING
    )
    assert conflict_detect_large_brain_warning("scan", None) is None


def test_ingest_warning_uses_graph_count():
    graph = FakeGraph(50_000)
    warning = ingest_conflict_detect_warning("demo", "scan", graph=graph)
    assert warning == CONFLICT_DETECT_LARGE_BRAIN_WARNING
    assert graph.calls == 1
    small = FakeGraph(10_000)
    assert ingest_conflict_detect_warning("demo", "scan", graph=small) is None
    assert ingest_conflict_detect_warning("demo", "off", graph=graph) is None


def test_ingest_warning_skips_when_count_fails():
    class Boom:
        def search_relationships(self, *args, **kwargs):
            raise RuntimeError("graph down")

    assert ingest_conflict_detect_warning("demo", "scan", graph=Boom()) is None


def test_put_settings_warns_when_brain_is_large():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    app = FastAPI()
    install_error_handlers(app)

    @app.middleware("http")
    async def inject_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        request.state.principal = "brainpat:demo"
        request.state.scopes = ["brainapi"]
        return await call_next(request)

    app.include_router(retrieve_router)
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=50_000
    ), _enqueue_patch():
        client = TestClient(app)
        updated = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan"}
        )
        assert updated.status_code == 200, updated.text
        body = updated.json()
        assert body["conflict_detect"] == "scan"
        assert body["warning"] == CONFLICT_DETECT_LARGE_BRAIN_WARNING
        assert store.get_brain("demo").conflict_detect == "scan"

        off = client.put("/retrieve/settings", json={"conflict_detect": "off"})
        assert off.status_code == 200
        assert "warning" not in off.json()


def test_put_settings_no_warning_below_threshold():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    app = FastAPI()
    install_error_handlers(app)

    @app.middleware("http")
    async def inject_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        request.state.principal = "brainpat:demo"
        request.state.scopes = ["brainapi", CONFLICTS_LLM_SCOPE]
        return await call_next(request)

    app.include_router(retrieve_router)
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=49_999
    ), _enqueue_patch():
        client = TestClient(app)
        updated = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan_llm"}
        )
    assert updated.status_code == 200
    assert "warning" not in updated.json()
    assert store.get_brain("demo").conflict_detect == "scan_llm"


def test_mcp_update_warns_when_brain_is_large():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=200_000
    ), _enqueue_patch():
        updated = update_brain_settings_tool(
            store,
            "demo",
            authorized=True,
            conflict_detect="scan_llm",
            has_conflicts_llm=True,
        )
    assert updated["conflict_detect"] == "scan_llm"
    assert updated["warning"] == CONFLICT_DETECT_LARGE_BRAIN_WARNING
    assert store.get_brain("demo").conflict_detect == "scan_llm"


def _settings_client(store, *, principal="brainpat:demo", scopes=None):
    app = FastAPI()
    install_error_handlers(app)

    @app.middleware("http")
    async def inject_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        request.state.principal = principal
        request.state.scopes = list(scopes or ["brainapi"])
        return await call_next(request)

    app.include_router(retrieve_router)
    return TestClient(app)


def test_put_scan_llm_allowed_with_conflicts_llm_scope():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), _enqueue_patch():
        client = _settings_client(store, scopes=["brainapi", CONFLICTS_LLM_SCOPE])
        updated = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan_llm"}
        )
    assert updated.status_code == 200, updated.text
    assert updated.json()["conflict_detect"] == "scan_llm"
    assert updated.json()["backfill_status"] == "pending"
    assert store.get_brain("demo").conflict_detect == "scan_llm"


def test_put_scan_llm_allowed_with_system_pat_without_scope():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), _enqueue_patch():
        client = _settings_client(store, principal="system", scopes=["brainapi"])
        updated = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan_llm"}
        )
    assert updated.status_code == 200, updated.text
    assert updated.json()["conflict_detect"] == "scan_llm"


def test_put_scan_llm_host_disallow_returns_403():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch.dict(os.environ, {"CONFLICT_DETECT_DISALLOW_SCAN_LLM": "true"}), patch(
        "src.services.api.controllers.settings.data_adapter", store
    ), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), _enqueue_patch() as enqueue:
        client = _settings_client(
            store, principal="system", scopes=["brainapi", CONFLICTS_LLM_SCOPE]
        )
        denied = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan_llm"}
        )
        assert denied.status_code == 403, denied.text
        assert denied.json()["detail"] == "scan_llm is disabled on this host"
        assert denied.json()["error"]["code"] == SCAN_LLM_HOST_DENIED
        assert store.get_brain("demo").conflict_detect == "off"
        enqueue.assert_not_called()
        allowed = client.put("/retrieve/settings", json={"conflict_detect": "scan"})
    assert allowed.status_code == 200, allowed.text
    assert store.get_brain("demo").conflict_detect == "scan"


def test_mcp_scan_llm_denied_without_scope():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="queued-1",
    ) as enqueue:
        denied = update_brain_settings_tool(
            store, "demo", authorized=True, conflict_detect="scan_llm"
        )
        assert denied.startswith("Error: CONFLICTS_LLM_PERMISSION_DENIED")
        assert store.get_brain("demo").conflict_detect == "off"
        enqueue.assert_not_called()
    with patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), _enqueue_patch():
        allowed = update_brain_settings_tool(
            store,
            "demo",
            authorized=True,
            conflict_detect="scan",
        )
    assert allowed == {
        "brain_id": "demo",
        "conflict_detect": "scan",
        "backfill_status": "pending",
    }


def test_mcp_scan_llm_allowed_with_scope_and_system_principal():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), _enqueue_patch():
        scoped = update_brain_settings_tool(
            store,
            "demo",
            authorized=True,
            conflict_detect="scan_llm",
            has_conflicts_llm=True,
        )
        assert scoped == {
            "brain_id": "demo",
            "conflict_detect": "scan_llm",
            "backfill_status": "pending",
        }
        off = update_brain_settings_tool(
            store, "demo", authorized=True, conflict_detect="off"
        )
        assert off == {
            "brain_id": "demo",
            "conflict_detect": "off",
            "backfill_status": "pending",
        }
        system = update_brain_settings_tool(
            store,
            "demo",
            authorized=True,
            conflict_detect="scan_llm",
            principal="system",
        )
    assert system == {
        "brain_id": "demo",
        "conflict_detect": "scan_llm",
        "backfill_status": "pending",
    }
    assert store.get_brain("demo").conflict_detect == "scan_llm"


def test_mcp_scan_llm_host_disallow_returns_error():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch.dict(os.environ, {"CONFLICT_DETECT_DISALLOW_SCAN_LLM": "true"}), patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="queued-1",
    ) as enqueue:
        denied = update_brain_settings_tool(
            store,
            "demo",
            authorized=True,
            conflict_detect="scan_llm",
            principal="system",
            has_conflicts_llm=True,
        )
        enqueue.assert_not_called()
    assert denied.startswith("Error: SCAN_LLM_HOST_DENIED")
    assert store.get_brain("demo").conflict_detect == "off"


def test_settings_update_invalidates_conflict_detect_cache():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    reset_brain_conflict_detect_cache()
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), _enqueue_patch(), patch(
        "src.services.api.controllers.settings.invalidate_brain_conflict_detect_cache",
        wraps=invalidate_brain_conflict_detect_cache,
    ) as invalidate:
        client = _settings_client(store)
        updated = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan"}
        )
    assert updated.status_code == 200, updated.text
    invalidate.assert_called_with("demo")
    reset_brain_conflict_detect_cache()


def test_enable_scan_enqueues_backfill_when_not_done():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="queued-1",
    ) as enqueue:
        client = _settings_client(store)
        first = client.put("/retrieve/settings", json={"conflict_detect": "scan"})
        assert first.status_code == 200
        enqueue.assert_called_once_with("demo")
        denied = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan_llm"}
        )
        assert denied.status_code == 403
        enqueue.assert_called_once_with("demo")
        assert store.get_brain("demo").conflict_detect == "scan"
        client = _settings_client(
            store, scopes=["brainapi", CONFLICTS_LLM_SCOPE]
        )
        second = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan_llm"}
        )
        assert second.status_code == 200, second.text
        enqueue.assert_called_once_with("demo")
        client.put("/retrieve/settings", json={"conflict_detect": "off"})
        enqueue.assert_called_once_with("demo")


def test_scan_llm_403_does_not_enqueue_backfill():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="queued-1",
    ) as enqueue:
        client = _settings_client(store, scopes=["brainapi"])
        denied = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan_llm"}
        )
    assert denied.status_code == 403, denied.text
    assert denied.json()["error"]["code"] == CONFLICTS_LLM_PERMISSION_DENIED
    assert store.get_brain("demo").conflict_detect == "off"
    enqueue.assert_not_called()


def test_enable_scan_skips_enqueue_when_backfill_done():
    store = FakeBrainStore(
        [
            Brain(
                name_key="demo",
                pat="secret",
                conflict_keys_backfill="done",
            )
        ]
    )
    with patch("src.services.api.controllers.settings.data_adapter", store), patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="queued-1",
    ) as enqueue:
        client = _settings_client(store)
        listed = client.get("/retrieve/settings")
        assert listed.json()["backfill_status"] == "done"
        updated = client.put("/retrieve/settings", json={"conflict_detect": "scan"})
        assert updated.status_code == 200
        assert updated.json()["backfill_status"] == "done"
        enqueue.assert_not_called()


def test_mcp_enable_scan_enqueues_backfill():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    with patch(
        "src.core.saving.conflicts.count_brain_relationships", return_value=0
    ), patch(
        "src.core.saving.conflict_key_backfill.enqueue_conflict_key_backfill",
        return_value="queued-1",
    ) as enqueue:
        updated = update_brain_settings_tool(
            store, "demo", authorized=True, conflict_detect="scan"
        )
    assert updated["backfill_status"] == "pending"
    enqueue.assert_called_once_with("demo")
