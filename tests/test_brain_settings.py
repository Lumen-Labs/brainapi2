import os
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.constants.conflicts import parse_conflict_detect_mode
from src.constants.data import Brain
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


def test_brain_conflict_detect_defaults_off():
    brain = Brain(name_key="demo")
    assert brain.conflict_detect == "off"
    missing = Brain.model_validate({"name_key": "legacy", "pat": "x"})
    assert missing.conflict_detect == "off"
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
    with patch("src.services.api.controllers.settings.data_adapter", store):
        client = TestClient(app)
        listed = client.get("/retrieve/settings")
        assert listed.status_code == 200, listed.text
        body = listed.json()
        assert body["brain_id"] == "demo"
        assert body["conflict_detect"] == "off"

        updated = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan"}
        )
        assert updated.status_code == 200, updated.text
        assert updated.json()["conflict_detect"] == "scan"
        assert store.get_brain("demo").conflict_detect == "scan"

        llm = client.put(
            "/retrieve/settings", json={"conflict_detect": "scan_llm"}
        )
        assert llm.status_code == 200
        assert llm.json()["conflict_detect"] == "scan_llm"

        off = client.put("/retrieve/settings", json={"conflict_detect": "off"})
        assert off.status_code == 200
        assert off.json()["conflict_detect"] == "off"


def test_put_settings_rejects_invalid_mode():
    store = FakeBrainStore([Brain(name_key="demo", pat="secret")])
    app = FastAPI()
    install_error_handlers(app)

    @app.middleware("http")
    async def inject_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        return await call_next(request)

    app.include_router(retrieve_router)
    with patch("src.services.api.controllers.settings.data_adapter", store):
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
    ):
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
    assert listed == {"brain_id": "demo", "conflict_detect": "off"}
    updated = update_brain_settings_tool(
        store, "demo", authorized=True, conflict_detect="scan"
    )
    assert updated == {"brain_id": "demo", "conflict_detect": "scan"}
    invalid = update_brain_settings_tool(
        store, "demo", authorized=True, conflict_detect="always"
    )
    assert invalid.startswith("Error:")
    assert store.get_brain("demo").conflict_detect == "scan"
    missing = update_brain_settings_tool(
        store, "missing", authorized=True, conflict_detect="scan"
    )
    assert missing == "Error: brain not found"
