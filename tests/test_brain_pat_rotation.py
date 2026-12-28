from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.constants.data import Brain
from src.services.api.errors import install_error_handlers
from src.services.api.middlewares.auth import BrainPATMiddleware
from src.services.api.routes.system import system_router
from src.services.brain_lifecycle import (
    BrainCleanupError,
    BrainLifecycleBusyError,
    BrainLifecycleService,
    BrainNotFoundError,
    BrainPatRotation,
    InvalidBrainIdError,
)
from src.services.mcp import utils as mcp_utils
from src.utils import tokens

SYSTEM_PAT = "system-token"
OLD_PAT = "k3j9x0a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0uv"
PAT_FORMAT = re.compile(r"^[a-z0-9]{48}$")


class FakeData:
    def __init__(self, brains: dict[str, str] | None = None):
        self.brains = dict(brains or {})
        self.events: list[str] = []

    def _brain(self, name_key: str):
        if name_key not in self.brains:
            return None
        return SimpleNamespace(
            id=f"id-{name_key}", name_key=name_key, pat=self.brains[name_key]
        )

    def get_brain(self, name_key: str):
        self.events.append(f"get:{name_key}")
        return self._brain(name_key)

    def get_brain_by_pat(self, pat: str):
        for name_key, value in self.brains.items():
            if value == pat:
                return self._brain(name_key)
        return None

    def update_brain_pat(self, name_key: str, pat: str):
        self.events.append(f"update:{name_key}")
        if name_key not in self.brains:
            return None
        self.brains[name_key] = pat
        return self._brain(name_key)

    def clear_brain_data(self, brain_id: str) -> None:
        self.events.append(f"clear:data:{brain_id}")

    def delete_brain_registry(self, brain_id: str) -> bool:
        return self.brains.pop(brain_id, None) is not None


class FakeCache:
    client = None

    def __init__(self, events: list[str], fail: bool = False):
        self.values: dict[str, str] = {}
        self.events = events
        self.fail = fail

    def get(self, key, brain_id):
        return self.values.get(f"{brain_id}:{key}")

    def set(self, key, value, brain_id, expires_in=None):
        self.values[f"{brain_id}:{key}"] = value

    def clear_brain_data(self, brain_id: str) -> None:
        self.events.append(f"clear:cache:{brain_id}")

    def clear_brain_registry_cache(self, brain_id: str) -> None:
        self.events.append(f"registry-cache:clear:{brain_id}")
        if self.fail:
            raise RuntimeError("redis down")
        self.values.pop(f"system:brain:{brain_id}", None)
        self.values.pop(f"system:brainpat:{brain_id}", None)


class FakeStorage:
    def clear_brain_data(self, brain_id: str) -> None:
        raise AssertionError("rotation must not clear brain data")


def _service(data: FakeData, cache: FakeCache) -> BrainLifecycleService:
    return BrainLifecycleService(
        data_client=data,
        graph_client=FakeStorage(),
        vector_client=FakeStorage(),
        cache_client=cache,
    )


def test_rotate_generates_new_pat_and_invalidates_cache_after_update():
    data = FakeData({"demo": OLD_PAT})
    cache = FakeCache(data.events)
    cache.values["system:brainpat:demo"] = OLD_PAT

    result = _service(data, cache).rotate_pat("demo")

    assert isinstance(result, BrainPatRotation)
    assert result.name_key == "demo"
    assert result.id == "id-demo"
    assert result.pat != OLD_PAT
    assert PAT_FORMAT.match(result.pat)
    assert data.brains["demo"] == result.pat
    assert "system:brainpat:demo" not in cache.values
    assert data.events == [
        "get:demo",
        "update:demo",
        "registry-cache:clear:demo",
    ]


def test_rotate_uses_secure_generator():
    data = FakeData({"demo": OLD_PAT})
    with patch.object(tokens.secrets, "choice", return_value="n") as choice:
        result = _service(data, FakeCache(data.events)).rotate_pat("demo")
    assert result.pat == "n" * 48
    assert choice.call_count == 48


def test_rotation_result_hides_pat_from_repr():
    result = BrainPatRotation(
        id="1",
        name_key="demo",
        pat="secret" * 8,
        rotated_at=datetime(2026, 1, 1),
    )
    assert "secret" not in repr(result)


def test_rotate_rejects_unknown_brain_without_writing():
    data = FakeData()
    cache = FakeCache(data.events)
    with pytest.raises(BrainNotFoundError):
        _service(data, cache).rotate_pat("missing")
    assert data.events == ["get:missing"]


@pytest.mark.parametrize("brain_id", ["", "system", "bad-id", "1abc"])
def test_rotate_rejects_invalid_ids(brain_id):
    data = FakeData({"demo": OLD_PAT})
    with pytest.raises(InvalidBrainIdError):
        _service(data, FakeCache(data.events)).rotate_pat(brain_id)
    assert data.events == []


def test_rotate_reports_cache_failure_after_persisting_new_pat():
    data = FakeData({"demo": OLD_PAT})
    with pytest.raises(BrainCleanupError) as error:
        _service(data, FakeCache(data.events, fail=True)).rotate_pat("demo")
    assert error.value.failed_backends == ["registry_cache"]
    assert data.brains["demo"] != OLD_PAT


def test_rotate_audit_log_omits_the_key(caplog):
    data = FakeData({"demo": OLD_PAT})
    with caplog.at_level(logging.INFO, logger="src.services.brain_lifecycle"):
        result = _service(data, FakeCache(data.events)).rotate_pat("demo")
    messages = [record.getMessage() for record in caplog.records]
    assert "brain_pat_rotated brain_id=demo" in messages
    assert all(result.pat not in message for message in messages)
    assert all(OLD_PAT not in message for message in messages)


def _rotation_app(data: FakeData, cache: FakeCache) -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(system_router)
    app.add_middleware(BrainPATMiddleware)

    @app.middleware("http")
    async def set_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        return await call_next(request)

    @app.get("/ingest/test")
    async def protected():
        return {"ok": True}

    return app


@pytest.fixture
def rotation_client():
    data = FakeData({"demo": OLD_PAT})
    cache = FakeCache(data.events)
    with patch.dict(os.environ, {"BRAINPAT_TOKEN": SYSTEM_PAT}), patch(
        "src.services.api.middlewares.auth.data_adapter.get_brain",
        side_effect=data._brain,
    ), patch(
        "src.services.api.routes.system.get_brain_lifecycle_service",
        return_value=_service(data, cache),
    ):
        yield TestClient(_rotation_app(data, cache)), data, cache


def test_rotate_route_returns_new_key_once_and_revokes_old_key(rotation_client):
    client, _, cache = rotation_client

    before = client.get("/ingest/test", headers={"BrainPAT": OLD_PAT})
    assert before.status_code == 200
    assert not cache.values

    response = client.post(
        "/system/brains/demo/rotate-pat", headers={"BrainPAT": SYSTEM_PAT}
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert set(body) == {"id", "name_key", "pat", "rotated_at"}
    assert body["id"] == "id-demo"
    assert body["name_key"] == "demo"
    assert PAT_FORMAT.match(body["pat"])
    assert body["pat"] != OLD_PAT
    assert body["rotated_at"].endswith("Z")

    old = client.get("/ingest/test", headers={"BrainPAT": OLD_PAT})
    new = client.get("/ingest/test", headers={"Authorization": f"Bearer {body['pat']}"})
    assert old.status_code == 401
    assert new.status_code == 200


def test_stale_cache_cannot_authorize_after_failed_cleanup(rotation_client):
    client, data, cache = rotation_client
    cache.values["system:brainpat:demo"] = OLD_PAT
    cache.fail = True
    response = client.post(
        "/system/brains/demo/rotate-pat", headers={"BrainPAT": SYSTEM_PAT}
    )
    assert response.status_code == 503
    assert cache.values["system:brainpat:demo"] == OLD_PAT
    assert client.get("/ingest/test", headers={"BrainPAT": OLD_PAT}).status_code == 401
    new = client.get("/ingest/test", headers={"BrainPAT": data.brains["demo"]})
    assert new.status_code == 200


def test_brains_list_requires_explicit_system_opt_in_for_pats(rotation_client):
    client, _, _ = rotation_client
    brain = Brain(name_key="demo", pat=OLD_PAT)
    headers = {"BrainPAT": SYSTEM_PAT}
    with patch(
        "src.services.api.routes.system.get_brains_list_controller", return_value=[brain]
    ):
        for suffix in ("", "?include_pats=false"):
            response = client.get("/system/brains-list" + suffix, headers=headers)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.json() == [brain.model_dump(exclude={"pat"})]
        invalid = client.get("/system/brains-list?include_pats=1", headers=headers)
        assert invalid.status_code == 422
        assert OLD_PAT not in invalid.text
        url = "/system/brains-list?include_pats=true"
        assert client.get(url).status_code == 401
        assert client.get(url, headers={"BrainPAT": OLD_PAT}).status_code == 401
        response = client.get(url, headers=headers)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == [brain.model_dump()]


def test_create_brain_never_caches_returned_pat(rotation_client):
    client, _, _ = rotation_client
    brain = Brain(name_key="demo", pat=OLD_PAT)
    with patch(
        "src.services.api.routes.system.create_new_brain_controller", return_value=brain
    ):
        response = client.post(
            "/system/brains",
            headers={"BrainPAT": SYSTEM_PAT},
            json={"brain_id": "demo"},
        )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == brain.model_dump()


@pytest.mark.parametrize("token", [None, OLD_PAT, "wrong"])
def test_rotate_route_requires_system_token(rotation_client, token):
    client, data, _ = rotation_client
    headers = {"BrainPAT": token} if token else {}
    response = client.post("/system/brains/demo/rotate-pat", headers=headers)
    assert response.status_code == 401
    assert data.brains["demo"] == OLD_PAT


def test_rotate_route_rejects_get(rotation_client):
    client, _, _ = rotation_client
    response = client.get(
        "/system/brains/demo/rotate-pat", headers={"BrainPAT": SYSTEM_PAT}
    )
    assert response.status_code == 405


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (InvalidBrainIdError("bad"), 400, "BRAIN_ID_INVALID"),
        (BrainNotFoundError("missing"), 404, "BRAIN_NOT_FOUND"),
        (BrainLifecycleBusyError("busy"), 409, "BRAIN_LIFECYCLE_BUSY"),
        (
            BrainCleanupError("demo", ["registry_cache"]),
            503,
            "BRAIN_PAT_CACHE_INVALIDATION_FAILED",
        ),
    ],
)
def test_rotate_route_maps_lifecycle_errors(error, status, code):
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(system_router)
    service = MagicMock()
    service.rotate_pat.side_effect = error
    with patch(
        "src.services.api.routes.system.get_brain_lifecycle_service",
        return_value=service,
    ):
        response = TestClient(app).post("/system/brains/demo/rotate-pat")
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "pat" not in response.json()


def test_rotate_route_is_documented_in_openapi():
    app = FastAPI()
    app.include_router(system_router)
    schema = app.openapi()
    operation = schema["paths"]["/system/brains/{brain_id}/rotate-pat"]["post"]
    response_schema = operation["responses"]["200"]["content"]["application/json"][
        "schema"
    ]
    assert response_schema["$ref"].endswith("/RotateBrainPatResponse")
    fields = schema["components"]["schemas"]["RotateBrainPatResponse"]["properties"]
    assert set(fields) == {"id", "name_key", "pat", "rotated_at"}


def test_mcp_guard_rejects_old_pat_after_rotation():
    data = FakeData({"demo": OLD_PAT})
    with patch.object(
        mcp_utils.data_adapter, "get_brain_by_pat", side_effect=data.get_brain_by_pat
    ), patch.object(mcp_utils.config, "brainpat_token", SYSTEM_PAT):
        assert mcp_utils.guard_brainpat(OLD_PAT, "demo") == "demo"
        result = _service(data, FakeCache(data.events)).rotate_pat("demo")
        assert mcp_utils.guard_brainpat(OLD_PAT, "demo") is False
        assert mcp_utils.guard_brainpat(result.pat, "demo") == "demo"


def test_mongo_update_brain_pat_uses_atomic_update(monkeypatch):
    import base64

    from src.lib.brain_credentials import PURPOSE, protected_pat
    from src.lib.mongo.client import MongoClient
    from src.utils.credential_cipher import CredentialCipher

    monkeypatch.setenv(
        "BRAIN_PAT_ENCRYPTION_KEY", base64.b64encode(os.urandom(32)).decode()
    )
    cipher = CredentialCipher(PURPOSE)
    original = {
        "_id": "abc",
        "name_key": "demo",
        **protected_pat(cipher, "abc", "demo", OLD_PAT),
    }
    collection = MagicMock()
    collection.find_one.return_value = original
    collection.find_one_and_update.side_effect = lambda match, changes, **kwargs: {
        **original,
        **changes["$set"],
    }
    client = MongoClient.__new__(MongoClient)
    with patch.object(MongoClient, "get_collection", return_value=collection):
        brain = client.update_brain_pat("demo", "n" * 48)
        missing_lookup = client.get_brain_by_pat("")
    assert brain.pat == "n" * 48
    assert brain.id == "abc"
    assert missing_lookup is None
    filter_doc, update_doc = collection.find_one_and_update.call_args.args
    assert filter_doc == {
        "_id": "abc",
        "name_key": "demo",
        "pat_digest": original["pat_digest"],
    }
    assert update_doc["$set"]["pat_digest"] == cipher.fingerprint(brain.pat)
    assert brain.pat not in repr(update_doc)
    indexed = {call.args[0] for call in collection.create_index.call_args_list}
    assert {"pat_digest", "name_key"} <= indexed


def test_postgres_system_ddl_indexes_pat():
    from src.lib.postgresql.data import _SYSTEM_DDL

    assert "idx_data_brains_pat ON data_brains (pat)" in _SYSTEM_DDL
