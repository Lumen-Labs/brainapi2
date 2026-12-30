from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ.setdefault("BRAINPAT_TOKEN", "system-token")

from src.services.api.errors import install_error_handlers
from src.services.api.middlewares.auth import BrainPATMiddleware
from src.services.api.routes.system import system_router
from src.services.brain_lifecycle import (
    BrainLifecycleBusyError,
    BrainNotFoundError,
)
from src.services.brain_merge.errors import BrainMergeError

SYSTEM_PAT = "system-token"


class MergeFake:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def merge(self, brain_a, brain_b, output_brain_id):
        self.calls.append((brain_a, brain_b, output_brain_id))
        if self.error is not None:
            raise self.error
        return self.result


def _app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(system_router)
    app.add_middleware(BrainPATMiddleware)
    return app


@pytest.fixture
def client():
    with patch.dict(os.environ, {"BRAINPAT_TOKEN": SYSTEM_PAT}):
        yield TestClient(_app())


def test_merge_route_requires_the_platform_token(client):
    missing = client.post(
        "/system/brains/merge",
        json={"brain_a": "alpha", "brain_b": "beta", "output_brain_id": "joined"},
    )
    rejected = client.post(
        "/system/brains/merge",
        headers={"BrainPAT": "not-the-platform-token"},
        json={"brain_a": "alpha", "brain_b": "beta", "output_brain_id": "joined"},
    )

    assert missing.status_code == 401
    assert rejected.status_code == 401


def test_merge_route_maps_not_found_busy_and_conflict(client):
    cases = [
        (BrainNotFoundError('Brain "beta" was not found'), 404, "BRAIN_NOT_FOUND"),
        (
            BrainLifecycleBusyError("busy"),
            409,
            "BRAIN_LIFECYCLE_BUSY",
        ),
        (
            BrainMergeError("policies differ", code="BRAIN_MERGE_POLICY"),
            409,
            "BRAIN_MERGE_POLICY",
        ),
    ]
    for error, status_code, code in cases:
        fake = MergeFake(error=error)
        with patch(
            "src.services.api.routes.system.get_brain_merge_service",
            return_value=fake,
        ):
            response = client.post(
                "/system/brains/merge",
                headers={"BrainPAT": SYSTEM_PAT},
                json={
                    "brain_a": "alpha",
                    "brain_b": "beta",
                    "output_brain_id": "joined",
                },
            )
        assert response.status_code == status_code
        assert response.json()["error"]["code"] == code


def test_merge_route_returns_the_report_once(client):
    report = {
        "output_brain_id": "joined",
        "pat": "pat-joined",
        "nodes_in": 2,
        "relationships_in": 1,
        "passages_in": 2,
        "nodes_out": 1,
        "relationships_out": 1,
        "collapsed": [{"survivor": "a"}],
        "conflicts": [],
        "near_misses": [],
        "embedding_action": "copied",
    }
    fake = MergeFake(result=report)
    with patch(
        "src.services.api.routes.system.get_brain_merge_service",
        return_value=fake,
    ):
        response = client.post(
            "/system/brains/merge",
            headers={"BrainPAT": SYSTEM_PAT},
            json={"brain_a": "alpha", "brain_b": "beta", "output_brain_id": "joined"},
        )

    assert response.status_code == 200
    assert response.json() == report
    assert response.headers["cache-control"] == "no-store"
    assert fake.calls == [("alpha", "beta", "joined")]


@pytest.mark.parametrize("method, path", [
    ("POST", "preview"), ("POST", "execute"), ("POST", "review"),
    ("POST", "source"), ("GET", "status/operation123"), ("POST", "transfers/" + "a" * 32 + "/export"),
])
def test_reviewed_merge_requires_system_token_before_validating_requests(client, method, path):
    response = client.request(method, f"/system/brains/merge/{path}", headers={"BrainPAT": "ordinary-key"})
    assert response.status_code == 401


def test_reviewed_merge_routes_return_private_responses_and_validate_payloads(client):
    from unittest.mock import Mock
    service = Mock()
    service.source.return_value = {"version": 1, "revision": "now", "ingest_node_policy": "atomic", "embedding_model": "local"}
    service.preview.return_value = {"version": 1, "revision": "now", "differences": []}
    service.execute.return_value = {"version": 1, "flags": [], "pat": "secret", "output_brain_id": "joined"}
    service.review.return_value = {"review_revision": "new-version", "choice": "both"}
    service.status.side_effect = BrainMergeError("Unknown merge", code="BRAIN_MERGE_UNKNOWN", status_code=404)
    headers = {"BrainPAT": SYSTEM_PAT}
    pair = {"brain_a": "alpha", "brain_b": "beta"}
    operation = {"output_brain_id": "joined", "operation_id": "operation123"}
    common = "/system/brains/merge"
    with patch("src.services.api.routes.system.get_brain_merge_service", return_value=service):
        for path, body in [
            ("source", {"brain_id": "alpha"}),
            ("preview", pair),
            ("execute", {**pair, **operation, "revision": "now"}),
            ("review", {**operation, "difference_id": "difference", "review_revision": "before", "choice": "both"}),
        ]:
            response = client.post(f"{common}/{path}", headers=headers, json=body)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.json() == getattr(service, path).return_value
        service.execute.assert_called_once_with(**pair, **operation, revision="now", preferred="a", decisions={})
        response = client.get(common + "/status/operation123", headers=headers)
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "BRAIN_MERGE_UNKNOWN"
        service.execute.side_effect = BrainMergeError("Changed source", code="BRAIN_MERGE_STALE")
        response = client.post(common + "/execute", headers=headers, json={**pair, **operation, "revision": "old"})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "BRAIN_MERGE_STALE"
        response = client.post(common + "/execute", headers=headers, json={**pair, **operation, "revision": "now", "pat_scopes": ["conflicts-llm"]})
        assert response.status_code == 422
