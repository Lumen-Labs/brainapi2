from __future__ import annotations

import asyncio
import os
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src.constants.data import Brain
from src.services.api.controllers import meta as meta_controller
from src.services.api.errors import install_error_handlers
from src.services.api.middlewares.auth import BrainPATMiddleware
from src.services.mcp import utils as mcp_utils
from src.utils import tokens
from src.utils.tokens import PAT_LENGTH, generate_pat, pat_matches

LEGACY_PAT = "k3j9x0a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8s9t0uv"
PAT_FORMAT = re.compile(r"^[a-z0-9]{48}$")


def test_generated_pat_keeps_legacy_format():
    pats = {generate_pat() for _ in range(200)}
    assert len(pats) == 200
    assert all(PAT_FORMAT.match(pat) for pat in pats)
    assert PAT_LENGTH == 48
    assert PAT_FORMAT.match(LEGACY_PAT)


def test_generated_pat_uses_csprng():
    with patch.object(tokens.secrets, "choice", return_value="z") as choice:
        assert generate_pat() == "z" * 48
    assert choice.call_count == 48


def test_brain_default_pat_is_generated_securely():
    with patch.object(tokens.secrets, "choice", return_value="a"):
        brain = Brain(name_key="demo")
    assert brain.pat == "a" * 48


def test_brain_keeps_existing_pat():
    assert Brain(name_key="demo", pat=LEGACY_PAT).pat == LEGACY_PAT


@pytest.mark.parametrize(
    ("provided", "expected", "result"),
    [
        (LEGACY_PAT, LEGACY_PAT, True),
        (LEGACY_PAT, LEGACY_PAT[:-1] + "x", False),
        (LEGACY_PAT, LEGACY_PAT[:-1], False),
        (None, LEGACY_PAT, False),
        (LEGACY_PAT, None, False),
        ("", "", False),
        (None, None, False),
        ("ключ", "ключ", True),
        ("ключ", LEGACY_PAT, False),
    ],
)
def test_pat_matches(provided, expected, result):
    assert pat_matches(provided, expected) is result


def test_pat_matches_uses_constant_time_compare():
    with patch.object(tokens.hmac, "compare_digest", return_value=True) as compare:
        assert pat_matches("a", "b") is True
    compare.assert_called_once_with(b"a", b"b")


def _brain_app():
    app = FastAPI()
    install_error_handlers(app)
    app.add_middleware(BrainPATMiddleware)

    @app.middleware("http")
    async def set_brain(request: Request, call_next):
        request.state.brain_id = "demo"
        return await call_next(request)

    @app.get("/ingest/test")
    async def protected():
        return {"ok": True}

    return app


def test_middleware_accepts_existing_pat():
    with patch(
        "src.services.api.middlewares.auth.data_adapter.get_brain",
        return_value=SimpleNamespace(pat=LEGACY_PAT),
    ) as lookup:
        response = TestClient(_brain_app()).get(
            "/ingest/test", headers={"BrainPAT": LEGACY_PAT}
        )
    assert response.status_code == 200
    lookup.assert_called_once_with(name_key="demo")


@pytest.mark.parametrize("stored", [None, SimpleNamespace(pat=LEGACY_PAT)])
def test_middleware_rejects_wrong_pat(stored):
    with patch(
        "src.services.api.middlewares.auth.data_adapter.get_brain",
        return_value=stored,
    ):
        response = TestClient(_brain_app()).get(
            "/ingest/test", headers={"Authorization": "Bearer " + "0" * 48}
        )
    assert response.status_code == 401


def test_middleware_fails_closed_when_registry_unavailable():
    with patch(
        "src.services.api.middlewares.auth.data_adapter.get_brain",
        side_effect=RuntimeError(LEGACY_PAT),
    ):
        response = TestClient(_brain_app()).get(
            "/ingest/test", headers={"BrainPAT": LEGACY_PAT}
        )
    assert response.status_code == 503
    assert LEGACY_PAT not in response.text


def test_middleware_accepts_system_pat():
    with patch.dict(os.environ, {"BRAINPAT_TOKEN": "system-token"}):
        response = TestClient(_brain_app()).get(
            "/ingest/test", headers={"BrainPAT": "system-token"}
        )
    assert response.status_code == 200


def test_middleware_rejects_missing_system_token_on_system_routes():
    app = FastAPI()
    install_error_handlers(app)
    app.add_middleware(BrainPATMiddleware)

    @app.get("/system/test")
    async def protected():
        return {"ok": True}

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("BRAINPAT_TOKEN", None)
        response = TestClient(app).get("/system/test", headers={"BrainPAT": "x"})
    assert response.status_code == 401


def test_login_info_resolves_system_and_brain_pats():
    asyncio.run(_assert_login_info())


async def _assert_login_info():
    def request(pat):
        return SimpleNamespace(headers={"BrainPAT": pat})

    with patch.dict(os.environ, {"BRAINPAT_TOKEN": "system-token"}), patch.object(
        meta_controller.data_adapter,
        "get_brain_by_pat",
        side_effect=lambda pat: (
            SimpleNamespace(name_key="demo") if pat == LEGACY_PAT else None
        ),
    ):
        assert await meta_controller.get_login_info(request("system-token")) == {
            "is_system_pat": True,
            "brain_id": "default",
        }
        assert await meta_controller.get_login_info(request(LEGACY_PAT)) == {
            "is_system_pat": False,
            "brain_id": "demo",
        }


def test_mcp_guard_matches_existing_pats():
    brains = {
        "a" * 48: SimpleNamespace(pat="a" * 48, name_key="other"),
        LEGACY_PAT: SimpleNamespace(pat=LEGACY_PAT, name_key="demo"),
    }
    with patch.object(
        mcp_utils.data_adapter, "get_brain_by_pat", side_effect=brains.get
    ) as lookup, patch.object(
        mcp_utils.data_adapter,
        "get_brains_list",
        side_effect=AssertionError("guard must not scan every brain"),
    ), patch.object(mcp_utils.config, "brainpat_token", "system-token"):
        assert mcp_utils.guard_brainpat("system-token") is True
        assert mcp_utils.guard_brainpat(LEGACY_PAT) == "demo"
        assert mcp_utils.guard_brainpat(LEGACY_PAT, "other") is False
        assert mcp_utils.guard_brainpat(LEGACY_PAT, "demo") == "demo"
        assert mcp_utils.guard_brainpat("b" * 48) is False
        assert mcp_utils.guard_brainpat(None) is False
        assert mcp_utils.guard_brainpat("") is False
    assert all(call.args[0] for call in lookup.call_args_list)


def test_middleware_checks_authoritative_pat_on_every_request():
    client = TestClient(_brain_app())
    original = SimpleNamespace(pat=LEGACY_PAT)
    replacement = SimpleNamespace(pat="r" * 48)
    with patch(
        "src.services.api.middlewares.auth.data_adapter.get_brain",
        side_effect=[original, replacement, replacement],
    ) as lookup:
        headers = {"BrainPAT": LEGACY_PAT}
        assert client.get("/ingest/test", headers=headers).status_code == 200
        assert client.get("/ingest/test", headers=headers).status_code == 401
        headers = {"Authorization": f"Bearer {replacement.pat}"}
        assert client.get("/ingest/test", headers=headers).status_code == 200
    assert lookup.call_count == 3
