from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.plugins.celery_discovery import discover_plugin_celery
from src.core.plugins.loader import PluginLoader
from src.core.plugins.report import read_status_file, redact_error, status_path
from src.core.plugins.specs import PluginSpec
from src.services.api.errors import install_error_handlers
from src.services.api.middlewares.auth import BrainPATMiddleware
from src.services.api.routes.plugin_status import plugin_status_router
from plugin_test_helpers import DummyContext, write_plugin

FAILING_MAIN = "def register(context):\n    raise RuntimeError('boom')\n"


def _loader(root: Path, **kwargs) -> PluginLoader:
    kwargs.setdefault("desired", [])
    kwargs.setdefault("strict", False)
    return PluginLoader(root, DummyContext(), brainapi_version="2.19.1", **kwargs)


def test_status_file_lists_good_and_failing_plugins(tmp_path):
    write_plugin(tmp_path, "good", "1.0.0")
    write_plugin(tmp_path, "bad", "0.1.0", main=FAILING_MAIN)
    loader = _loader(tmp_path)

    results = loader.load_all()
    loader.write_status("api")

    assert results == {"good": True, "bad": False}
    report = json.loads(status_path(tmp_path, "api").read_text(encoding="utf-8"))
    assert report["service"] == "api"
    assert report["brainapiVersion"] == "2.19.1"
    assert report["ok"] is False
    by_name = {p["name"]: p for p in report["plugins"]}
    assert by_name["good"]["loaded"] is True
    assert by_name["good"]["error"] is None
    assert by_name["good"]["version"] == "1.0.0"
    assert by_name["bad"]["loaded"] is False
    assert by_name["bad"]["status"] == "failed"
    assert "boom" in by_name["bad"]["error"]
    assert set(by_name["good"]) >= {"name", "version", "loaded", "error", "priority", "brainapiVersion", "durationMs"}


def test_status_file_is_written_before_fail_policy_raises(tmp_path, monkeypatch):
    import src.services.api.app as api_app

    write_plugin(tmp_path, "bad", "0.1.0", main=FAILING_MAIN)
    monkeypatch.setattr(api_app, "PLUGINS_DIR", tmp_path)
    monkeypatch.setenv("PLUGINS_DIR", str(tmp_path))
    monkeypatch.delenv("PLUGINS_EXTRA_DIR", raising=False)
    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("PLUGIN_FAILURE_POLICY", "fail")
    monkeypatch.delenv("BRAINAPI_PLUGINS", raising=False)

    async def run():
        async with api_app.lifespan(FastAPI()):
            pass

    with patch.object(api_app, "start_runtime_monitoring"), patch.object(api_app, "stop_runtime_monitoring"):
        with pytest.raises(RuntimeError, match="Required plugins failed to load: bad"):
            asyncio.run(run())

    report = read_status_file(tmp_path, "api")
    assert report is not None
    assert report["policy"] == "fail"
    assert report["plugins"][0]["name"] == "bad"
    assert report["plugins"][0]["loaded"] is False


def _status_app(plugins_dir: Path) -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)
    app.add_middleware(BrainPATMiddleware)
    app.include_router(plugin_status_router)
    app.state.plugins_dir = plugins_dir
    return app


def test_system_plugins_endpoint_requires_system_pat(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINPAT_TOKEN", "system-token")
    write_plugin(tmp_path, "good", "1.0.0")
    loader = _loader(tmp_path)
    loader.load_all()
    loader.write_status("mcp")
    app = _status_app(tmp_path)
    app.state.plugin_report = loader.report("api")
    client = TestClient(app)

    ok = client.get("/system/plugins", headers={"BrainPAT": "system-token"})
    assert ok.status_code == 200
    body = ok.json()
    assert set(body) == {"services", "install", "catalog"}
    assert set(body["services"]) == {"api", "mcp", "worker"}
    assert body["services"]["api"]["service"] == "api"
    assert body["services"]["mcp"]["plugins"][0]["name"] == "good"
    assert body["services"]["worker"] is None
    assert body["install"] is None

    denied = client.get("/system/plugins", headers={"BrainPAT": "brain-scoped-token"})
    assert denied.status_code == 401
    assert client.get("/system/plugins").status_code == 401


def test_status_errors_never_contain_environment_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    write_plugin(
        tmp_path,
        "leaky",
        main="import os\ndef register(context):\n    raise RuntimeError('key=' + os.environ['OPENAI_API_KEY'])\n",
    )
    loader = _loader(tmp_path)
    loader.load_all()
    loader.write_status("api")

    raw = status_path(tmp_path, "api").read_text(encoding="utf-8")
    assert "sk-test-secret" not in raw
    assert "[redacted]" in raw


def test_redact_error_truncates_and_keeps_paths():
    env = {"PLUGINS_DIR": "/app/plugins", "MONGO_URI": "mongodb://user:pw@host/db"}
    text = redact_error("failed at /app/plugins/x with mongodb://user:pw@host/db " + "y" * 600, env)
    assert "/app/plugins/x" in text
    assert "mongodb://user:pw@host/db" not in text
    assert len(text) <= 500


def test_missing_desired_plugins_are_reported_without_failing_policy(tmp_path):
    write_plugin(tmp_path, "good", "1.0.0")
    loader = _loader(
        tmp_path,
        desired=[PluginSpec("good", "1.0.0"), PluginSpec("absent", "2.0.0")],
    )
    results = loader.load_all()
    report = loader.report("api")

    assert results == {"good": True}
    by_name = {p["name"]: p for p in report["plugins"]}
    assert by_name["absent"]["status"] == "missing"
    assert by_name["absent"]["loaded"] is False
    assert by_name["good"]["matchesDesired"] is True
    assert report["summary"]["missing"] == 1
    assert report["ok"] is False


def test_version_drift_from_desired_marks_report_not_ok(tmp_path):
    write_plugin(tmp_path, "good", "1.0.0")
    loader = _loader(tmp_path, desired=[PluginSpec("good", "1.1.0")])
    loader.load_all()
    report = loader.report("api")
    entry = report["plugins"][0]
    assert entry["loaded"] is True
    assert entry["desiredVersion"] == "1.1.0"
    assert entry["matchesDesired"] is False
    assert report["ok"] is False


def test_all_desired_loaded_is_ok(tmp_path):
    write_plugin(tmp_path, "good", "1.0.0")
    loader = _loader(tmp_path, desired=[PluginSpec("good", "1.0.0", "a" * 64)])
    loader.load_all()
    report = loader.report("api")
    assert report["ok"] is True
    assert report["desired"] == [{"name": "good", "version": "1.0.0", "sha256": "a" * 64}]


def test_strict_mode_skips_unlisted_plugins(tmp_path):
    write_plugin(tmp_path, "listed", "1.0.0")
    write_plugin(tmp_path, "stale", "1.0.0")
    loader = _loader(tmp_path, desired=[PluginSpec("listed", "1.0.0")], strict=True)
    results = loader.load_all()
    report = loader.report("api")

    assert results == {"listed": True}
    by_name = {p["name"]: p for p in report["plugins"]}
    assert by_name["stale"]["status"] == "skipped"
    assert report["strict"] is True
    assert report["ok"] is True


def _write_worker_plugin(root: Path, name: str, *, tasks: str = "", **kwargs) -> Path:
    plugin_dir = write_plugin(root, name, **kwargs)
    (plugin_dir / "workers").mkdir()
    (plugin_dir / "workers" / "celery.py").write_text(
        f"QUEUES = ('{name}_queue',)\nROUTES = {{'{name}.task': {{'queue': '{name}_queue'}}}}\n",
        encoding="utf-8",
    )
    (plugin_dir / "workers" / "tasks.py").write_text(tasks or "VALUE = 1\n", encoding="utf-8")
    return plugin_dir


def test_worker_discovery_writes_status_and_applies_compatibility(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUGIN_FAILURE_POLICY", "warn")
    _write_worker_plugin(tmp_path, "good")
    _write_worker_plugin(tmp_path, "future", brainapi_version=">=99.0")
    _write_worker_plugin(tmp_path, "broken", tasks="raise ImportError('nope')\n")
    write_plugin(tmp_path, "apionly")

    queues, routes, _beat = discover_plugin_celery(tmp_path, brainapi_version="2.19.1", desired=[], strict=False)

    assert queues == ("good_queue",)
    assert routes == {"good.task": {"queue": "good_queue"}}
    report = read_status_file(tmp_path, "worker")
    by_name = {p["name"]: p for p in report["plugins"]}
    assert by_name["good"]["status"] == "loaded"
    assert by_name["future"]["status"] == "incompatible"
    assert by_name["broken"]["status"] == "failed"
    assert "nope" in by_name["broken"]["error"]
    assert by_name["apionly"]["status"] == "skipped"


def test_worker_discovery_enforces_fail_policy_after_writing_status(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUGIN_FAILURE_POLICY", "fail")
    _write_worker_plugin(tmp_path, "broken", tasks="raise ImportError('nope')\n")

    with pytest.raises(RuntimeError, match="broken"):
        discover_plugin_celery(tmp_path, brainapi_version="2.19.1", desired=[], strict=False)
    assert read_status_file(tmp_path, "worker")["plugins"][0]["status"] == "failed"


def test_status_file_is_not_written_when_plugins_dir_is_absent(tmp_path):
    loader = _loader(tmp_path / "missing")
    loader.load_all()
    loader.write_status("api")
    assert not (tmp_path / "missing").exists()


def _write_runtime_plugin(root: Path, name: str, runtime: str, *, main: str = "def register(context):\n    context.loaded.append(True)\n") -> Path:
    plugin_dir = write_plugin(root, name, main=main)
    manifest = (plugin_dir / "plugin.yaml").read_text(encoding="utf-8")
    (plugin_dir / "plugin.yaml").write_text(manifest + f"runtime: {runtime}\n", encoding="utf-8")
    return plugin_dir


def test_sandboxed_plugins_are_not_loaded_in_process(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUGIN_FAILURE_POLICY", "fail")
    _write_runtime_plugin(tmp_path, "boxed", "sandboxed")
    _write_runtime_plugin(tmp_path, "either", "both")
    write_plugin(tmp_path, "local")
    context = DummyContext()
    loader = PluginLoader(tmp_path, context, brainapi_version="2.19.1", desired=[], strict=False)

    results = loader.load_all()
    loader.write_status("api")

    assert results == {"either": True, "local": True}
    assert "boxed" not in loader.loaded_plugins
    assert set(loader.loaded_plugins) == {"either", "local"}
    report = read_status_file(tmp_path, "api")
    by_name = {p["name"]: p for p in report["plugins"]}
    assert by_name["boxed"]["status"] == "skipped"
    assert by_name["boxed"]["loaded"] is False
    assert "in-process" in by_name["boxed"]["error"]
    assert by_name["either"]["status"] == "loaded"
    assert by_name["local"]["status"] == "loaded"


def test_both_runtime_plugins_stay_out_of_process_after_sandbox_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUGIN_FAILURE_POLICY", "fail")
    state = tmp_path / "plugin-state"
    state.mkdir()
    monkeypatch.setenv("PLUGIN_SANDBOX_STATE_DIR", str(state))
    _write_runtime_plugin(tmp_path, "either", "both")
    write_plugin(tmp_path, "local")
    loader = PluginLoader(tmp_path, DummyContext(), brainapi_version="2.19.1", desired=[], strict=False)

    results = loader.load_all()
    loader.write_status("api")

    assert results == {"local": True}
    assert set(loader.loaded_plugins) == {"local"}
    report = read_status_file(tmp_path, "api")
    by_name = {p["name"]: p for p in report["plugins"]}
    assert by_name["either"]["status"] == "skipped"
    assert "in-process" in by_name["either"]["error"]


def test_worker_discovery_skips_sandboxed_plugins(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUGIN_FAILURE_POLICY", "fail")
    boxed = _write_worker_plugin(tmp_path, "boxed")
    manifest = (boxed / "plugin.yaml").read_text(encoding="utf-8")
    (boxed / "plugin.yaml").write_text(manifest + "runtime: sandboxed\n", encoding="utf-8")
    both = _write_worker_plugin(tmp_path, "either")
    manifest = (both / "plugin.yaml").read_text(encoding="utf-8")
    (both / "plugin.yaml").write_text(manifest + "runtime: both\n", encoding="utf-8")

    queues, routes, _beat = discover_plugin_celery(tmp_path, brainapi_version="2.19.1", desired=[], strict=False)

    assert queues == ("either_queue",)
    assert routes == {"either.task": {"queue": "either_queue"}}
    report = read_status_file(tmp_path, "worker")
    by_name = {p["name"]: p for p in report["plugins"]}
    assert by_name["boxed"]["status"] == "skipped"
    assert "in-process" in by_name["boxed"]["error"]
    assert by_name["either"]["status"] == "loaded"


def test_worker_discovery_skips_both_runtime_after_sandbox_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUGIN_FAILURE_POLICY", "fail")
    state = tmp_path / "plugin-state"
    state.mkdir()
    monkeypatch.setenv("PLUGIN_SANDBOX_STATE_DIR", str(state))
    both = _write_worker_plugin(tmp_path, "either")
    manifest = (both / "plugin.yaml").read_text(encoding="utf-8")
    (both / "plugin.yaml").write_text(manifest + "runtime: both\n", encoding="utf-8")

    queues, routes, _beat = discover_plugin_celery(tmp_path, brainapi_version="2.19.1", desired=[], strict=False)

    assert queues == ()
    assert routes == {}
    report = read_status_file(tmp_path, "worker")
    by_name = {p["name"]: p for p in report["plugins"]}
    assert by_name["either"]["status"] == "skipped"
