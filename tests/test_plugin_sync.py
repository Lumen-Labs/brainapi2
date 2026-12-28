from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from src.core.plugins import cli
from src.core.plugins.errors import (
    IncompatiblePluginError,
    PluginIntegrityError,
    PluginRegistryUnavailableError,
)
from src.core.plugins.manifest import PluginManifest
from src.core.plugins.report import read_status_file
from src.core.plugins.specs import PluginSpec, parse_plugin_spec, parse_plugin_specs
from src.core.plugins.sync import sync_plugins
from plugin_test_helpers import FakeRegistry, plugin_archive, sha256_hex

DIGEST = "ab" * 32


def test_spec_with_digest_passes_sha256():
    assert parse_plugin_spec(f"chatbot:1.2.0@{DIGEST}") == PluginSpec("chatbot", "1.2.0", DIGEST)


def test_spec_without_digest_has_no_sha256():
    assert parse_plugin_spec("chatbot:1.2.0") == PluginSpec("chatbot", "1.2.0", None)


def test_bare_name_installs_latest():
    assert parse_plugin_spec(" chatbot ") == PluginSpec("chatbot", "latest", None)


@pytest.mark.parametrize(
    "raw",
    [f"chatbot:1.2.0@{DIGEST.upper()}", "chatbot:1.2.0@abc", "../x:1.0", "chatbot:1.0;rm -rf /", "chat bot:1"],
)
def test_invalid_specs_are_rejected(raw):
    with pytest.raises(ValueError):
        parse_plugin_spec(raw)


def test_parse_specs_collects_invalid_entries_and_dedupes():
    specs, invalid = parse_plugin_specs("a:1.0, b ,,bad name:1, a:2.0")
    assert specs == [PluginSpec("b", "latest"), PluginSpec("a", "2.0")]
    assert invalid == ["bad name:1"]


class RecordingManager:
    brainapi_version = "2.19.1"

    def __init__(self, errors=None):
        self.calls = []
        self.errors = errors or {}

    def install_with_outcome(self, name, version="latest", sha256=None):
        self.calls.append((name, version, sha256))
        if name in self.errors:
            raise self.errors[name]
        return PluginManifest(name=name, version=version if version != "latest" else "9.9.9", entry_point="main.py"), True


def test_sync_passes_digests_and_versions_to_install():
    manager = RecordingManager()
    report = sync_plugins(manager, f"chatbot:1.2.0@{DIGEST},search:0.3.0,tools")

    assert manager.calls == [
        ("chatbot", "1.2.0", DIGEST),
        ("search", "0.3.0", None),
        ("tools", "latest", None),
    ]
    assert report["ok"] is True
    assert report["exitCode"] == 0
    assert [p["status"] for p in report["plugins"]] == ["installed"] * 3
    assert report["plugins"][2]["installedVersion"] == "9.9.9"


def test_sync_classifies_failures_with_agent_exit_codes():
    manager = RecordingManager(
        errors={
            "old": IncompatiblePluginError("requires BrainAPI >=99"),
            "tampered": PluginIntegrityError("checksum"),
            "offline": PluginRegistryUnavailableError("unreachable"),
        }
    )
    report = sync_plugins(manager, "old:1.0,tampered:1.0,offline:1.0,fine:1.0", unavailable_policy="fail")
    by_name = {p["name"]: p for p in report["plugins"]}

    assert (by_name["old"]["status"], by_name["old"]["exitCode"]) == ("incompatible", 3)
    assert (by_name["tampered"]["status"], by_name["tampered"]["exitCode"]) == ("integrity_failed", 4)
    assert (by_name["offline"]["status"], by_name["offline"]["exitCode"]) == ("registry_unavailable", 5)
    assert by_name["fine"]["status"] == "installed"
    assert report["exitCode"] == 1
    assert report["ok"] is False


def test_registry_outage_can_boot_without_the_plugin():
    manager = RecordingManager(errors={"offline": PluginRegistryUnavailableError("unreachable")})
    report = sync_plugins(manager, "offline:1.0,fine:1.0", unavailable_policy="skip")
    assert report["exitCode"] == 0
    assert report["ok"] is False
    assert report["registryUnavailablePolicy"] == "skip"

    manager = RecordingManager(errors={"bad": IncompatiblePluginError("nope")})
    assert sync_plugins(manager, "bad:1.0", unavailable_policy="skip")["exitCode"] == 1


def test_invalid_spec_fails_sync():
    report = sync_plugins(RecordingManager(), "good:1.0,bad name")
    assert report["exitCode"] == 1
    assert report["plugins"][0]["status"] == "invalid_spec"


def test_sync_errors_are_redacted(monkeypatch):
    monkeypatch.setenv("REGISTRY_TOKEN", "super-secret-token")
    manager = RecordingManager(errors={"x": RuntimeError("auth super-secret-token failed")})
    report = sync_plugins(manager, "x:1.0")
    assert "super-secret-token" not in json.dumps(report)


def test_cli_sync_installs_from_env_and_writes_install_report(tmp_path, monkeypatch):
    registry = FakeRegistry()
    archive = plugin_archive("chatbot", "1.2.0")
    registry.add("chatbot", "1.2.0", archive)
    monkeypatch.setattr(cli, "PLUGINS_DIR", tmp_path)
    monkeypatch.setattr(cli, "_get_manager", lambda: registry.manager(tmp_path))
    monkeypatch.setenv("BRAINAPI_PLUGINS", f"chatbot:1.2.0@{sha256_hex(archive)}")

    result = CliRunner().invoke(cli.app, ["plugins", "sync"])

    assert result.exit_code == 0, result.output
    assert "Installing plugin: chatbot v1.2.0" in result.output
    report = read_status_file(tmp_path, "install")
    assert report["plugins"][0]["status"] == "installed"
    assert report["plugins"][0]["sha256"] == sha256_hex(archive)

    result = CliRunner().invoke(cli.app, ["plugins", "sync"])
    assert result.exit_code == 0
    assert read_status_file(tmp_path, "install")["plugins"][0]["status"] == "already_installed"


def test_cli_sync_skip_policy_boots_when_registry_is_down(tmp_path, monkeypatch):
    registry = FakeRegistry()
    registry.unavailable = True
    monkeypatch.setattr(cli, "PLUGINS_DIR", tmp_path)
    monkeypatch.setattr(cli, "_get_manager", lambda: registry.manager(tmp_path))
    monkeypatch.setenv("BRAINAPI_PLUGINS", "chatbot:1.2.0")

    monkeypatch.setenv("PLUGIN_REGISTRY_UNAVAILABLE_POLICY", "fail")
    assert CliRunner().invoke(cli.app, ["plugins", "sync"]).exit_code == 1

    monkeypatch.setenv("PLUGIN_REGISTRY_UNAVAILABLE_POLICY", "skip")
    assert CliRunner().invoke(cli.app, ["plugins", "sync"]).exit_code == 0
    assert read_status_file(tmp_path, "install")["plugins"][0]["status"] == "registry_unavailable"


def test_legacy_install_and_uninstall_commands_still_work(tmp_path, monkeypatch):
    registry = FakeRegistry()
    registry.add("chatbot", "1.0.0", plugin_archive("chatbot", "1.0.0"))
    monkeypatch.setattr(cli, "_get_manager", lambda: registry.manager(tmp_path))
    runner = CliRunner()

    installed = runner.invoke(cli.app, ["plugins", "install", "chatbot"])
    assert installed.exit_code == 0, installed.output
    assert "Installed chatbot v1.0.0" in installed.output
    listed = runner.invoke(cli.app, ["plugins", "list"])
    assert "chatbot v1.0.0" in listed.output
    removed = runner.invoke(cli.app, ["plugins", "uninstall", "chatbot"])
    assert removed.exit_code == 0
    assert not (tmp_path / "chatbot").exists()
    assert runner.invoke(cli.app, ["plugins", "uninstall", "chatbot"]).exit_code == 1
