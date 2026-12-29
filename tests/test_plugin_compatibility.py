from __future__ import annotations

import logging
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from src.core.plugins import cli
from src.core.plugins.catalog import PluginManifestCatalog
from src.core.plugins.errors import IncompatiblePluginError
from src.core.plugins.loader import PluginLoader
from src.core.plugins.manifest import PluginManifest, check_brainapi_compatibility
from plugin_test_helpers import (
    DummyContext,
    FakeRegistry,
    plugin_archive,
    snapshot_tree,
    write_plugin,
)

REGISTER_TRACKING = (
    "CALLS = []\n"
    "def register(context):\n"
    "    context.loaded.append('registered')\n"
)


def _load_single(root, brainapi_version="2.19.1.dev0"):
    manifest = PluginManifestCatalog(root).discover(validate=True)[0]
    loader = PluginLoader(root, DummyContext(), brainapi_version=brainapi_version, desired=[], strict=False)
    return loader, loader.load(manifest)


def test_incompatible_plugin_is_not_registered_and_deps_are_not_installed(tmp_path):
    write_plugin(
        tmp_path,
        "future",
        main=REGISTER_TRACKING,
        brainapi_version=">=99.0",
        pip_dependencies=["left-pad==1.0"],
    )
    with patch("src.core.plugins.deps.subprocess.run") as run:
        loader, loaded = _load_single(tmp_path)

    assert loaded is False
    assert loader.context.loaded == []
    run.assert_not_called()
    result = loader.results[0]
    assert result.status == "incompatible"
    assert "requires BrainAPI >=99.0" in result.error


def test_plugin_without_brainapi_version_loads(tmp_path):
    write_plugin(tmp_path, "legacy", main=REGISTER_TRACKING)
    loader, loaded = _load_single(tmp_path)
    assert loaded is True
    assert loader.context.loaded == ["registered"]


def test_prerelease_running_version_satisfies_minimum(tmp_path):
    write_plugin(tmp_path, "modern", main=REGISTER_TRACKING, brainapi_version=">=2.17.0")
    loader, loaded = _load_single(tmp_path, brainapi_version="2.19.1.dev0")
    assert loaded is True


def test_invalid_specifier_fails_with_clear_log(tmp_path, caplog):
    write_plugin(tmp_path, "weird", main=REGISTER_TRACKING, brainapi_version="banana")
    with caplog.at_level(logging.ERROR, logger="brainapi.plugins"):
        loader, loaded = _load_single(tmp_path)
    assert loaded is False
    assert loader.context.loaded == []
    assert any("invalid brainapi_version" in record.getMessage() for record in caplog.records)
    assert any("is not compatible" in record.getMessage() for record in caplog.records)


def test_check_brainapi_compatibility_helper():
    manifest = PluginManifest(name="x", version="1", entry_point="main.py", brainapi_version=">=2.17,<3")
    assert check_brainapi_compatibility(manifest, "2.19.1.dev0") is None
    assert "requires BrainAPI" in check_brainapi_compatibility(manifest, "3.0.0")


def test_skip_version_check_only_in_development(tmp_path, monkeypatch):
    write_plugin(tmp_path, "future", main=REGISTER_TRACKING, brainapi_version=">=99.0")
    monkeypatch.setenv("PLUGIN_SKIP_VERSION_CHECK", "1")
    monkeypatch.setenv("ENV", "production")
    _loader, loaded = _load_single(tmp_path)
    assert loaded is False

    monkeypatch.setenv("ENV", "development")
    _loader, loaded = _load_single(tmp_path)
    assert loaded is True


def _run_cli(monkeypatch, manager, args):
    monkeypatch.setattr(cli, "_get_manager", lambda: manager)
    return CliRunner().invoke(cli.app, args)


def test_cli_install_of_incompatible_archive_exits_3_and_leaves_plugins_dir_unchanged(tmp_path, monkeypatch):
    registry = FakeRegistry()
    registry.add("chatbot", "2.0.0", plugin_archive("chatbot", "2.0.0", brainapi_version=">=99.0"))
    write_plugin(tmp_path, "chatbot", "1.0.0")
    before = snapshot_tree(tmp_path)

    result = _run_cli(
        monkeypatch,
        registry.manager(tmp_path),
        ["plugins", "install", "chatbot", "--version", "2.0.0"],
    )

    assert result.exit_code == 3, result.output
    assert "requires BrainAPI" in result.output
    assert snapshot_tree(tmp_path) == before
    assert not any(p.name.startswith(".staging-") for p in tmp_path.iterdir())


def test_installed_plugin_is_rechecked_against_the_running_image(tmp_path, monkeypatch):
    registry = FakeRegistry()
    write_plugin(tmp_path, "chatbot", "1.0.0", brainapi_version="<2.0")

    result = _run_cli(
        monkeypatch,
        registry.manager(tmp_path, brainapi_version="2.19.1"),
        ["plugins", "install", "chatbot", "--version", "1.0.0"],
    )

    assert result.exit_code == 3, result.output
    assert registry.requests == []


def test_manager_raises_incompatible_error(tmp_path):
    registry = FakeRegistry()
    registry.add("chatbot", "2.0.0", plugin_archive("chatbot", "2.0.0", brainapi_version=">=99.0"))
    with pytest.raises(IncompatiblePluginError):
        registry.manager(tmp_path).install("chatbot", "2.0.0")
    assert not (tmp_path / "chatbot").exists()
