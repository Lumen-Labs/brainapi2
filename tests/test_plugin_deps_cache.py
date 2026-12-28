from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.core.plugins import cli
from src.core.plugins.deps import COMPLETE_MARKER, DEPS_DIRNAME, dependency_key
from src.core.plugins.loader import PluginLoader
from plugin_test_helpers import DummyContext, FakeRegistry, plugin_archive, snapshot_tree, write_plugin

LAZY_MAIN = (
    "def register(context):\n"
    "    def handler():\n"
    "        import {module}\n"
    "        return {module}.VALUE\n"
    "    context.loaded.append(handler)\n"
)


@pytest.fixture(autouse=True)
def restore_sys_path():
    original = list(sys.path)
    modules = set(sys.modules)
    yield
    sys.path[:] = original
    for name in set(sys.modules) - modules:
        if name.startswith("lazydep_"):
            sys.modules.pop(name, None)


class FakeInstaller:
    def __init__(self, fail: bool = False):
        self.calls: list[list[str]] = []
        self.fail = fail

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        if self.fail:
            raise subprocess.CalledProcessError(1, cmd, stderr=b"network unreachable")
        target = Path(cmd[cmd.index("--target") + 1])
        target.mkdir(parents=True, exist_ok=True)
        for package in cmd[cmd.index("--target") + 2:]:
            module = package.split("==")[0].replace("-", "_")
            (target / f"{module}.py").write_text("VALUE = 42\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)


def _loader(root: Path) -> PluginLoader:
    return PluginLoader(root, DummyContext(), brainapi_version="2.19.1", desired=[], strict=False)


def test_dependencies_install_once_into_the_plugins_volume(tmp_path, monkeypatch):
    installer = FakeInstaller()
    monkeypatch.setattr("src.core.plugins.deps.subprocess.run", installer)
    write_plugin(tmp_path, "alpha", main=LAZY_MAIN.format(module="lazydep_alpha"), pip_dependencies=["lazydep-alpha==1.0"])

    assert _loader(tmp_path).load_all() == {"alpha": True}
    key = dependency_key(["lazydep-alpha==1.0"])
    deps_dir = tmp_path / DEPS_DIRNAME / key
    assert (deps_dir / COMPLETE_MARKER).exists()
    assert len(installer.calls) == 1
    assert "--target" in installer.calls[0]

    assert _loader(tmp_path).load_all() == {"alpha": True}
    assert len(installer.calls) == 1


def test_lazily_imported_dependency_is_importable_after_load(tmp_path, monkeypatch):
    monkeypatch.setattr("src.core.plugins.deps.subprocess.run", FakeInstaller())
    write_plugin(tmp_path, "beta", main=LAZY_MAIN.format(module="lazydep_beta"), pip_dependencies=["lazydep-beta"])
    loader = _loader(tmp_path)

    assert loader.load_all() == {"beta": True}
    handler = loader.context.loaded[0]
    assert handler() == 42


def test_distinct_dependency_sets_get_distinct_keys_and_unused_ones_are_pruned(tmp_path, monkeypatch):
    monkeypatch.setattr("src.core.plugins.deps.subprocess.run", FakeInstaller())
    write_plugin(tmp_path, "one", main=LAZY_MAIN.format(module="lazydep_one"), pip_dependencies=["lazydep-one"])
    write_plugin(tmp_path, "two", main=LAZY_MAIN.format(module="lazydep_two"), pip_dependencies=["lazydep-two"])
    _loader(tmp_path).load_all(prune_dependencies=True)

    key_one = dependency_key(["lazydep-one"])
    key_two = dependency_key(["lazydep-two"])
    assert key_one != key_two
    assert {p.name for p in (tmp_path / DEPS_DIRNAME).iterdir()} == {key_one, key_two}

    import shutil

    shutil.rmtree(tmp_path / "two")
    _loader(tmp_path).load_all(prune_dependencies=False)
    assert (tmp_path / DEPS_DIRNAME / key_two).exists()
    _loader(tmp_path).load_all(prune_dependencies=True)
    assert {p.name for p in (tmp_path / DEPS_DIRNAME).iterdir()} == {key_one}


def test_warmed_plugin_loads_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr("src.core.plugins.deps.subprocess.run", FakeInstaller())
    write_plugin(tmp_path, "gamma", main=LAZY_MAIN.format(module="lazydep_gamma"), pip_dependencies=["lazydep-gamma"])
    assert _loader(tmp_path).load_all() == {"gamma": True}

    offline = FakeInstaller(fail=True)
    monkeypatch.setattr("src.core.plugins.deps.subprocess.run", offline)
    loader = _loader(tmp_path)
    assert loader.load_all() == {"gamma": True}
    assert offline.calls == []


def test_dependency_failure_is_reported_as_load_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("src.core.plugins.deps.subprocess.run", FakeInstaller(fail=True))
    write_plugin(tmp_path, "delta", pip_dependencies=["lazydep-delta"])
    loader = _loader(tmp_path)

    assert loader.load_all() == {"delta": False}
    assert "network unreachable" in loader.results[0].error
    assert not (tmp_path / DEPS_DIRNAME / dependency_key(["lazydep-delta"])).exists()


def test_deps_paths_survive_plugin_import_isolation():
    deps_entry = "/app/plugins/.deps/abc123"
    assert PluginLoader._is_plugin_path("/app/plugins/chatbot") is True
    assert PluginLoader._is_plugin_path(deps_entry) is False


def test_cli_install_warms_dependencies_before_swapping(tmp_path, monkeypatch):
    installer = FakeInstaller()
    monkeypatch.setattr("src.core.plugins.deps.subprocess.run", installer)
    registry = FakeRegistry()
    registry.add("chatbot", "1.0.0", plugin_archive("chatbot", "1.0.0", pip_dependencies=["lazydep-chat"]))
    monkeypatch.setattr(cli, "_get_manager", lambda: registry.manager(tmp_path))

    result = CliRunner().invoke(cli.app, ["plugins", "install", "chatbot", "--version", "1.0.0"])

    assert result.exit_code == 0, result.output
    assert (tmp_path / DEPS_DIRNAME / dependency_key(["lazydep-chat"]) / COMPLETE_MARKER).exists()
    assert len(installer.calls) == 1


def test_cli_dependency_failure_exits_6_and_keeps_previous_version(tmp_path, monkeypatch):
    monkeypatch.setattr("src.core.plugins.deps.subprocess.run", FakeInstaller(fail=True))
    registry = FakeRegistry()
    registry.add("chatbot", "2.0.0", plugin_archive("chatbot", "2.0.0", pip_dependencies=["lazydep-chat2"]))
    write_plugin(tmp_path, "chatbot", "1.0.0")
    before = snapshot_tree(tmp_path)
    monkeypatch.setattr(cli, "_get_manager", lambda: registry.manager(tmp_path))

    result = CliRunner().invoke(cli.app, ["plugins", "install", "chatbot", "--version", "2.0.0"])

    assert result.exit_code == 6, result.output
    assert snapshot_tree(tmp_path) == before
