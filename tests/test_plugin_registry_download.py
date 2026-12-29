from __future__ import annotations

import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from src.core.plugins import cli
from src.core.plugins.catalog import PluginManifestCatalog
from src.core.plugins.errors import (
    PluginIntegrityError,
    PluginManifestMismatchError,
    PluginRegistryUnavailableError,
    UnsafePluginArchiveError,
)
from src.core.plugins.loader import PluginLoader
from src.core.plugins.registry import INSTALL_RECORD_FILENAME, PluginRegistryClient, read_install_record
from plugin_test_helpers import (
    REGISTRY_URL,
    DummyContext,
    FakeRegistry,
    build_archive,
    manifest_text,
    plugin_archive,
    sha256_hex,
    snapshot_tree,
    write_plugin,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_tmp(tmp_path, monkeypatch):
    work = tmp_path / "tmp" / "inner"
    work.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", str(work))
    return work


def _run_cli(monkeypatch, manager, args):
    monkeypatch.setattr(cli, "_get_manager", lambda: manager)
    return CliRunner().invoke(cli.app, args)


def test_archive_with_parent_traversal_is_rejected(tmp_path, isolated_tmp):
    registry = FakeRegistry()
    archive = build_archive(
        {
            "plugin.yaml": manifest_text("evil"),
            "main.py": "def register(context):\n    pass\n",
            "../../evil.py": "print('owned')\n",
        }
    )
    registry.add("evil", "1.0.0", archive)
    plugins_dir = tmp_path / "plugins"

    with pytest.raises(UnsafePluginArchiveError):
        registry.client().download("evil", "1.0.0", target_dir=plugins_dir)

    assert not list(tmp_path.rglob("evil.py"))
    assert not (plugins_dir / "evil").exists()
    assert list(isolated_tmp.iterdir()) == []


def test_archive_with_symlink_is_rejected(tmp_path, isolated_tmp):
    def add_symlink(tar: tarfile.TarFile) -> None:
        info = tarfile.TarInfo(name="passwd")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)

    registry = FakeRegistry()
    archive = build_archive(
        {"plugin.yaml": manifest_text("linky"), "main.py": "def register(c):\n    pass\n"},
        extra=add_symlink,
    )
    registry.add("linky", "1.0.0", archive)
    plugins_dir = tmp_path / "plugins"

    with pytest.raises(UnsafePluginArchiveError, match="link"):
        registry.client().download("linky", "1.0.0", target_dir=plugins_dir)
    assert not (plugins_dir / "linky").exists()


def test_failed_copy_keeps_previous_version_intact_and_loadable(tmp_path, monkeypatch):
    registry = FakeRegistry()
    registry.add("chatbot", "2.0.0", plugin_archive("chatbot", "2.0.0"))
    plugins_dir = tmp_path / "plugins"
    write_plugin(plugins_dir, "chatbot", "1.0.0")
    before = snapshot_tree(plugins_dir)

    def exploding_copytree(src, dst, *args, **kwargs):
        Path(dst).mkdir(parents=True)
        (Path(dst) / "partial.txt").write_text("half", encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr("src.core.plugins.registry.shutil.copytree", exploding_copytree)
    with pytest.raises(OSError, match="disk full"):
        registry.client().download("chatbot", "2.0.0", target_dir=plugins_dir)

    assert snapshot_tree(plugins_dir) == before
    assert [p.name for p in plugins_dir.iterdir()] == ["chatbot"]
    loader = PluginLoader(plugins_dir, DummyContext(), brainapi_version="2.19.1", desired=[], strict=False)
    assert loader.load_all() == {"chatbot": True}


def test_oversized_archive_is_rejected_without_reading_everything(tmp_path):
    chunks_sent = []

    def body():
        for _ in range(100):
            chunks_sent.append(1)
            yield b"x" * 512

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body())

    client = PluginRegistryClient(REGISTRY_URL, transport=httpx.MockTransport(handler), max_archive_size=2048)
    with pytest.raises(UnsafePluginArchiveError, match="limit"):
        client.download("big", "1.0.0", target_dir=tmp_path / "plugins")
    assert len(chunks_sent) < 100
    assert not (tmp_path / "plugins" / "big").exists()


def test_declared_oversized_archive_is_rejected(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 4096)

    client = PluginRegistryClient(REGISTRY_URL, transport=httpx.MockTransport(handler), max_archive_size=1024)
    with pytest.raises(UnsafePluginArchiveError, match="limit"):
        client.download("big", "1.0.0", target_dir=tmp_path / "plugins")


def test_manifest_name_mismatch_is_rejected(tmp_path):
    registry = FakeRegistry()
    registry.add("foo", "1.0.0", plugin_archive("bar", "1.0.0"))
    with pytest.raises(PluginManifestMismatchError, match="is not the requested plugin"):
        registry.client().download("foo", "1.0.0", target_dir=tmp_path / "plugins")
    assert not (tmp_path / "plugins" / "foo").exists()
    assert not (tmp_path / "plugins" / "bar").exists()


def test_manifest_version_mismatch_is_rejected(tmp_path):
    registry = FakeRegistry()
    registry.add("foo", "1.0.1", plugin_archive("foo", "1.0.0"))
    with pytest.raises(PluginManifestMismatchError):
        registry.client().download("foo", "1.0.1", target_dir=tmp_path / "plugins")


def test_correct_digest_installs_and_records_checksum(tmp_path, monkeypatch):
    registry = FakeRegistry()
    archive = plugin_archive("chatbot", "1.2.0")
    registry.add("chatbot", "1.2.0", archive)
    plugins_dir = tmp_path / "plugins"

    result = _run_cli(
        monkeypatch,
        registry.manager(plugins_dir),
        ["plugins", "install", "chatbot", "--version", "1.2.0", "--sha256", sha256_hex(archive)],
    )

    assert result.exit_code == 0, result.output
    record = read_install_record(plugins_dir / "chatbot")
    assert record["sha256"] == sha256_hex(archive)
    assert record["version"] == "1.2.0"
    assert [m.name for m in PluginManifestCatalog(plugins_dir).discover()] == ["chatbot"]


def test_wrong_digest_exits_4_and_keeps_existing_version(tmp_path, monkeypatch):
    registry = FakeRegistry()
    registry.add("chatbot", "1.2.0", plugin_archive("chatbot", "1.2.0"))
    plugins_dir = tmp_path / "plugins"
    write_plugin(plugins_dir, "chatbot", "1.1.0")
    before = snapshot_tree(plugins_dir)

    result = _run_cli(
        monkeypatch,
        registry.manager(plugins_dir),
        ["plugins", "install", "chatbot", "--version", "1.2.0", "--sha256", "0" * 64],
    )

    assert result.exit_code == 4, result.output
    assert snapshot_tree(plugins_dir) == before


def test_registry_header_mismatch_is_an_integrity_error(tmp_path):
    registry = FakeRegistry()
    registry.add("chatbot", "1.2.0", plugin_archive("chatbot", "1.2.0"))
    registry.header_overrides[("chatbot", "1.2.0")] = "a" * 64
    with pytest.raises(PluginIntegrityError):
        registry.client().download("chatbot", "1.2.0", target_dir=tmp_path / "plugins")
    assert not (tmp_path / "plugins" / "chatbot").exists()


@pytest.mark.parametrize("digest", ["A" * 64, "abc", "g" * 64, "0" * 63])
def test_malformed_digest_is_a_usage_error_before_any_network_call(monkeypatch, digest):
    def no_manager():
        raise AssertionError("manager must not be created")

    monkeypatch.setattr(cli, "_get_manager", no_manager)
    result = CliRunner().invoke(
        cli.app, ["plugins", "install", "chatbot", "--version", "1.2.0", "--sha256", digest]
    )
    assert result.exit_code == 2


def test_registry_unreachable_exits_5(tmp_path, monkeypatch):
    registry = FakeRegistry()
    registry.unavailable = True
    result = _run_cli(
        monkeypatch,
        registry.manager(tmp_path / "plugins"),
        ["plugins", "install", "chatbot", "--version", "1.2.0"],
    )
    assert result.exit_code == 5, result.output


def test_registry_5xx_is_unavailable(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    client = PluginRegistryClient(REGISTRY_URL, transport=httpx.MockTransport(handler))
    with pytest.raises(PluginRegistryUnavailableError):
        client.download("chatbot", "1.2.0", target_dir=tmp_path)


def test_pinned_install_with_matching_record_is_offline_safe(tmp_path):
    registry = FakeRegistry()
    archive = plugin_archive("chatbot", "1.2.0")
    registry.add("chatbot", "1.2.0", archive)
    plugins_dir = tmp_path / "plugins"
    manager = registry.manager(plugins_dir)
    manager.install("chatbot", "1.2.0", sha256=sha256_hex(archive))

    registry.unavailable = True
    registry.requests.clear()
    manifest, changed = manager.install_with_outcome("chatbot", "1.2.0", sha256=sha256_hex(archive))
    assert (manifest.version, changed) == ("1.2.0", False)
    assert registry.requests == []
    manifest, changed = manager.install_with_outcome("chatbot", "1.2.0")
    assert (manifest.version, changed) == ("1.2.0", False)


def test_unverified_install_is_reverified_but_kept_when_registry_is_down(tmp_path):
    registry = FakeRegistry()
    archive = plugin_archive("chatbot", "1.2.0")
    registry.add("chatbot", "1.2.0", archive)
    plugins_dir = tmp_path / "plugins"
    write_plugin(plugins_dir, "chatbot", "1.2.0")
    manager = registry.manager(plugins_dir)

    registry.unavailable = True
    manifest, changed = manager.install_with_outcome("chatbot", "1.2.0", sha256=sha256_hex(archive))
    assert (manifest.version, changed) == ("1.2.0", False)
    assert not (plugins_dir / "chatbot" / INSTALL_RECORD_FILENAME).exists()

    registry.unavailable = False
    manifest, changed = manager.install_with_outcome("chatbot", "1.2.0", sha256=sha256_hex(archive))
    assert changed is True
    assert read_install_record(plugins_dir / "chatbot")["sha256"] == sha256_hex(archive)


def test_different_recorded_digest_forces_reinstall(tmp_path):
    registry = FakeRegistry()
    old = plugin_archive("chatbot", "1.2.0")
    registry.add("chatbot", "1.2.0", old)
    plugins_dir = tmp_path / "plugins"
    manager = registry.manager(plugins_dir)
    manager.install("chatbot", "1.2.0")

    new = plugin_archive("chatbot", "1.2.0", main="def register(c):\n    c.loaded.append('new')\n")
    registry.add("chatbot", "1.2.0", new)
    _manifest, changed = manager.install_with_outcome("chatbot", "1.2.0", sha256=sha256_hex(new))
    assert changed is True
    assert "new" in (plugins_dir / "chatbot" / "main.py").read_text(encoding="utf-8")


def test_update_resolves_latest_instead_of_skipping(tmp_path):
    registry = FakeRegistry()
    registry.add("chatbot", "1.0.0", plugin_archive("chatbot", "1.0.0"))
    plugins_dir = tmp_path / "plugins"
    manager = registry.manager(plugins_dir)
    manager.install("chatbot", "1.0.0")

    registry.add("chatbot", "1.1.0", plugin_archive("chatbot", "1.1.0"))
    assert manager.install("chatbot").version == "1.0.0"
    assert manager.update("chatbot").version == "1.1.0"


def test_invalid_plugin_name_is_rejected(tmp_path):
    manager = FakeRegistry().manager(tmp_path)
    with pytest.raises(ValueError):
        manager.install("../escape", "1.0.0")
    assert manager.uninstall("../escape") is False


def test_catalog_ignores_internal_directories(tmp_path):
    write_plugin(tmp_path, "real")
    write_plugin(tmp_path, ".staging-real-abcd1234")
    write_plugin(tmp_path, ".old-real-abcd1234")
    assert [m.name for m in PluginManifestCatalog(tmp_path).discover()] == ["real"]


def test_entrypoint_delegates_to_plugins_sync():
    script = (ROOT / "entrypoint.sh").read_text(encoding="utf-8")
    assert "src.core.plugins.cli plugins sync" in script
    if shutil.which("bash"):
        subprocess.run(["bash", "-n", str(ROOT / "entrypoint.sh")], check=True)
