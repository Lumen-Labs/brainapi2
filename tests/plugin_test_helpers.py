from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path
from typing import Callable, Iterable, Optional

import httpx

from src.core.plugins.manager import PluginManager
from src.core.plugins.manifest import MANIFEST_FILENAME
from src.core.plugins.registry import PluginRegistryClient

REGISTRY_URL = "https://registry.test"
REGISTER_OK = "def register(context):\n    context.loaded.append(__name__)\n"


class DummyContext:
    def __init__(self):
        self.loaded: list = []


def manifest_text(
    name: str,
    version: str = "1.0.0",
    *,
    entry_point: str = "main.py",
    brainapi_version: Optional[str] = None,
    pip_dependencies: Optional[list[str]] = None,
    priority: int = 100,
) -> str:
    lines = [
        f"name: {name}",
        f"version: \"{version}\"",
        f"entry_point: \"{entry_point}\"",
        f"priority: {priority}",
    ]
    if brainapi_version is not None:
        lines.append(f"brainapi_version: \"{brainapi_version}\"")
    if pip_dependencies:
        lines.append("pip_dependencies:")
        lines.extend(f"  - \"{dep}\"" for dep in pip_dependencies)
    return "\n".join(lines) + "\n"


def write_plugin(
    root: Path,
    name: str,
    version: str = "1.0.0",
    *,
    main: str = REGISTER_OK,
    **manifest_kwargs,
) -> Path:
    plugin_dir = root / name
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / MANIFEST_FILENAME).write_text(
        manifest_text(name, version, **manifest_kwargs), encoding="utf-8"
    )
    (plugin_dir / "main.py").write_text(main, encoding="utf-8")
    return plugin_dir


def build_archive(
    files: dict[str, str],
    *,
    prefix: str = "",
    extra: Optional[Callable[[tarfile.TarFile], None]] = None,
) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path, content in files.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name=f"{prefix}{path}")
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
        if extra is not None:
            extra(tar)
    return buffer.getvalue()


def plugin_archive(name: str, version: str = "1.0.0", *, main: str = REGISTER_OK, **manifest_kwargs) -> bytes:
    return build_archive(
        {
            "plugin.yaml": manifest_text(name, version, **manifest_kwargs),
            "main.py": main,
        },
        prefix=f"{name}/",
    )


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeRegistry:
    def __init__(self):
        self.archives: dict[tuple[str, str], bytes] = {}
        self.header_overrides: dict[tuple[str, str], str] = {}
        self.requests: list[str] = []
        self.unavailable = False

    def add(self, name: str, version: str, archive: bytes) -> None:
        self.archives[(name, version)] = archive

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request.url.path)
        if self.unavailable:
            raise httpx.ConnectError("connection refused", request=request)
        parts = request.url.path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "plugins":
            versions = sorted(v for (n, v) in self.archives if n == parts[1])
            if not versions:
                return httpx.Response(404, json={"detail": "Plugin not found"})
            return httpx.Response(200, json={"name": parts[1], "version": versions[-1], "versions": versions})
        if len(parts) == 5 and parts[0] == "plugins" and parts[4] == "download":
            name, version = parts[1], parts[3]
            if version == "latest":
                versions = sorted(v for (n, v) in self.archives if n == name)
                version = versions[-1] if versions else ""
            archive = self.archives.get((name, version))
            if archive is None:
                return httpx.Response(404, json={"detail": "Version not found"})
            digest = self.header_overrides.get((name, version), sha256_hex(archive))
            return httpx.Response(
                200,
                content=archive,
                headers={"X-Content-SHA256": digest, "X-Plugin-Version": version},
            )
        return httpx.Response(404, json={"detail": "Not found"})

    def client(self, **kwargs) -> PluginRegistryClient:
        return PluginRegistryClient(REGISTRY_URL, transport=httpx.MockTransport(self.handler), **kwargs)

    def manager(self, plugins_dir: Path, brainapi_version: str = "2.19.1", **kwargs) -> PluginManager:
        return PluginManager(
            plugins_dir=plugins_dir,
            registry_url=REGISTRY_URL,
            registry_client=self.client(**kwargs),
            brainapi_version=brainapi_version,
        )


def snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not any(part.startswith(".locks") for part in path.relative_to(root).parts)
    }


def names(items: Iterable) -> list[str]:
    return [item.name for item in items]
