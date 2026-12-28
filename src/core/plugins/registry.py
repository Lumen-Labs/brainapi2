from __future__ import annotations

import hashlib
import json
import logging
import os
import tarfile
import tempfile
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from src.core.plugins.errors import (
    PluginIntegrityError,
    PluginManifestMismatchError,
    PluginRegistryUnavailableError,
    UnsafePluginArchiveError,
)
from src.core.plugins.manifest import MANIFEST_FILENAME, PluginManifest, parse_manifest, versions_equal
from src.core.plugins.specs import SHA256_RE

logger = logging.getLogger("brainapi.plugins.registry")

INSTALL_RECORD_FILENAME = ".brainapi-install.json"
SHA256_HEADER = "X-Content-SHA256"
VERSION_HEADER = "X-Plugin-Version"
DEFAULT_MAX_ARCHIVE_BYTES = 50 * 1024 * 1024


def max_archive_bytes() -> int:
    try:
        value = int(os.getenv("PLUGIN_MAX_ARCHIVE_BYTES", str(DEFAULT_MAX_ARCHIVE_BYTES)))
    except ValueError:
        return DEFAULT_MAX_ARCHIVE_BYTES
    return value if value > 0 else DEFAULT_MAX_ARCHIVE_BYTES


def read_install_record(plugin_dir: Optional[Path]) -> Optional[dict[str, Any]]:
    if plugin_dir is None:
        return None
    try:
        with (plugin_dir / INSTALL_RECORD_FILENAME).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


@dataclass
class PluginMeta:
    name: str
    version: str
    description: str = ""
    author: str = ""
    versions: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PluginMeta":
        return cls(
            name=data.get("name", ""),
            version=data.get("version", ""),
            description=data.get("description", ""),
            author=data.get("author", ""),
            versions=data.get("versions", []),
        )


class PluginRegistryClient:
    def __init__(
        self,
        registry_url: str,
        publisher_id: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
        transport: Optional[httpx.BaseTransport] = None,
        max_archive_size: Optional[int] = None,
    ):
        self.registry_url = registry_url.rstrip("/")
        self.publisher_id = publisher_id
        self.api_key = api_key
        self.timeout = timeout
        self.transport = transport
        self.max_archive_size = max_archive_size

    def _client(self, **kwargs: Any) -> httpx.Client:
        return httpx.Client(timeout=self.timeout, transport=self.transport, **kwargs)

    def _headers(self, with_publisher: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if with_publisher and self.publisher_id:
            headers["X-Publisher-Id"] = self.publisher_id
        return headers

    def register_publisher(self, publisher_id: Optional[str] = None) -> dict[str, Any]:
        payload = {}
        if publisher_id:
            payload["publisher_id"] = publisher_id
        with self._client() as client:
            response = client.post(self._url("/publishers"), json=payload)
            response.raise_for_status()
            return response.json()

    def _url(self, path: str) -> str:
        return f"{self.registry_url}/{path.lstrip('/')}"

    def list_plugins(self) -> list[PluginMeta]:
        with self._client() as client:
            response = client.get(self._url("/plugins"), headers=self._headers())
            response.raise_for_status()
            data = response.json()

        plugins = data if isinstance(data, list) else data.get("plugins", [])
        return [PluginMeta.from_dict(p) for p in plugins]

    def get_plugin_info(self, name: str) -> PluginMeta:
        try:
            with self._client() as client:
                response = client.get(self._url(f"/plugins/{name}"), headers=self._headers())
                if response.status_code >= 500:
                    raise PluginRegistryUnavailableError(
                        f"Plugin registry returned HTTP {response.status_code}"
                    )
                response.raise_for_status()
                return PluginMeta.from_dict(response.json())
        except httpx.TransportError as exc:
            raise PluginRegistryUnavailableError(f"Plugin registry is unreachable: {exc}") from exc

    def download(
        self,
        name: str,
        version: str = "latest",
        target_dir: Optional[Path] = None,
        expected_sha256: Optional[str] = None,
        validate: Optional[Callable[[PluginManifest], None]] = None,
    ) -> Path:
        if expected_sha256 is not None and not SHA256_RE.match(expected_sha256):
            raise ValueError("expected_sha256 must be 64 lowercase hexadecimal characters")
        if target_dir is None:
            target_dir = Path("plugins")
        target_dir.mkdir(parents=True, exist_ok=True)

        url = self._url(f"/plugins/{name}/versions/{version}/download")
        work_dir = Path(tempfile.mkdtemp(prefix="brainapi-plugin-"))
        try:
            archive_path = work_dir / "plugin.tar.gz"
            digest, registry_digest = self._fetch_archive(url, archive_path)
            if registry_digest and registry_digest != digest:
                raise PluginIntegrityError(
                    f"Archive for '{name}' has SHA-256 {digest} but the registry reported {registry_digest}"
                )
            if expected_sha256 and digest != expected_sha256:
                raise PluginIntegrityError(
                    f"Archive for '{name}' has SHA-256 {digest} but {expected_sha256} was expected"
                )

            extract_dir = work_dir / "extract"
            extract_dir.mkdir()
            self._safe_extract(archive_path, extract_dir)
            source_dir = self._find_manifest_dir(extract_dir)
            plugin_dir = self._install_from_source(
                name=name,
                requested_version=version,
                source_dir=source_dir,
                target_dir=target_dir,
                digest=digest,
                validate=validate,
            )
            logger.info("Downloaded plugin '%s' v%s to '%s'", name, version, plugin_dir)
            return plugin_dir
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _fetch_archive(self, url: str, archive_path: Path) -> tuple[str, Optional[str]]:
        cap = self.max_archive_size or max_archive_bytes()
        try:
            with self._client(follow_redirects=True) as client:
                with client.stream("GET", url, headers=self._headers()) as response:
                    if response.status_code >= 500:
                        raise PluginRegistryUnavailableError(
                            f"Plugin registry returned HTTP {response.status_code}"
                        )
                    response.raise_for_status()
                    declared = response.headers.get("Content-Length")
                    if declared and declared.isdigit() and int(declared) > cap:
                        raise UnsafePluginArchiveError(
                            f"Plugin archive is {declared} bytes, over the {cap} byte limit"
                        )
                    registry_digest = self._registry_digest(response.headers.get(SHA256_HEADER))
                    hasher = hashlib.sha256()
                    size = 0
                    with archive_path.open("wb") as handle:
                        for chunk in response.iter_bytes():
                            size += len(chunk)
                            if size > cap:
                                raise UnsafePluginArchiveError(
                                    f"Plugin archive exceeds the {cap} byte limit"
                                )
                            hasher.update(chunk)
                            handle.write(chunk)
        except httpx.TransportError as exc:
            raise PluginRegistryUnavailableError(f"Plugin registry is unreachable: {exc}") from exc
        return hasher.hexdigest(), registry_digest

    @staticmethod
    def _registry_digest(raw: Optional[str]) -> Optional[str]:
        if not raw:
            return None
        value = raw.strip().lower()
        if not SHA256_RE.match(value):
            logger.warning("Ignoring malformed %s header from plugin registry", SHA256_HEADER)
            return None
        return value

    @staticmethod
    def _safe_extract(archive_path: Path, extract_dir: Path) -> None:
        data_filter = getattr(tarfile, "data_filter", None)
        if data_filter is None:
            raise UnsafePluginArchiveError(
                "Python 3.11.4 or newer is required to extract plugin archives safely"
            )

        def _member_filter(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo:
            if member.issym() or member.islnk():
                raise UnsafePluginArchiveError(f"Plugin archive contains a link: {member.name}")
            if member.name.startswith(("/", "\\")) or os.path.isabs(member.name):
                raise UnsafePluginArchiveError(f"Plugin archive contains an absolute path: {member.name}")
            return data_filter(member, path)

        try:
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(extract_dir, filter=_member_filter)
        except tarfile.FilterError as exc:
            raise UnsafePluginArchiveError(f"Plugin archive rejected: {exc}") from exc
        except (tarfile.TarError, EOFError, OSError) as exc:
            raise UnsafePluginArchiveError(f"Plugin archive could not be extracted: {exc}") from exc

    @staticmethod
    def _find_manifest_dir(extract_dir: Path) -> Path:
        candidates: list[Path] = []
        for root, _dirs, files in os.walk(extract_dir):
            if MANIFEST_FILENAME in files:
                candidates.append(Path(root))
        if not candidates:
            raise FileNotFoundError("plugin.yaml not found in archive")
        return min(candidates, key=lambda path: (len(path.parts), str(path)))

    def _install_from_source(
        self,
        *,
        name: str,
        requested_version: str,
        source_dir: Path,
        target_dir: Path,
        digest: str,
        validate: Optional[Callable[[PluginManifest], None]],
    ) -> Path:
        token = uuid.uuid4().hex[:8]
        staging = target_dir / f".staging-{name}-{token}"
        plugin_dir = target_dir / name
        try:
            shutil.copytree(source_dir, staging)
            manifest = parse_manifest(staging / MANIFEST_FILENAME)
            errors = manifest.validate()
            if errors:
                raise ValueError(f"Plugin '{name}' manifest validation failed: {'; '.join(errors)}")
            if manifest.name != name:
                raise PluginManifestMismatchError(
                    f"Archive manifest name '{manifest.name}' does not match requested plugin '{name}'"
                )
            if requested_version != "latest" and not versions_equal(manifest.version, requested_version):
                raise PluginManifestMismatchError(
                    f"Archive manifest version '{manifest.version}' does not match requested version '{requested_version}'"
                )
            if validate is not None:
                validate(manifest)
            record = {
                "name": manifest.name,
                "version": manifest.version,
                "requestedVersion": requested_version,
                "sha256": digest,
                "registry": self.registry_url,
            }
            (staging / INSTALL_RECORD_FILENAME).write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )
            self._swap(staging, plugin_dir)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return plugin_dir

    @staticmethod
    def _swap(staging: Path, plugin_dir: Path) -> None:
        old: Optional[Path] = None
        if plugin_dir.exists() or plugin_dir.is_symlink():
            old = plugin_dir.parent / f".old-{plugin_dir.name}-{uuid.uuid4().hex[:8]}"
            os.replace(plugin_dir, old)
        try:
            os.replace(staging, plugin_dir)
        except OSError:
            if old is not None and not plugin_dir.exists():
                os.replace(old, plugin_dir)
            elif old is not None:
                shutil.rmtree(old, ignore_errors=True)
            raise
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)

    def publish(self, archive_path: Path, name: Optional[str] = None, force: bool = False) -> dict[str, Any]:
        url = self._url("/plugins")
        if force:
            url += "?force=true"
        headers = self._headers(with_publisher=True)
        headers.pop("Accept", None)

        with open(archive_path, "rb") as f:
            files = {"archive": (archive_path.name, f, "application/gzip")}
            data = {}
            if name:
                data["name"] = name

            with self._client() as client:
                response = client.post(url, headers=headers, files=files, data=data)
                response.raise_for_status()
                return response.json()

    def delete(self, name: str, version: Optional[str] = None) -> dict[str, Any]:
        path = f"/plugins/{name}/versions/{version}" if version else f"/plugins/{name}"
        with self._client() as client:
            response = client.delete(self._url(path), headers=self._headers(with_publisher=True))
            response.raise_for_status()
            return response.json()
