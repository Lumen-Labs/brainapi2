from __future__ import annotations

import logging
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from src.core.plugins.catalog import PluginManifestCatalog
from src.core.plugins.deps import PluginDependencyCache
from src.core.plugins.errors import IncompatiblePluginError, PluginRegistryUnavailableError
from src.core.plugins.manifest import (
    MANIFEST_FILENAME,
    PluginManifest,
    check_brainapi_compatibility,
    parse_manifest,
    running_brainapi_version,
    version_check_skipped,
)
from src.core.plugins.registry import PluginMeta, PluginRegistryClient, read_install_record
from src.core.plugins.specs import is_valid_plugin_name

try:
    import fcntl
except ImportError:
    fcntl = None

logger = logging.getLogger("brainapi.plugins.manager")

LOCKS_DIRNAME = ".locks"


class PluginManager:
    def __init__(
        self,
        plugins_dir: Path,
        registry_url: Optional[str] = None,
        publisher_id: Optional[str] = None,
        publisher_api_key: Optional[str] = None,
        registry_client: Optional[PluginRegistryClient] = None,
        brainapi_version: Optional[str] = None,
        dependency_cache: Optional[PluginDependencyCache] = None,
    ):
        self.plugins_dir = plugins_dir
        self.registry_url = registry_url
        from src.core.plugins.paths import plugin_search_dirs

        extra = [path for path in plugin_search_dirs() if path.resolve() != plugins_dir.resolve()]
        self._manifest_catalog = PluginManifestCatalog(
            plugins_dir=plugins_dir,
            extra_dirs=extra,
            logger_override=logger,
        )
        self._registry: Optional[PluginRegistryClient] = registry_client
        if self._registry is None and registry_url:
            self._registry = PluginRegistryClient(
                registry_url=registry_url,
                publisher_id=publisher_id,
                api_key=publisher_api_key,
            )
        self._brainapi_version = brainapi_version
        self._dependencies = dependency_cache or PluginDependencyCache(plugins_dir)

    def _ensure_registry(self) -> PluginRegistryClient:
        if self._registry is None:
            raise RuntimeError(
                "No plugin registry configured. "
                "Set PLUGIN_REGISTRY_URL environment variable or pass registry_url."
            )
        return self._registry

    @property
    def brainapi_version(self) -> str:
        if self._brainapi_version is None:
            self._brainapi_version = running_brainapi_version()
        return self._brainapi_version

    def check_compatibility(self, manifest: PluginManifest) -> None:
        if version_check_skipped():
            return
        reason = check_brainapi_compatibility(manifest, self.brainapi_version)
        if reason:
            raise IncompatiblePluginError(reason)

    def _prepare(self, manifest: PluginManifest) -> None:
        self.check_compatibility(manifest)
        self._dependencies.ensure(manifest)

    def install(self, name: str, version: str = "latest", sha256: Optional[str] = None) -> PluginManifest:
        manifest, _changed = self.install_with_outcome(name, version=version, sha256=sha256)
        return manifest

    def install_with_outcome(
        self, name: str, version: str = "latest", sha256: Optional[str] = None
    ) -> tuple[PluginManifest, bool]:
        if not is_valid_plugin_name(name):
            raise ValueError(f"Invalid plugin name '{name}'")
        with self._install_lock(name):
            current = self._installed_manifest(name)
            offline_fallback: Optional[PluginManifest] = None
            if current is not None and (version == "latest" or current.version == version):
                recorded = (read_install_record(current.plugin_dir) or {}).get("sha256")
                if sha256 is None or recorded == sha256:
                    self._prepare(current)
                    logger.info("Plugin '%s' v%s already installed, skipping", name, current.version)
                    return current, False
                if recorded is None:
                    offline_fallback = current
                logger.info(
                    "Plugin '%s' v%s is installed but its checksum is unverified or different, reinstalling",
                    name,
                    current.version,
                )

            registry = self._ensure_registry()
            try:
                plugin_dir = registry.download(
                    name,
                    version=version,
                    target_dir=self.plugins_dir,
                    expected_sha256=sha256,
                    validate=self._prepare,
                )
            except PluginRegistryUnavailableError:
                if offline_fallback is None:
                    raise
                logger.warning(
                    "Plugin registry unavailable; keeping installed '%s' v%s without checksum verification",
                    name,
                    offline_fallback.version,
                )
                self._prepare(offline_fallback)
                return offline_fallback, False

            manifest = parse_manifest(plugin_dir / MANIFEST_FILENAME)
            logger.info("Installed plugin '%s' v%s to '%s'", manifest.name, manifest.version, plugin_dir)
            return manifest, True

    def _installed_manifest(self, name: str) -> Optional[PluginManifest]:
        existing_manifest = self.plugins_dir / name / MANIFEST_FILENAME
        if not existing_manifest.exists():
            return None
        try:
            return parse_manifest(existing_manifest)
        except Exception:
            return None

    @contextmanager
    def _install_lock(self, name: str) -> Iterator[None]:
        if fcntl is None:
            yield
            return
        lock_dir = self.plugins_dir / LOCKS_DIRNAME
        try:
            lock_dir.mkdir(parents=True, exist_ok=True)
            handle = open(lock_dir / f"{name}.lock", "a+", encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not create install lock for plugin '%s': %s", name, exc)
            yield
            return
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()

    def uninstall(self, name: str) -> bool:
        if not is_valid_plugin_name(name):
            logger.warning("Invalid plugin name '%s'", name)
            return False
        plugin_dir = self.plugins_dir / name
        if not plugin_dir.exists():
            logger.warning("Plugin '%s' not found in '%s'", name, self.plugins_dir)
            return False

        shutil.rmtree(plugin_dir)
        logger.info("Uninstalled plugin '%s'", name)
        return True

    def list_installed(self) -> list[PluginManifest]:
        return self._manifest_catalog.discover(validate=False)

    def list_available(self) -> list[PluginMeta]:
        registry = self._ensure_registry()
        return registry.list_plugins()

    def get_info(self, name: str) -> PluginMeta:
        registry = self._ensure_registry()
        return registry.get_plugin_info(name)

    def update(self, name: str) -> PluginManifest:
        latest = self.get_info(name).version
        return self.install(name, version=latest or "latest")

    def publish(self, archive_path: Path, name: Optional[str] = None, force: bool = False) -> dict:
        registry = self._ensure_registry()
        return registry.publish(archive_path, name=name, force=force)

    def delete_remote(self, name: str, version: Optional[str] = None) -> dict:
        registry = self._ensure_registry()
        return registry.delete(name, version=version)

    def register_publisher(self, publisher_id: Optional[str] = None) -> dict:
        if not self.registry_url:
            raise RuntimeError(
                "No plugin registry configured. "
                "Set PLUGIN_REGISTRY_URL environment variable or pass registry_url."
            )
        client = PluginRegistryClient(registry_url=self.registry_url)
        return client.register_publisher(publisher_id=publisher_id)
