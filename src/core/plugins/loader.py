from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from src.core.plugins.catalog import PluginManifestCatalog
from src.core.plugins.deps import PluginDependencyCache, is_deps_path
from src.core.plugins.entrypoints import PluginEntryPointResolver
from src.core.plugins.manifest import (
    PluginManifest,
    check_brainapi_compatibility,
    running_brainapi_version,
    version_check_skipped,
)
from src.core.plugins.report import (
    STATUS_FAILED,
    STATUS_INCOMPATIBLE,
    STATUS_LOADED,
    STATUS_SKIPPED,
    PluginLoadResult,
    build_load_report,
    missing_results,
    redact_error,
    utc_now,
    write_status_file,
)
from src.core.plugins.sandbox_state import loads_in_sandbox
from src.core.plugins.specs import PluginSpec, desired_plugins_from_env, strict_mode_from_env

if TYPE_CHECKING:
    from src.core.plugins.context import PluginContext

logger = logging.getLogger("brainapi.plugins")


class PluginLoader:
    def __init__(
        self,
        plugins_dir: Path,
        context: "PluginContext",
        manifest_catalog: Optional[PluginManifestCatalog] = None,
        entry_point_resolver: Optional[PluginEntryPointResolver] = None,
        extra_dirs: Optional[list[Path]] = None,
        brainapi_version: Optional[str] = None,
        dependency_cache: Optional[PluginDependencyCache] = None,
        desired: Optional[list[PluginSpec]] = None,
        strict: Optional[bool] = None,
    ):
        self.plugins_dir = plugins_dir
        extra_dirs = extra_dirs if extra_dirs is not None else []
        self.extra_dirs = list(extra_dirs)
        self.context = context
        self._loaded: dict[str, PluginManifest] = {}
        self._results: dict[str, PluginLoadResult] = {}
        self._extra_results: list[PluginLoadResult] = []
        self._started_at = utc_now()
        self._manifest_catalog = manifest_catalog or PluginManifestCatalog(
            plugins_dir=plugins_dir,
            extra_dirs=self.extra_dirs,
            logger_override=logger,
        )
        self._entry_point_resolver = entry_point_resolver or PluginEntryPointResolver()
        self._brainapi_version = brainapi_version
        self._dependency_cache = dependency_cache or PluginDependencyCache(plugins_dir)
        self.desired = desired if desired is not None else desired_plugins_from_env()
        self.strict = strict if strict is not None else strict_mode_from_env()

    @property
    def brainapi_version(self) -> str:
        if self._brainapi_version is None:
            self._brainapi_version = running_brainapi_version()
        return self._brainapi_version

    def discover(self) -> list[PluginManifest]:
        search_dirs = [self.plugins_dir, *self.extra_dirs]
        if not any(path.exists() for path in search_dirs):
            logger.info(
                "Plugins directories %s do not exist, skipping discovery",
                [str(path) for path in search_dirs],
            )
            return []
        manifests = self._manifest_catalog.discover(validate=True)
        manifests.sort(key=lambda m: m.priority)
        return manifests

    def install_dependencies(self, manifest: PluginManifest) -> Optional[Path]:
        deps_path = self._dependency_cache.ensure(manifest)
        self._dependency_cache.activate(deps_path)
        return deps_path

    def compatibility_error(self, manifest: PluginManifest) -> Optional[str]:
        if version_check_skipped():
            return None
        return check_brainapi_compatibility(manifest, self.brainapi_version)

    def load(self, manifest: PluginManifest) -> bool:
        if manifest.name in self._loaded:
            logger.debug("Plugin '%s' already loaded, skipping", manifest.name)
            return True

        started = time.monotonic()
        status, error = self._load_manifest(manifest)
        self._results[manifest.name] = PluginLoadResult(
            name=manifest.name,
            version=manifest.version,
            status=status,
            error=redact_error(error) if error else None,
            priority=manifest.priority,
            brainapi_version=manifest.brainapi_version,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        return status == STATUS_LOADED

    def _load_manifest(self, manifest: PluginManifest) -> tuple[str, Optional[str]]:
        plugin_dir = manifest.plugin_dir
        if plugin_dir is None:
            logger.error("Plugin '%s' has no plugin_dir set", manifest.name)
            return STATUS_FAILED, "Plugin has no plugin_dir set"

        if loads_in_sandbox(manifest.runtime):
            logger.info(
                "Plugin '%s' v%s skipped (runtime sandboxed; not loaded in-process)",
                manifest.name,
                manifest.version,
            )
            return STATUS_SKIPPED, "Sandboxed plugins are not loaded in-process"

        incompatible = self.compatibility_error(manifest)
        if incompatible:
            logger.error(
                "Plugin '%s' v%s is not compatible: %s",
                manifest.name,
                manifest.version,
                incompatible,
            )
            return STATUS_INCOMPATIBLE, incompatible

        try:
            self.install_dependencies(manifest)
        except Exception as exc:
            return STATUS_FAILED, str(exc)

        plugin_dir_str = str(plugin_dir)
        original_sys_path = list(sys.path)
        sys.path[:] = [
            plugin_dir_str,
            *[
                entry
                for entry in original_sys_path
                if entry != plugin_dir_str and not self._is_plugin_path(entry)
            ],
        ]
        self._clear_local_plugin_namespaces()
        importlib.invalidate_caches()

        module_name = self._entry_point_resolver.resolve(
            entry_point=manifest.entry_point,
            plugin_dir=plugin_dir,
        )
        entrypoint_path = self._entry_point_resolver.resolve_path(
            entry_point=manifest.entry_point,
            plugin_dir=plugin_dir,
        )
        unique_module_name = self._module_name_for_manifest(manifest, module_name)

        try:
            module = self._import_entrypoint(
                unique_module_name=unique_module_name,
                entrypoint_path=entrypoint_path,
            )
        except Exception as exc:
            logger.error("Failed to import plugin '%s' (module: %s): %s", manifest.name, module_name, exc)
            self._cleanup_plugin_imports(plugin_dir_str, original_sys_path)
            return STATUS_FAILED, f"Failed to import plugin (module: {module_name}): {exc}"

        register_fn = getattr(module, "register", None)
        if register_fn is None or not callable(register_fn):
            logger.error("Plugin '%s' has no callable 'register' function in '%s'", manifest.name, module_name)
            self._cleanup_plugin_imports(plugin_dir_str, original_sys_path)
            return STATUS_FAILED, f"No callable 'register' function in '{module_name}'"

        try:
            binder = getattr(self.context, "bind_plugin", None)
            with binder(manifest) if binder else nullcontext():
                register_fn(self.context)
            self._loaded[manifest.name] = manifest
            logger.info("Plugin '%s' v%s loaded successfully", manifest.name, manifest.version)
            self._cleanup_plugin_imports(plugin_dir_str, original_sys_path)
            return STATUS_LOADED, None
        except Exception as exc:
            logger.error("Plugin '%s' register() raised an exception: %s", manifest.name, exc, exc_info=True)
            self._cleanup_plugin_imports(plugin_dir_str, original_sys_path)
            return STATUS_FAILED, f"register() raised {type(exc).__name__}: {exc}"

    @staticmethod
    def _is_plugin_path(path_entry: str) -> bool:
        try:
            return "plugins" in Path(path_entry).parts and not is_deps_path(path_entry)
        except (TypeError, ValueError):
            return False

    def _cleanup_plugin_imports(
        self, plugin_dir: str, original_sys_path: list[str]
    ) -> None:
        sys.path[:] = original_sys_path
        self._clear_local_plugin_namespaces()
        sys.path_importer_cache.pop(plugin_dir, None)
        importlib.invalidate_caches()

    def _clear_local_plugin_namespaces(self) -> None:
        namespace_roots = (
            "routes",
            "controllers",
            "adapters",
            "constants",
            "agents",
            "workers",
            "prompts",
        )
        for module_name in list(sys.modules.keys()):
            if any(
                module_name == namespace_root
                or module_name.startswith(f"{namespace_root}.")
                for namespace_root in namespace_roots
            ):
                sys.modules.pop(module_name, None)

    @staticmethod
    def _safe_module_token(value: str) -> str:
        return "".join(ch if ch.isalnum() else "_" for ch in value)

    def _module_name_for_manifest(self, manifest: PluginManifest, module_name: str) -> str:
        plugin_token = self._safe_module_token(manifest.name)
        module_token = self._safe_module_token(module_name)
        return f"brainapi_plugin_{plugin_token}__{module_token}"

    def _import_entrypoint(
        self,
        unique_module_name: str,
        entrypoint_path: Path,
    ):
        if not entrypoint_path.exists():
            raise ModuleNotFoundError(f"Entrypoint file not found: {entrypoint_path}")
        spec = importlib.util.spec_from_file_location(unique_module_name, entrypoint_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to create module spec for '{entrypoint_path}'")
        module = importlib.util.module_from_spec(spec)
        sys.modules[unique_module_name] = module
        spec.loader.exec_module(module)
        return module

    def load_all(self, prune_dependencies: bool = False) -> dict[str, bool]:
        self._started_at = utc_now()
        self._extra_results = []
        manifests = self.discover()
        listed = {spec.name for spec in self.desired}
        results: dict[str, bool] = {}
        for manifest in manifests:
            if self.strict and manifest.name not in listed:
                logger.info("Plugin '%s' v%s skipped (not listed)", manifest.name, manifest.version)
                self._extra_results.append(
                    PluginLoadResult(
                        name=manifest.name,
                        version=manifest.version,
                        status=STATUS_SKIPPED,
                        error="Not listed in BRAINAPI_PLUGINS",
                        priority=manifest.priority,
                        brainapi_version=manifest.brainapi_version,
                    )
                )
                continue
            if loads_in_sandbox(manifest.runtime):
                self.load(manifest)
                continue
            try:
                results[manifest.name] = self.load(manifest)
            except Exception as exc:
                logger.error("Unexpected error loading plugin '%s': %s", manifest.name, exc, exc_info=True)
                results[manifest.name] = False
                self._results[manifest.name] = PluginLoadResult(
                    name=manifest.name,
                    version=manifest.version,
                    status=STATUS_FAILED,
                    error=redact_error(exc),
                    priority=manifest.priority,
                    brainapi_version=manifest.brainapi_version,
                )

        for missing in missing_results(self.desired, [m.name for m in manifests]):
            logger.warning("Plugin '%s' is listed in BRAINAPI_PLUGINS but is not installed", missing.name)
            self._extra_results.append(missing)

        if prune_dependencies:
            try:
                self._dependency_cache.prune(self._manifest_catalog.discover(validate=False))
            except Exception as exc:
                logger.warning("Failed to prune plugin dependencies: %s", exc)

        loaded_count = sum(1 for v in results.values() if v)
        total = len(results)
        if total > 0:
            logger.info("Loaded %d/%d plugins", loaded_count, total)
        return results

    @property
    def loaded_plugins(self) -> dict[str, PluginManifest]:
        return dict(self._loaded)

    @property
    def results(self) -> list[PluginLoadResult]:
        return [*self._results.values(), *self._extra_results]

    def report(self, service: str) -> dict[str, Any]:
        return build_load_report(
            service=service,
            results=self.results,
            desired=self.desired,
            strict=self.strict,
            started_at=self._started_at,
            brainapi_version=self.brainapi_version,
        )

    def write_status(self, service: str) -> dict[str, Any]:
        payload = self.report(service)
        write_status_file(self.plugins_dir, service, payload)
        return payload
