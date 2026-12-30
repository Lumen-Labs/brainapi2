from __future__ import annotations

import importlib.util
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

from src.core.plugins.catalog import PluginManifestCatalog
from src.core.plugins.celery_gate import register_task_owners
from src.core.plugins.deps import PluginDependencyCache
from src.core.plugins.gate import plugin_gate
from src.core.plugins.manifest import (
    MANIFEST_FILENAME,
    PluginManifest,
    check_brainapi_compatibility,
    parse_manifest,
    running_brainapi_version,
    version_check_skipped,
)
from src.core.plugins.policy import enforce_plugin_results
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

logger = logging.getLogger("brainapi.plugins")


def _load_module(plugin_dir: Path, relative_path: str, module_name: str):
    path = plugin_dir / relative_path
    existing = sys.modules.get(module_name)
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file and Path(existing_file).resolve() == path.resolve():
            return existing
        sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _import_worker_modules(child: Path) -> tuple[tuple, dict, dict]:
    plugin_dir_str = str(child)
    added_plugin_path = plugin_dir_str not in sys.path
    if added_plugin_path:
        sys.path.insert(0, plugin_dir_str)
    try:
        safe_name = child.name.replace("-", "_")
        celery_mod = _load_module(
            child,
            "workers/celery.py",
            f"brainapi_plugin_{safe_name}_workers_celery",
        )
        _load_module(
            child,
            "workers/tasks.py",
            f"brainapi_plugin_{safe_name}_workers_tasks",
        )
        return (
            tuple(getattr(celery_mod, "QUEUES", ()) or ()),
            dict(getattr(celery_mod, "ROUTES", {}) or {}),
            dict(getattr(celery_mod, "BEAT_SCHEDULE", {}) or {}),
        )
    finally:
        if added_plugin_path and plugin_dir_str in sys.path:
            sys.path.remove(plugin_dir_str)
        sys.path_importer_cache.pop(plugin_dir_str, None)


def _result(manifest: PluginManifest, status: str, error: Optional[str], started: float) -> PluginLoadResult:
    return PluginLoadResult(
        name=manifest.name,
        version=manifest.version,
        status=status,
        error=redact_error(error) if error else None,
        priority=manifest.priority,
        brainapi_version=manifest.brainapi_version,
        duration_ms=int((time.monotonic() - started) * 1000),
    )


def discover_plugin_celery(
    plugins_dir: Path | list[Path],
    *,
    service: str = "worker",
    brainapi_version: Optional[str] = None,
    desired: Optional[list[PluginSpec]] = None,
    strict: Optional[bool] = None,
    enforce: bool = True,
) -> tuple[tuple, dict, dict]:
    directories = plugins_dir if isinstance(plugins_dir, list) else [plugins_dir]
    primary = directories[0] if directories else Path("plugins")
    if not any(directory.exists() for directory in directories):
        return (), {}, {}

    started_at = utc_now()
    desired = desired if desired is not None else desired_plugins_from_env()
    strict = strict if strict is not None else strict_mode_from_env()
    listed = {spec.name for spec in desired}
    running = brainapi_version or running_brainapi_version()
    dependency_cache = PluginDependencyCache(primary)
    manifests = PluginManifestCatalog(
        primary,
        extra_dirs=directories[1:],
        logger_override=logger,
    ).discover(validate=True)
    manifests.sort(key=lambda m: m.priority)

    queues_by_name: dict = {}
    routes: dict = {}
    beat: dict = {}
    results: list[PluginLoadResult] = []

    for manifest in manifests:
        started = time.monotonic()
        child = manifest.plugin_dir
        if child is None:
            continue
        if strict and manifest.name not in listed:
            results.append(_result(manifest, STATUS_SKIPPED, "Not listed in BRAINAPI_PLUGINS", started))
            continue
        if loads_in_sandbox(manifest.runtime):
            logger.info(
                "Plugin '%s' v%s skipped (runtime sandboxed; not loaded in-process)",
                manifest.name,
                manifest.version,
            )
            results.append(
                _result(manifest, STATUS_SKIPPED, "Sandboxed plugins are not loaded in-process", started)
            )
            continue
        if not (child / "workers" / "celery.py").exists() or not (child / "workers" / "tasks.py").exists():
            results.append(_result(manifest, STATUS_SKIPPED, "No worker tasks", started))
            continue
        incompatible = None if version_check_skipped() else check_brainapi_compatibility(manifest, running)
        if incompatible:
            logger.error(
                "Plugin '%s' v%s is not compatible: %s", manifest.name, manifest.version, incompatible
            )
            results.append(_result(manifest, STATUS_INCOMPATIBLE, incompatible, started))
            continue
        try:
            dependency_cache.activate(dependency_cache.ensure(manifest))
            plugin_queues, plugin_routes, plugin_beat = _import_worker_modules(child)
        except Exception as exc:
            logger.error("Failed to load worker tasks for plugin '%s': %s", manifest.name, exc, exc_info=True)
            results.append(_result(manifest, STATUS_FAILED, f"{type(exc).__name__}: {exc}", started))
            continue
        plugin_gate.register_plugin(manifest.name, manifest.scope)
        register_task_owners(plugin_routes.keys(), manifest.name)
        for queue in plugin_queues:
            queues_by_name[getattr(queue, "name", id(queue))] = queue
        routes.update(plugin_routes)
        beat.update(plugin_beat)
        logger.info("Plugin '%s' v%s worker tasks loaded successfully", manifest.name, manifest.version)
        results.append(_result(manifest, STATUS_LOADED, None, started))

    known_dirs = {
        manifest.plugin_dir.resolve()
        for manifest in manifests
        if manifest.plugin_dir is not None
    }
    for directory in directories:
        if not directory.exists():
            continue
        for child in sorted(directory.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if child.resolve() in known_dirs:
                continue
            if not (child / "workers" / "celery.py").exists() or not (child / "workers" / "tasks.py").exists():
                continue
            manifest_path = child / MANIFEST_FILENAME
            if manifest_path.is_file():
                try:
                    if loads_in_sandbox(parse_manifest(manifest_path).runtime):
                        continue
                except Exception:
                    pass
            try:
                plugin_queues, plugin_routes, plugin_beat = _import_worker_modules(child)
            except Exception as exc:
                logger.error("Failed to load worker tasks for plugin '%s': %s", child.name, exc, exc_info=True)
                continue
            for queue in plugin_queues:
                queues_by_name[getattr(queue, "name", id(queue))] = queue
            routes.update(plugin_routes)
            beat.update(plugin_beat)

    results.extend(missing_results(desired, [m.name for m in manifests]))
    report = build_load_report(
        service=service,
        results=results,
        desired=desired,
        strict=strict,
        started_at=started_at,
        brainapi_version=running,
    )
    write_status_file(primary, service, report)
    if enforce:
        enforce_plugin_results(
            {
                result.name: result.loaded
                for result in results
                if result.status in {STATUS_LOADED, STATUS_FAILED, STATUS_INCOMPATIBLE}
            }
        )
    return tuple(queues_by_name.values()), routes, beat


def default_plugins_dir(project_root: Path) -> Path:
    return Path(os.getenv("PLUGINS_DIR", str(project_root / "plugins")))


def default_plugin_dirs(project_root: Path) -> list[Path]:
    from src.core.plugins.paths import plugin_search_dirs

    return plugin_search_dirs(project_root)
