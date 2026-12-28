from __future__ import annotations

import os
import time
from typing import Any, Callable, Optional

from src.core.plugins.errors import (
    IncompatiblePluginError,
    PluginDependencyError,
    PluginIntegrityError,
    PluginRegistryUnavailableError,
)
from src.core.plugins.report import INSTALL_REPORT_NAME, REPORT_SCHEMA_VERSION, redact_error, utc_now
from src.core.plugins.specs import parse_plugin_specs

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_INCOMPATIBLE = 3
EXIT_INTEGRITY = 4
EXIT_REGISTRY_UNAVAILABLE = 5
EXIT_DEPENDENCIES = 6

INSTALL_INSTALLED = "installed"
INSTALL_ALREADY_INSTALLED = "already_installed"
INSTALL_FAILED = "failed"
INSTALL_INCOMPATIBLE = "incompatible"
INSTALL_INTEGRITY_FAILED = "integrity_failed"
INSTALL_REGISTRY_UNAVAILABLE = "registry_unavailable"
INSTALL_DEPENDENCIES_FAILED = "dependencies_failed"
INSTALL_INVALID_SPEC = "invalid_spec"
INSTALL_OK_STATUSES = {INSTALL_INSTALLED, INSTALL_ALREADY_INSTALLED}


def classify_install_error(exc: BaseException) -> tuple[str, int]:
    if isinstance(exc, IncompatiblePluginError):
        return INSTALL_INCOMPATIBLE, EXIT_INCOMPATIBLE
    if isinstance(exc, PluginIntegrityError):
        return INSTALL_INTEGRITY_FAILED, EXIT_INTEGRITY
    if isinstance(exc, PluginRegistryUnavailableError):
        return INSTALL_REGISTRY_UNAVAILABLE, EXIT_REGISTRY_UNAVAILABLE
    if isinstance(exc, PluginDependencyError):
        return INSTALL_DEPENDENCIES_FAILED, EXIT_DEPENDENCIES
    return INSTALL_FAILED, EXIT_FAILED


def registry_unavailable_policy() -> str:
    value = os.getenv("PLUGIN_REGISTRY_UNAVAILABLE_POLICY", "fail").strip().lower()
    return value if value in {"fail", "skip"} else "fail"


def sync_plugins(
    manager: Any,
    raw_specs: Optional[str],
    *,
    unavailable_policy: Optional[str] = None,
    echo: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    policy = unavailable_policy or registry_unavailable_policy()
    started_at = utc_now()
    specs, invalid = parse_plugin_specs(raw_specs)
    entries: list[dict[str, Any]] = []

    for raw in invalid:
        entries.append(
            {
                "name": None,
                "version": None,
                "sha256": None,
                "status": INSTALL_INVALID_SPEC,
                "installedVersion": None,
                "exitCode": EXIT_FAILED,
                "error": redact_error(f"Invalid plugin spec '{raw}'"),
                "durationMs": 0,
            }
        )

    for spec in specs:
        if echo:
            echo(f"[brainapi] Installing plugin: {spec.name} v{spec.version}")
        started = time.monotonic()
        entry: dict[str, Any] = {
            "name": spec.name,
            "version": spec.version,
            "sha256": spec.sha256,
            "status": INSTALL_FAILED,
            "installedVersion": None,
            "exitCode": EXIT_FAILED,
            "error": None,
            "durationMs": 0,
        }
        try:
            manifest, changed = manager.install_with_outcome(
                spec.name, version=spec.version, sha256=spec.sha256
            )
            entry["status"] = INSTALL_INSTALLED if changed else INSTALL_ALREADY_INSTALLED
            entry["installedVersion"] = manifest.version
            entry["exitCode"] = EXIT_OK
        except Exception as exc:
            status, code = classify_install_error(exc)
            entry["status"] = status
            entry["exitCode"] = code
            entry["error"] = redact_error(exc)
            if echo:
                echo(f"[brainapi] Failed to install plugin '{spec.name}': {entry['error']}")
        entry["durationMs"] = int((time.monotonic() - started) * 1000)
        entries.append(entry)

    blocking = [
        entry
        for entry in entries
        if entry["status"] not in INSTALL_OK_STATUSES
        and not (entry["status"] == INSTALL_REGISTRY_UNAVAILABLE and policy == "skip")
    ]
    return {
        "schemaVersion": REPORT_SCHEMA_VERSION,
        "service": INSTALL_REPORT_NAME,
        "brainapiVersion": getattr(manager, "brainapi_version", None),
        "registryUnavailablePolicy": policy,
        "startedAt": started_at,
        "finishedAt": utc_now(),
        "ok": all(entry["status"] in INSTALL_OK_STATUSES for entry in entries),
        "exitCode": EXIT_OK if not blocking else EXIT_FAILED,
        "plugins": entries,
    }
