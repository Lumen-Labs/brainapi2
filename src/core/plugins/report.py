from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from src.core.plugins.manifest import versions_equal
from src.core.plugins.specs import PluginSpec

logger = logging.getLogger("brainapi.plugins")

STATUS_DIRNAME = ".status"
REPORT_SCHEMA_VERSION = 1
MAX_ERROR_LENGTH = 500
SERVICE_NAMES = ("api", "mcp", "worker")
INSTALL_REPORT_NAME = "install"

STATUS_LOADED = "loaded"
STATUS_FAILED = "failed"
STATUS_INCOMPATIBLE = "incompatible"
STATUS_MISSING = "missing"
STATUS_SKIPPED = "skipped"
UNHEALTHY_STATUSES = {STATUS_FAILED, STATUS_INCOMPATIBLE, STATUS_MISSING}

_REDACTED = "[redacted]"
_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|_)(?:KEY|APIKEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PAT|CREDENTIALS?|AUTH|URI|URL|DSN|CONNECTION_STRING)(?:$|_)",
    re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def redact_error(message: object, environ: Optional[Mapping[str, str]] = None) -> str:
    text = str(message or "")
    env = os.environ if environ is None else environ
    secrets: set[str] = set()
    for key, value in env.items():
        if not value:
            continue
        if _SENSITIVE_KEY_RE.search(key):
            if len(value) >= 4:
                secrets.add(value)
        elif len(value) >= 24 and not value.startswith("/"):
            secrets.add(value)
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, _REDACTED)
    text = " ".join(text.split())
    if len(text) > MAX_ERROR_LENGTH:
        text = text[: MAX_ERROR_LENGTH - 3] + "..."
    return text


@dataclass
class PluginLoadResult:
    name: str
    version: Optional[str]
    status: str
    error: Optional[str] = None
    priority: Optional[int] = None
    brainapi_version: str = ""
    duration_ms: int = 0

    @property
    def loaded(self) -> bool:
        return self.status == STATUS_LOADED

    def to_dict(self, desired: Optional[PluginSpec] = None) -> dict[str, Any]:
        desired_version = desired.version if desired and desired.pinned else None
        matches = None
        if desired is not None:
            matches = self.loaded and (
                desired_version is None
                or (self.version is not None and versions_equal(self.version, desired_version))
            )
        return {
            "name": self.name,
            "version": self.version,
            "loaded": self.loaded,
            "status": self.status,
            "error": self.error,
            "priority": self.priority,
            "brainapiVersion": self.brainapi_version,
            "desiredVersion": desired_version,
            "matchesDesired": matches,
            "durationMs": self.duration_ms,
        }


def missing_results(
    desired: Iterable[PluginSpec], present_names: Iterable[str]
) -> list[PluginLoadResult]:
    present = set(present_names)
    return [
        PluginLoadResult(
            name=spec.name,
            version=None,
            status=STATUS_MISSING,
            error=f"Plugin '{spec.name}' is listed in BRAINAPI_PLUGINS but is not installed",
        )
        for spec in desired
        if spec.name not in present
    ]


def configured_failure_policy() -> str:
    default_policy = (
        "warn" if os.getenv("ENV", "production").strip().lower() == "development" else "fail"
    )
    return os.getenv("PLUGIN_FAILURE_POLICY", default_policy).strip().lower()


def build_load_report(
    *,
    service: str,
    results: Iterable[PluginLoadResult],
    desired: Iterable[PluginSpec],
    strict: bool,
    started_at: str,
    brainapi_version: str,
    policy: Optional[str] = None,
) -> dict[str, Any]:
    desired_list = list(desired)
    desired_by_name = {spec.name: spec for spec in desired_list}
    result_list = list(results)
    plugins = [result.to_dict(desired_by_name.get(result.name)) for result in result_list]
    counts = {
        status: sum(1 for result in result_list if result.status == status)
        for status in (STATUS_LOADED, STATUS_FAILED, STATUS_INCOMPATIBLE, STATUS_MISSING, STATUS_SKIPPED)
    }
    ok = not any(result.status in UNHEALTHY_STATUSES for result in result_list) and all(
        entry["matchesDesired"] is not False for entry in plugins
    )
    return {
        "schemaVersion": REPORT_SCHEMA_VERSION,
        "service": service,
        "brainapiVersion": brainapi_version,
        "policy": policy if policy is not None else configured_failure_policy(),
        "strict": strict,
        "startedAt": started_at,
        "finishedAt": utc_now(),
        "ok": ok,
        "desired": [spec.to_dict() for spec in desired_list],
        "summary": counts,
        "plugins": plugins,
    }


def status_path(plugins_dir: Path, name: str) -> Path:
    return plugins_dir / STATUS_DIRNAME / f"{name}.json"


def write_status_file(plugins_dir: Path, name: str, payload: Mapping[str, Any]) -> Optional[Path]:
    if not plugins_dir.is_dir():
        return None
    target = status_path(plugins_dir, name)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{name}-", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=False)
                handle.write("\n")
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
    except OSError as exc:
        logger.warning("Could not write plugin status file '%s': %s", target, exc)
        return None
    return target


def read_status_file(plugins_dir: Path, name: str) -> Optional[dict[str, Any]]:
    target = status_path(plugins_dir, name)
    try:
        with target.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def collect_status_reports(
    plugins_dir: Path, overrides: Optional[Mapping[str, Optional[dict[str, Any]]]] = None
) -> dict[str, Any]:
    overrides = overrides or {}
    services: dict[str, Optional[dict[str, Any]]] = {}
    for service in SERVICE_NAMES:
        report = overrides.get(service)
        services[service] = report if report is not None else read_status_file(plugins_dir, service)
    return {
        "services": services,
        "install": read_status_file(plugins_dir, INSTALL_REPORT_NAME),
    }
