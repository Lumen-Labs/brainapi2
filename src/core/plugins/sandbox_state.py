from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from src.core.plugins.capability import SUPPORTED_SCOPES
from src.core.plugins.sandbox import (
    SandboxDispatcher,
    SandboxError,
    SandboxPlugin,
    activate_sandbox_plugin,
    deactivate_sandbox_plugin,
    get_dispatcher,
    manifest_identity_error,
    sandbox_registry,
    sweep_retired,
)
from src.core.search.hooks import HookConflictError

logger = logging.getLogger("brainapi.plugins.sandbox")

STATE_FILENAME = "desired.json"
DEFAULT_STATE_DIR = "/run/brainapi/plugins"
DEFAULT_STATUS_DIR = "/tmp/brainapi-sandbox"
POLL_SECONDS = 1.0
RETRY_DELAYS = (1.0, 2.0, 5.0, 10.0, 30.0)
INSTANCE_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
PLUGIN_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

STATE_PENDING = "pending"
STATE_ACTIVE = "active"
STATE_FAILED = "failed"


class DesiredStateError(ValueError):
    pass


@dataclass(frozen=True)
class DesiredPlugin:
    name: str
    version: str
    instance: str
    permissions: tuple[str, ...]
    rerankers: tuple[str, ...]
    retrievers: tuple[str, ...]
    has_routes: bool
    since_generation: int
    archive_sha256: str = ""
    image_digest: str = ""

    @property
    def url(self) -> str:
        return f"http://{self.instance}:8080"


@dataclass(frozen=True)
class DesiredState:
    generation: int
    content_hash: str
    plugins: tuple[DesiredPlugin, ...]
    operation_id: str = ""
    revoke: tuple[str, ...] = ()


@dataclass
class _PluginRuntime:
    desired: DesiredPlugin
    state: str = STATE_PENDING
    error: Optional[str] = None
    attempts: int = 0
    next_retry_at: float = 0.0


def state_dir() -> Path:
    return Path(os.getenv("PLUGIN_SANDBOX_STATE_DIR", DEFAULT_STATE_DIR))


def sandbox_bootstrap_ready() -> bool:
    raw = os.getenv("PLUGIN_SANDBOX_STATE_DIR", "").strip().strip('"')
    return bool(raw) and Path(raw).is_dir()


def loads_in_sandbox(runtime: str) -> bool:
    if runtime == "sandboxed":
        return True
    return runtime == "both" and sandbox_bootstrap_ready()


def status_dir() -> Path:
    return Path(os.getenv("PLUGIN_SANDBOX_STATUS_DIR", DEFAULT_STATUS_DIR))


def desired_path(directory: Optional[Path] = None) -> Path:
    return (directory or state_dir()) / STATE_FILENAME


def content_hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _strings(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise DesiredStateError("hook and permission lists must be arrays")
    return tuple(str(item) for item in value)


def parse_desired(raw: bytes) -> DesiredState:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise DesiredStateError("desired state is not valid JSON") from exc
    if not isinstance(data, dict):
        raise DesiredStateError("desired state must be an object")
    if data.get("schema") != 1:
        raise DesiredStateError("desired state schema must be 1")
    generation = data.get("generation")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
        raise DesiredStateError("generation must be a non-negative integer")
    plugins_raw = data.get("plugins")
    if not isinstance(plugins_raw, list):
        raise DesiredStateError("plugins must be an array")
    plugins: list[DesiredPlugin] = []
    seen: set[str] = set()
    for item in plugins_raw:
        if not isinstance(item, dict):
            raise DesiredStateError("each plugin must be an object")
        name = str(item.get("name") or "").strip()
        instance = str(item.get("instance") or "").strip()
        version = str(item.get("version") or "").strip()
        if not PLUGIN_NAME_RE.match(name):
            raise DesiredStateError(f"invalid plugin name '{name}'")
        if name in seen:
            raise DesiredStateError(f"duplicate plugin '{name}'")
        if not INSTANCE_RE.match(instance):
            raise DesiredStateError(f"invalid instance for '{name}'")
        if not version:
            raise DesiredStateError(f"plugin '{name}' is missing a version")
        hooks = item.get("hooks") or {}
        if not isinstance(hooks, dict):
            raise DesiredStateError(f"plugin '{name}' hooks must be an object")
        since = item.get("since_generation", generation)
        if not isinstance(since, int) or isinstance(since, bool) or since < 0:
            raise DesiredStateError(f"plugin '{name}' has an invalid since_generation")
        permissions = tuple(
            scope for scope in _strings(item.get("permissions")) if scope in SUPPORTED_SCOPES
        )
        plugins.append(
            DesiredPlugin(
                name=name,
                version=version,
                instance=instance,
                permissions=permissions,
                rerankers=_strings(hooks.get("rerankers")),
                retrievers=_strings(hooks.get("retrievers")),
                has_routes=bool(item.get("has_routes", False)),
                since_generation=since,
                archive_sha256=str(item.get("archive_sha256") or ""),
                image_digest=str(item.get("image_digest") or ""),
            )
        )
        seen.add(name)
    revoke_raw = data.get("revoke") or []
    if not isinstance(revoke_raw, list):
        raise DesiredStateError("revoke must be an array")
    return DesiredState(
        generation=generation,
        content_hash=content_hash(raw),
        plugins=tuple(plugins),
        operation_id=str(data.get("operation_id") or ""),
        revoke=tuple(str(item) for item in revoke_raw),
    )


def read_desired(path: Path) -> Optional[DesiredState]:
    if not path.is_file():
        return None
    return parse_desired(path.read_bytes())


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def read_process_reports(directory: Optional[Path] = None) -> list[dict[str, Any]]:
    root = directory or status_dir()
    if not root.is_dir():
        return []
    reports: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        pid = payload.get("pid")
        if not isinstance(pid, int) or not _pid_alive(pid):
            continue
        reports.append(payload)
    return reports


def wait_for_generation(
    generation: int,
    *,
    content_hash_value: Optional[str] = None,
    plugin: Optional[str] = None,
    timeout: float = 30.0,
    directory: Optional[Path] = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    deadline = clock() + timeout
    last_error = "no API process has reported sandbox state"
    while True:
        reports = read_process_reports(directory)
        if reports:
            mismatch = _confirmation_error(reports, generation, content_hash_value, plugin)
            if mismatch is None:
                return {"ok": True, "generation": generation, "processes": reports}
            last_error = mismatch
        if clock() >= deadline:
            return {"ok": False, "generation": generation, "error": last_error, "processes": reports}
        sleeper(0.1)


def _confirmation_error(
    reports: list[dict[str, Any]],
    generation: int,
    content_hash_value: Optional[str],
    plugin: Optional[str],
) -> Optional[str]:
    for report in reports:
        if report.get("generation") != generation:
            return f"pid {report.get('pid')} has not applied generation {generation}"
        if content_hash_value and report.get("content_hash") != content_hash_value:
            return f"pid {report.get('pid')} applied a different desired state"
        plugins = report.get("plugins") or {}
        if not isinstance(plugins, dict):
            return f"pid {report.get('pid')} reported invalid plugin state"
        names = [plugin] if plugin else list(plugins)
        for name in names:
            state = plugins.get(name)
            if state != STATE_ACTIVE:
                return f"pid {report.get('pid')} plugin '{name}' is {state or 'missing'}"
    return None


@dataclass
class SandboxReconciler:
    dispatcher: SandboxDispatcher = field(default_factory=get_dispatcher)
    desired_file: Path = field(default_factory=desired_path)
    report_dir: Path = field(default_factory=status_dir)
    clock: Callable[[], float] = time.monotonic
    poll_seconds: float = POLL_SECONDS

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._applied: Optional[DesiredState] = None
        self._plugins: dict[str, _PluginRuntime] = {}
        self._error: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._retire_started: dict[str, float] = {}

    def start(self) -> None:
        self.apply_once()
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="sandbox-state", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2)
        self._thread = None
        self._clear_report()

    def apply_once(self) -> None:
        with self._lock:
            self._apply_locked()
            self._retry_locked()
            sweep_retired(self.dispatcher, now=self.clock(), started=self._retire_started)
            self._write_report_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._report_locked()

    def _run(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            try:
                self.apply_once()
            except Exception:
                logger.exception("Sandbox state reconcile failed")

    def _apply_locked(self) -> None:
        path = self.desired_file
        if not path.is_file():
            return
        try:
            raw = path.read_bytes()
            desired = parse_desired(raw)
        except (OSError, DesiredStateError) as exc:
            self._error = str(exc)
            logger.warning("Keeping last sandbox state: %s", exc)
            return
        current = self._applied
        if current is not None:
            if desired.generation < current.generation:
                self._error = (
                    f"rejected generation {desired.generation}; "
                    f"generation {current.generation} is already applied"
                )
                return
            if desired.generation == current.generation:
                if desired.content_hash != current.content_hash:
                    self._error = (
                        f"rejected generation {desired.generation} with different content"
                    )
                return
        self._error = None
        self._reconcile_locked(desired)
        self._applied = desired

    def _reconcile_locked(self, desired: DesiredState) -> None:
        wanted = {plugin.name: plugin for plugin in desired.plugins}
        revoked = set(desired.revoke)
        for name in list(self._plugins):
            if name not in wanted or name in revoked:
                deactivate_sandbox_plugin(
                    name,
                    self.dispatcher.registry,
                    revoke=name in revoked,
                )
                self._plugins.pop(name, None)
        for plugin in desired.plugins:
            if plugin.name in revoked:
                continue
            runtime = self._plugins.get(plugin.name)
            if runtime is not None and runtime.desired == plugin and runtime.state == STATE_ACTIVE:
                continue
            if runtime is not None and runtime.desired.instance != plugin.instance:
                deactivate_sandbox_plugin(plugin.name, self.dispatcher.registry)
            self._plugins[plugin.name] = _PluginRuntime(desired=plugin)
            self._activate_locked(self._plugins[plugin.name])

    def _activate_locked(self, runtime: _PluginRuntime) -> None:
        plugin = runtime.desired
        registered = SandboxPlugin(
            name=plugin.name,
            url=plugin.url,
            version=plugin.version,
            permissions=plugin.permissions,
            rerankers=plugin.rerankers,
            retrievers=plugin.retrievers,
            has_routes=plugin.has_routes,
            instance=plugin.instance,
        )
        runtime.attempts += 1
        try:
            manifest = self.dispatcher.fetch_manifest(plugin.name, plugin.url, plugin.instance)
        except SandboxError as exc:
            try:
                activate_sandbox_plugin(self.dispatcher, registered)
            except HookConflictError as conflict:
                runtime.state = STATE_FAILED
                runtime.error = str(conflict)
                return
            runtime.state = STATE_PENDING
            runtime.error = str(exc)
            delay = RETRY_DELAYS[min(runtime.attempts - 1, len(RETRY_DELAYS) - 1)]
            runtime.next_retry_at = self.clock() + delay
            return
        mismatch = manifest_identity_error(registered, manifest)
        if mismatch:
            deactivate_sandbox_plugin(plugin.name, self.dispatcher.registry, revoke=True)
            runtime.state = STATE_FAILED
            runtime.error = mismatch
            runtime.next_retry_at = 0.0
            return
        try:
            activate_sandbox_plugin(self.dispatcher, registered)
        except HookConflictError as exc:
            runtime.state = STATE_FAILED
            runtime.error = str(exc)
            return
        runtime.state = STATE_ACTIVE
        runtime.error = None
        runtime.next_retry_at = 0.0

    def _retry_locked(self) -> None:
        now = self.clock()
        for runtime in self._plugins.values():
            if runtime.state != STATE_PENDING or now < runtime.next_retry_at:
                continue
            self._activate_locked(runtime)

    def _report_locked(self) -> dict[str, Any]:
        applied = self._applied
        return {
            "pid": os.getpid(),
            "generation": None if applied is None else applied.generation,
            "content_hash": None if applied is None else applied.content_hash,
            "error": self._error,
            "plugins": {name: runtime.state for name, runtime in sorted(self._plugins.items())},
            "plugin_errors": {
                name: runtime.error
                for name, runtime in sorted(self._plugins.items())
                if runtime.error
            },
            "in_flight": sum(
                self.dispatcher.in_flight(plugin)
                for plugin in self.dispatcher.registry.retiring()
            ),
        }

    def _write_report_locked(self) -> None:
        directory = self.report_dir
        try:
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{os.getpid()}.json"
            tmp = directory / f".{os.getpid()}.json.tmp"
            tmp.write_text(json.dumps(self._report_locked(), sort_keys=True), encoding="utf-8")
            tmp.replace(target)
        except OSError as exc:
            logger.warning("Could not write sandbox state report: %s", exc)

    def _clear_report(self) -> None:
        try:
            (self.report_dir / f"{os.getpid()}.json").unlink(missing_ok=True)
        except OSError:
            return


_reconciler: Optional[SandboxReconciler] = None
_reconciler_lock = threading.Lock()


def get_reconciler() -> SandboxReconciler:
    global _reconciler
    with _reconciler_lock:
        if _reconciler is None:
            _reconciler = SandboxReconciler()
        return _reconciler


def set_reconciler(reconciler: Optional[SandboxReconciler]) -> None:
    global _reconciler
    with _reconciler_lock:
        _reconciler = reconciler


def sandbox_status() -> dict[str, Any]:
    reconciler = _reconciler
    local = None if reconciler is None else reconciler.snapshot()
    return {
        "process": local,
        "processes": read_process_reports(),
        "registered": sandbox_registry.names(),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="sandbox_state")
    sub = parser.add_subparsers(dest="command", required=True)
    wait = sub.add_parser("wait")
    wait.add_argument("--generation", type=int, required=True)
    wait.add_argument("--content-hash")
    wait.add_argument("--plugin")
    wait.add_argument("--timeout", type=float, default=30.0)
    wait.add_argument("--status-dir")
    args = parser.parse_args(argv)
    directory = Path(args.status_dir) if args.status_dir else None
    result = wait_for_generation(
        args.generation,
        content_hash_value=args.content_hash,
        plugin=args.plugin,
        timeout=args.timeout,
        directory=directory,
    )
    json.dump(result, sys.stdout)
    sys.stdout.write("\n")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
