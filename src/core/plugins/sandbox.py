from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import httpx

from src.core.plugins.capability import (
    SUPPORTED_SCOPES,
    CapabilityService,
    get_capability_service,
)
from src.core.plugins.gate import SCOPE_BRAIN, plugin_gate
from src.core.plugins.manifest import PluginManifest
from src.core.plugins.request_context import current_brain
from src.core.search.hooks import (
    HookConflictError,
    register_search_reranker,
    register_search_retriever,
    search_hooks,
    unregister_search_hooks,
)

logger = logging.getLogger("brainapi.plugins.sandbox")

SECRET_HEADER = "X-Host-Secret"
TOKEN_HEADER = "X-Capability-Token"
DEFAULT_TIMEOUT_SECONDS = 5.0
BREAKER_FAILURES = 3
BREAKER_COOLDOWN_SECONDS = 30.0
DRAIN_SECONDS = 60.0


def derive_host_secret(master: str, instance: str) -> str:
    if not instance:
        return master
    return hmac.new(master.encode("utf-8"), instance.encode("utf-8"), hashlib.sha256).hexdigest()


def manifest_identity_error(plugin: SandboxPlugin, manifest: dict[str, Any]) -> Optional[str]:
    reported_name = str(manifest.get("name") or manifest.get("plugin") or "")
    if reported_name != plugin.name:
        return f"host name '{reported_name}' differs from '{plugin.name}'"
    if str(manifest.get("version") or "") != plugin.version:
        return f"host version differs from '{plugin.version}'"
    reported_rerankers = tuple(sorted(str(item) for item in (manifest.get("rerankers") or [])))
    reported_retrievers = tuple(sorted(str(item) for item in (manifest.get("retrievers") or [])))
    if reported_rerankers != tuple(sorted(plugin.rerankers)):
        return "host rerankers do not match the approved hooks"
    if reported_retrievers != tuple(sorted(plugin.retrievers)):
        return "host retrievers do not match the approved hooks"
    if bool(manifest.get("has_routes", False)) != plugin.has_routes:
        return "host routes do not match the approved release"
    approved = set(plugin.permissions)
    extra = sorted(
        str(item)
        for item in (manifest.get("permissions") or [])
        if str(item) not in approved
    )
    if extra:
        return "host declares permissions beyond the approved list: " + ", ".join(extra)
    return None


class SandboxError(RuntimeError):
    pass


def is_safe_route_path(path: str) -> bool:
    if not path or len(path) > 512 or "\\" in path or "\x00" in path or "%" in path:
        return False
    return all(segment not in ("", ".", "..") for segment in path.split("/"))


@dataclass
class SandboxPlugin:
    name: str
    url: str
    version: str = "0.0.0"
    permissions: tuple[str, ...] = ()
    rerankers: tuple[str, ...] = ()
    retrievers: tuple[str, ...] = ()
    has_routes: bool = False
    description: str = ""
    instance: str = ""


class SandboxRegistry:
    def __init__(self) -> None:
        self._plugins: dict[str, SandboxPlugin] = {}
        self._retiring: dict[str, SandboxPlugin] = {}
        self._lock = threading.Lock()

    def register(self, plugin: SandboxPlugin) -> None:
        with self._lock:
            updated = dict(self._plugins)
            updated[plugin.name] = plugin
            self._plugins = updated

    def unregister(self, name: str) -> Optional[SandboxPlugin]:
        with self._lock:
            current = self._plugins.get(name)
            if current is None:
                return None
            updated = dict(self._plugins)
            updated.pop(name, None)
            self._plugins = updated
            return current

    def retire(self, plugin: SandboxPlugin) -> None:
        key = plugin.instance or plugin.name
        with self._lock:
            retiring = dict(self._retiring)
            retiring[key] = plugin
            self._retiring = retiring

    def drop_retired(self, key: str) -> None:
        with self._lock:
            if key not in self._retiring:
                return
            retiring = dict(self._retiring)
            retiring.pop(key, None)
            self._retiring = retiring

    def retiring(self) -> list[SandboxPlugin]:
        return list(self._retiring.values())

    def get(self, name: str) -> Optional[SandboxPlugin]:
        return self._plugins.get(name)

    def resolve(self, name: str, instance: Optional[str] = None) -> Optional[SandboxPlugin]:
        if instance:
            active = self._plugins.get(name)
            if active is not None and active.instance == instance:
                return active
            retired = self._retiring.get(instance)
            if retired is not None and retired.name == name:
                return retired
            return None
        return self._plugins.get(name)

    def names(self) -> list[str]:
        return sorted(self._plugins)

    def permissions_of(self, name: str, instance: Optional[str] = None) -> frozenset[str]:
        plugin = self.resolve(name, instance)
        if plugin is None:
            return frozenset()
        return frozenset(plugin.permissions) & SUPPORTED_SCOPES

    def manifests(self) -> list[PluginManifest]:
        return [
            PluginManifest(
                name=plugin.name,
                version=plugin.version,
                entry_point="sandbox",
                description=plugin.description,
                runtime="sandboxed",
                permissions=list(plugin.permissions),
            )
            for plugin in self._plugins.values()
        ]

    def reset(self) -> None:
        with self._lock:
            self._plugins = {}
            self._retiring = {}


sandbox_registry = SandboxRegistry()


@dataclass
class _Breaker:
    failures: int = 0
    opened_at: float = 0.0


@dataclass
class SandboxDispatcher:
    registry: SandboxRegistry = field(default_factory=lambda: sandbox_registry)
    capability: Optional[CapabilityService] = None
    host_secret: str = field(default_factory=lambda: os.getenv("PLUGIN_HOST_SECRET", ""))
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    transport: Optional[httpx.BaseTransport] = None
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        self._client = httpx.Client(timeout=self.timeout, transport=self.transport)
        self._breakers: dict[str, _Breaker] = {}
        self._inflight: dict[str, int] = {}
        self._lock = threading.Lock()

    def _service(self) -> CapabilityService:
        return self.capability or get_capability_service()

    def secret_for(self, plugin: Optional[SandboxPlugin] = None, instance: str = "") -> str:
        key = instance or (plugin.instance if plugin is not None else "")
        return derive_host_secret(self.host_secret, key)

    def _headers(self, token: Optional[str] = None, plugin: Optional[SandboxPlugin] = None, instance: str = "") -> dict[str, str]:
        headers = {SECRET_HEADER: self.secret_for(plugin, instance)}
        if token:
            headers[TOKEN_HEADER] = token
        return headers

    def _mint(self, plugin: SandboxPlugin, brain_id: str) -> str:
        return self._service().issue(
            brain=brain_id,
            plugin=plugin.name,
            scopes=self.registry.permissions_of(plugin.name, plugin.instance or None),
            instance=plugin.instance or None,
        )

    def begin_call(self, plugin: SandboxPlugin) -> None:
        key = plugin.instance or plugin.name
        with self._lock:
            self._inflight[key] = self._inflight.get(key, 0) + 1

    def end_call(self, plugin: SandboxPlugin) -> None:
        key = plugin.instance or plugin.name
        with self._lock:
            current = self._inflight.get(key, 0) - 1
            if current <= 0:
                self._inflight.pop(key, None)
            else:
                self._inflight[key] = current

    def in_flight(self, plugin: SandboxPlugin) -> int:
        key = plugin.instance or plugin.name
        with self._lock:
            return self._inflight.get(key, 0)

    def breaker_open(self, plugin: str) -> bool:
        with self._lock:
            state = self._breakers.get(plugin)
            if state is None or state.failures < BREAKER_FAILURES:
                return False
            if self.clock() - state.opened_at >= BREAKER_COOLDOWN_SECONDS:
                state.failures = BREAKER_FAILURES - 1
                return False
            return True

    def _record(self, plugin: str, ok: bool) -> None:
        with self._lock:
            state = self._breakers.setdefault(plugin, _Breaker())
            if ok:
                state.failures = 0
                return
            state.failures += 1
            if state.failures >= BREAKER_FAILURES:
                state.opened_at = self.clock()

    def invoke(self, plugin_name: str, kind: str, name: str, brain_id: str, args: dict[str, Any]) -> Any:
        plugin = self.registry.get(plugin_name)
        if plugin is None:
            raise SandboxError(f"Plugin '{plugin_name}' is not a sandboxed plugin.")
        breaker_key = plugin.instance or plugin_name
        if self.breaker_open(breaker_key):
            raise SandboxError(f"Plugin host '{plugin_name}' is temporarily unavailable.")
        token = self._mint(plugin, brain_id)
        self.begin_call(plugin)
        try:
            try:
                response = self._client.post(
                    f"{plugin.url.rstrip('/')}/invoke",
                    json={"kind": kind, "name": name, "token": token, "args": args},
                    headers=self._headers(plugin=plugin),
                )
            except httpx.HTTPError as exc:
                self._record(breaker_key, False)
                raise SandboxError(f"Plugin host unreachable: {type(exc).__name__}") from exc
            if response.status_code >= 500:
                self._record(breaker_key, False)
                raise SandboxError(f"Plugin host returned {response.status_code}.")
            if response.status_code >= 400:
                self._record(breaker_key, True)
                raise SandboxError(f"Plugin host rejected the call ({response.status_code}).")
            self._record(breaker_key, True)
            try:
                return response.json()["result"]
            except (ValueError, KeyError) as exc:
                raise SandboxError("Plugin host returned an invalid response.") from exc
        finally:
            self.end_call(plugin)

    def forward_route(
        self,
        plugin_name: str,
        brain_id: str,
        method: str,
        path: str,
        query: dict[str, str],
        body: bytes,
        content_type: Optional[str],
    ) -> httpx.Response:
        plugin = self.registry.get(plugin_name)
        if plugin is None or not plugin.has_routes:
            raise SandboxError("This plugin has no routes.")
        if not is_safe_route_path(path):
            raise SandboxError("Invalid plugin route path.")
        breaker_key = plugin.instance or plugin_name
        if self.breaker_open(breaker_key):
            raise SandboxError(f"Plugin host '{plugin_name}' is temporarily unavailable.")
        token = self._mint(plugin, brain_id)
        headers = self._headers(token, plugin=plugin)
        if content_type:
            headers["Content-Type"] = content_type
        self.begin_call(plugin)
        try:
            try:
                response = self._client.request(
                    method,
                    f"{plugin.url.rstrip('/')}/plugin/{path.lstrip('/')}",
                    params=query,
                    content=body,
                    headers=headers,
                )
            except httpx.HTTPError as exc:
                self._record(breaker_key, False)
                raise SandboxError(f"Plugin host unreachable: {type(exc).__name__}") from exc
            self._record(breaker_key, response.status_code < 500)
            return response
        finally:
            self.end_call(plugin)

    def fetch_manifest(self, name: str, url: str, instance: str = "") -> dict[str, Any]:
        try:
            response = self._client.get(
                f"{url.rstrip('/')}/manifest",
                headers=self._headers(instance=instance),
            )
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise SandboxError(f"Could not read manifest for '{name}': {type(exc).__name__}") from exc


def _fallback_rerank(candidates: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    return list(candidates)[: max(1, int(k or len(candidates) or 1))]


def make_reranker(dispatcher: SandboxDispatcher, plugin: SandboxPlugin, name: str):
    def rerank(query: str, candidates: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        brain = current_brain()
        if not brain or not candidates:
            return _fallback_rerank(candidates, k)
        try:
            result = dispatcher.invoke(
                plugin.name, "rerank", name, brain, {"query": query, "candidates": candidates, "k": k}
            )
        except SandboxError as exc:
            logger.warning("Sandboxed rerank '%s' degraded to core order: %s", plugin.name, exc)
            return _fallback_rerank(candidates, k)
        if not isinstance(result, list):
            return _fallback_rerank(candidates, k)
        return result

    return rerank


def make_retriever(dispatcher: SandboxDispatcher, plugin: SandboxPlugin, name: str):
    def retrieve(query: str, brain_id: str, k: int):
        try:
            result = dispatcher.invoke(
                plugin.name, "retrieve", name, brain_id, {"query": query, "brain_id": brain_id, "k": k}
            )
        except SandboxError as exc:
            logger.warning("Sandboxed retriever '%s' returned no results: %s", plugin.name, exc)
            return [], {}, {}
        if not isinstance(result, dict):
            return [], {}, {}
        return (
            [str(item) for item in result.get("ids") or []],
            {str(key): float(value) for key, value in (result.get("scores") or {}).items()},
            {str(key): str(value) for key, value in (result.get("texts") or {}).items()},
        )

    return retrieve


def _hook_conflicts(plugin: SandboxPlugin) -> list[str]:
    hooks = search_hooks()
    conflicts: list[str] = []
    for name in plugin.rerankers:
        binding = hooks.rerankers.get(str(name).strip().lower())
        if binding is not None and binding.owner != plugin.name:
            conflicts.append(f"reranker:{name}")
    for name in plugin.retrievers:
        binding = hooks.retrievers.get(str(name).strip().lower())
        if binding is not None and binding.owner != plugin.name:
            conflicts.append(f"retriever:{name}")
    return conflicts


def activate_sandbox_plugin(dispatcher: SandboxDispatcher, plugin: SandboxPlugin) -> None:
    conflicts = _hook_conflicts(plugin)
    if conflicts:
        raise HookConflictError(
            f"hook_conflict: plugin '{plugin.name}' cannot register {', '.join(conflicts)}."
        )
    previous = dispatcher.registry.get(plugin.name)
    if previous is not None:
        unregister_search_hooks(plugin.name)
    dispatcher.registry.register(plugin)
    plugin_gate.register_plugin(plugin.name, SCOPE_BRAIN)
    try:
        for name in plugin.rerankers:
            register_search_reranker(name, make_reranker(dispatcher, plugin, name), plugin=plugin.name)
        for name in plugin.retrievers:
            register_search_retriever(name, make_retriever(dispatcher, plugin, name), plugin=plugin.name)
    except HookConflictError:
        unregister_search_hooks(plugin.name)
        if previous is None:
            dispatcher.registry.unregister(plugin.name)
        else:
            dispatcher.registry.register(previous)
        raise


def deactivate_sandbox_plugin(
    name: str,
    registry: Optional[SandboxRegistry] = None,
    *,
    revoke: bool = False,
) -> bool:
    target = registry or sandbox_registry
    removed = target.unregister(name)
    unregister_search_hooks(name)
    if removed is not None and removed.instance and not revoke:
        target.retire(removed)
    elif removed is not None and removed.instance:
        target.drop_retired(removed.instance)
    return removed is not None


def sweep_retired(
    dispatcher: SandboxDispatcher,
    *,
    now: Optional[float] = None,
    started: Optional[dict[str, float]] = None,
) -> None:
    clock = dispatcher.clock() if now is None else now
    seen = started if started is not None else {}
    for plugin in dispatcher.registry.retiring():
        key = plugin.instance or plugin.name
        seen.setdefault(key, clock)
        if dispatcher.in_flight(plugin) == 0 or clock - seen[key] >= DRAIN_SECONDS:
            dispatcher.registry.drop_retired(key)
            seen.pop(key, None)


def sandbox_hosts_from_env() -> dict[str, dict[str, Any]]:
    raw = os.getenv("PLUGIN_SANDBOX_HOSTS", "").strip()
    if not raw:
        return {}
    if not raw.startswith("{"):
        hosts: dict[str, dict[str, Any]] = {}
        for item in raw.split(","):
            name, separator, url = item.strip().partition("=")
            if separator and name.strip() and url.strip():
                hosts[name.strip()] = {"url": url.strip()}
        return hosts
    try:
        data = json.loads(raw)
    except ValueError:
        logger.error("PLUGIN_SANDBOX_HOSTS is not valid JSON; sandboxed plugins are disabled.")
        return {}
    hosts = {}
    if not isinstance(data, dict):
        return hosts
    for name, value in data.items():
        if isinstance(value, str):
            hosts[str(name)] = {"url": value}
        elif isinstance(value, dict) and isinstance(value.get("url"), str):
            hosts[str(name)] = value
    return hosts


def discover_sandbox_plugins(
    dispatcher: Optional[SandboxDispatcher] = None,
    hosts: Optional[dict[str, dict[str, Any]]] = None,
) -> list[str]:
    configured = hosts if hosts is not None else sandbox_hosts_from_env()
    if not configured:
        return []
    active = dispatcher or SandboxDispatcher()
    activated: list[str] = []
    for name, entry in configured.items():
        url = str(entry["url"])
        declared = {
            "version": entry.get("version"),
            "permissions": entry.get("permissions"),
            "rerankers": entry.get("rerankers"),
            "retrievers": entry.get("retrievers"),
        }
        manifest: dict[str, Any] = {}
        try:
            manifest = active.fetch_manifest(name, url)
        except SandboxError as exc:
            if not any(declared.values()):
                logger.warning("Sandboxed plugin '%s' skipped: %s", name, exc)
                continue
            logger.warning("Sandboxed plugin '%s' host not ready, using declared hooks: %s", name, exc)
        permissions = manifest.get("permissions", declared["permissions"]) or []
        plugin = SandboxPlugin(
            name=name,
            url=url,
            version=str(manifest.get("version") or declared["version"] or "0.0.0"),
            permissions=tuple(str(item) for item in permissions if str(item) in SUPPORTED_SCOPES),
            rerankers=tuple(str(item) for item in (manifest.get("rerankers") or declared["rerankers"] or [])),
            retrievers=tuple(str(item) for item in (manifest.get("retrievers") or declared["retrievers"] or [])),
            has_routes=bool(manifest.get("has_routes", entry.get("has_routes", False))),
        )
        activate_sandbox_plugin(active, plugin)
        activated.append(name)
    return activated


_dispatcher: Optional[SandboxDispatcher] = None


def get_dispatcher() -> SandboxDispatcher:
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = SandboxDispatcher()
    return _dispatcher


def set_dispatcher(dispatcher: Optional[SandboxDispatcher]) -> None:
    global _dispatcher
    _dispatcher = dispatcher
