from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from src.core.plugins.gate import PluginGate, opt_in_required, plugin_gate
from src.core.plugins.manifest import PluginManifest

PLUGIN_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

CatalogProvider = Callable[[], list[PluginManifest]]


class PluginEnablementError(RuntimeError):
    pass


class BrainNotFoundForPluginsError(PluginEnablementError):
    pass


class PluginNotInstalledError(PluginEnablementError):
    pass


class InvalidPluginNameError(PluginEnablementError):
    pass


def _unavailable_sandbox_plugins(enabled: list[str]) -> list[str]:
    from src.core.plugins.sandbox import get_dispatcher, sandbox_registry

    dispatcher = get_dispatcher()
    return sorted(
        name for name in enabled if sandbox_registry.get(name) and dispatcher.breaker_open(name)
    )


def summarize_manifest(manifest: PluginManifest) -> dict[str, Any]:
    return {
        "name": manifest.name,
        "version": manifest.version,
        "description": manifest.description,
        "scope": manifest.scope,
        "runtime": manifest.runtime,
        "permissions": list(manifest.permissions),
        "resources": dict(manifest.resources),
        "tags": list(manifest.tags),
    }


@dataclass
class PluginEnablementService:
    data: Any
    catalog: CatalogProvider
    gate: PluginGate = plugin_gate

    def _manifests(self) -> dict[str, PluginManifest]:
        return {manifest.name: manifest for manifest in self.catalog()}

    def _brain(self, brain_id: str) -> Any:
        brain = self.data.get_brain(name_key=brain_id)
        if brain is None:
            raise BrainNotFoundForPluginsError(brain_id)
        return brain

    def state(self, brain_id: str) -> dict[str, Any]:
        brain = self._brain(brain_id)
        enabled = list(getattr(brain, "enabled_plugins", None) or [])
        manifests = self._manifests()
        return {
            "opt_in_required": opt_in_required(),
            "enabled": enabled,
            "installed": [summarize_manifest(m) for m in manifests.values()],
            "unavailable": _unavailable_sandbox_plugins(enabled),
        }

    def enable(self, brain_id: str, plugin: str) -> dict[str, Any]:
        if not PLUGIN_NAME_PATTERN.match(plugin or ""):
            raise InvalidPluginNameError(plugin)
        brain = self._brain(brain_id)
        manifest = self._manifests().get(plugin)
        if manifest is None:
            raise PluginNotInstalledError(plugin)
        current = list(getattr(brain, "enabled_plugins", None) or [])
        if plugin not in current:
            current.append(plugin)
            self.data.set_brain_enabled_plugins(name_key=brain_id, plugins=sorted(current))
        self.gate.invalidate(brain_id)
        return self.state(brain_id)

    def disable(self, brain_id: str, plugin: str) -> dict[str, Any]:
        if not PLUGIN_NAME_PATTERN.match(plugin or ""):
            raise InvalidPluginNameError(plugin)
        brain = self._brain(brain_id)
        current = list(getattr(brain, "enabled_plugins", None) or [])
        if plugin in current:
            remaining = sorted(name for name in current if name != plugin)
            self.data.set_brain_enabled_plugins(name_key=brain_id, plugins=remaining)
        self.gate.invalidate(brain_id)
        return self.state(brain_id)

    def replace(self, brain_id: str, plugins: list[str]) -> dict[str, Any]:
        brain = self._brain(brain_id)
        manifests = self._manifests()
        wanted: list[str] = []
        for plugin in plugins:
            if not PLUGIN_NAME_PATTERN.match(plugin or ""):
                raise InvalidPluginNameError(plugin)
            if plugin not in manifests:
                raise PluginNotInstalledError(plugin)
            if plugin not in wanted:
                wanted.append(plugin)
        if sorted(wanted) != sorted(getattr(brain, "enabled_plugins", None) or []):
            self.data.set_brain_enabled_plugins(name_key=brain_id, plugins=sorted(wanted))
        self.gate.invalidate(brain_id)
        return self.state(brain_id)


def installed_catalog(plugins_dir: Any) -> list[PluginManifest]:
    from pathlib import Path

    from src.core.plugins.catalog import PluginManifestCatalog
    from src.core.plugins.paths import plugin_search_dirs
    from src.core.plugins.sandbox import sandbox_registry

    primary = Path(plugins_dir)
    extra = [
        path
        for path in plugin_search_dirs()
        if path.resolve() != primary.resolve()
    ]
    local = PluginManifestCatalog(primary, extra_dirs=extra).discover(validate=True)
    taken = {manifest.name for manifest in local}
    return local + [item for item in sandbox_registry.manifests() if item.name not in taken]
