from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

PLUGINS_ENV = "BRAINAPI_PLUGINS"
STRICT_ENV = "BRAINAPI_PLUGINS_STRICT"

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+_-]{0,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class PluginSpec:
    name: str
    version: str = "latest"
    sha256: Optional[str] = None

    @property
    def pinned(self) -> bool:
        return self.version != "latest"

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "sha256": self.sha256}


def is_valid_plugin_name(name: str) -> bool:
    return bool(_NAME_RE.match(name or "")) and name not in {".", ".."}


def parse_plugin_spec(raw: str) -> PluginSpec:
    spec = raw.strip()
    digest: Optional[str] = None
    if "@" in spec:
        spec, digest = spec.rsplit("@", 1)
        if not SHA256_RE.match(digest):
            raise ValueError(f"invalid sha256 digest in plugin spec '{raw.strip()}'")
    name, sep, version = spec.partition(":")
    if not sep or not version:
        version = "latest"
    if not is_valid_plugin_name(name):
        raise ValueError(f"invalid plugin name in spec '{raw.strip()}'")
    if not _VERSION_RE.match(version):
        raise ValueError(f"invalid plugin version in spec '{raw.strip()}'")
    return PluginSpec(name=name, version=version, sha256=digest)


def parse_plugin_specs(raw: Optional[str]) -> tuple[list[PluginSpec], list[str]]:
    specs: list[PluginSpec] = []
    invalid: list[str] = []
    seen: set[str] = set()
    for chunk in (raw or "").split(","):
        if not chunk.strip():
            continue
        try:
            spec = parse_plugin_spec(chunk)
        except ValueError:
            invalid.append(chunk.strip())
            continue
        if spec.name in seen:
            specs = [s for s in specs if s.name != spec.name]
        seen.add(spec.name)
        specs.append(spec)
    return specs, invalid


def desired_plugins_from_env() -> list[PluginSpec]:
    specs, _invalid = parse_plugin_specs(os.getenv(PLUGINS_ENV, ""))
    return specs


def strict_mode_from_env() -> bool:
    return os.getenv(STRICT_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
