import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version


MANIFEST_FILENAME = "plugin.yaml"

REQUIRED_FIELDS = ("name", "version", "entry_point")

VALID_SCOPES = ("brain", "deployment")
VALID_RUNTIMES = ("inprocess", "sandboxed", "both")
VALID_PERMISSIONS = (
    "data:read",
    "graph:read",
    "vector:read",
    "llm:small",
    "storage:own",
)


@dataclass
class PluginManifest:
    name: str
    version: str
    entry_point: str
    description: str = ""
    author: str = ""
    brainapi_version: str = ""
    priority: int = 100
    pip_dependencies: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    scope: str = "brain"
    runtime: str = "inprocess"
    permissions: list[str] = field(default_factory=list)
    resources: dict[str, int] = field(default_factory=dict)
    sandbox_dependencies: list[str] = field(default_factory=list)
    huggingface_models: list[str] = field(default_factory=list)
    plugin_dir: Optional[Path] = None

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.name or not self.name.strip():
            errors.append("'name' is required and cannot be empty")
        if not self.version or not self.version.strip():
            errors.append("'version' is required and cannot be empty")
        if not self.entry_point or not self.entry_point.strip():
            errors.append("'entry_point' is required and cannot be empty")
        if self.scope not in VALID_SCOPES:
            errors.append(f"'scope' must be one of {', '.join(VALID_SCOPES)}")
        if self.runtime not in VALID_RUNTIMES:
            errors.append(f"'runtime' must be one of {', '.join(VALID_RUNTIMES)}")
        unknown = [p for p in self.permissions if p not in VALID_PERMISSIONS]
        if unknown:
            errors.append(f"unknown permissions: {', '.join(sorted(unknown))}")
        if self.plugin_dir and not self.plugin_dir.is_dir():
            errors.append(f"plugin_dir '{self.plugin_dir}' is not a valid directory")
        return errors


def parse_manifest(manifest_path: Path) -> PluginManifest:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid manifest format in {manifest_path}: expected a YAML mapping")

    for field_name in REQUIRED_FIELDS:
        if field_name not in data:
            raise ValueError(f"Missing required field '{field_name}' in {manifest_path}")

    pip_dependencies = data.get("pip_dependencies") or []
    tags = data.get("tags") or []
    permissions = data.get("permissions") or []
    raw_resources = data.get("resources") or {}
    resources = (
        {str(k): int(v) for k, v in raw_resources.items()}
        if isinstance(raw_resources, dict)
        else {}
    )

    return PluginManifest(
        name=str(data["name"]),
        version=str(data["version"]),
        entry_point=str(data["entry_point"]),
        description=str(data.get("description", "")),
        author=str(data.get("author", "")),
        brainapi_version=str(data.get("brainapi_version", "")),
        priority=int(data.get("priority", 100)),
        pip_dependencies=list(pip_dependencies),
        tags=[str(t) for t in tags],
        scope=str(data.get("scope", "brain")).strip().lower(),
        runtime=str(data.get("runtime", "inprocess")).strip().lower(),
        permissions=[str(p) for p in permissions],
        resources=resources,
        sandbox_dependencies=[str(d) for d in (data.get("sandbox_dependencies") or [])],
        huggingface_models=[str(m) for m in (data.get("huggingface_models") or [])],
        plugin_dir=manifest_path.parent,
    )


def running_brainapi_version() -> str:
    from src.constants.data import BRAIN_VERSION

    return BRAIN_VERSION


def version_check_skipped() -> bool:
    if os.getenv("ENV", "production").strip().lower() != "development":
        return False
    return os.getenv("PLUGIN_SKIP_VERSION_CHECK", "").strip().lower() in {"1", "true", "yes", "on"}


def check_brainapi_compatibility(manifest: PluginManifest, running: str) -> Optional[str]:
    spec = (manifest.brainapi_version or "").strip()
    if not spec:
        return None
    try:
        ok = SpecifierSet(spec).contains(Version(running), prereleases=True)
    except (InvalidSpecifier, InvalidVersion) as exc:
        return f"invalid brainapi_version '{spec}': {exc}"
    return None if ok else f"requires BrainAPI {spec} but this is {running}"


def versions_equal(left: str, right: str) -> bool:
    if left == right:
        return True
    try:
        return Version(left) == Version(right)
    except InvalidVersion:
        return False
