from __future__ import annotations

import hashlib
import logging
import os
import platform
import shutil
import site
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Iterable, Optional

from src.core.plugins.errors import PluginDependencyError
from src.core.plugins.manifest import PluginManifest

logger = logging.getLogger("brainapi.plugins")

DEPS_DIRNAME = ".deps"
COMPLETE_MARKER = ".complete"
STALE_TEMP_SECONDS = 3600


def dependency_key(pip_dependencies: Iterable[str]) -> str:
    interpreter = f"{sys.implementation.cache_tag}-{sys.platform}-{platform.machine()}"
    packages = sorted(str(dep).strip() for dep in pip_dependencies if str(dep).strip())
    payload = "\n".join([interpreter, *packages])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def is_deps_path(path_entry: str) -> bool:
    try:
        return DEPS_DIRNAME in Path(path_entry).parts
    except (TypeError, ValueError):
        return False


class PluginDependencyCache:
    def __init__(self, plugins_dir: Path):
        self.plugins_dir = plugins_dir
        self.root = plugins_dir / DEPS_DIRNAME

    def path_for(self, manifest: PluginManifest) -> Optional[Path]:
        if not manifest.pip_dependencies:
            return None
        return self.root / dependency_key(manifest.pip_dependencies)

    def is_ready(self, manifest: PluginManifest) -> bool:
        target = self.path_for(manifest)
        return target is None or (target / COMPLETE_MARKER).exists()

    def ensure(self, manifest: PluginManifest) -> Optional[Path]:
        target = self.path_for(manifest)
        if target is None:
            return None
        if (target / COMPLETE_MARKER).exists():
            return target

        logger.info(
            "Installing pip dependencies for plugin '%s': %s",
            manifest.name,
            manifest.pip_dependencies,
        )
        self.root.mkdir(parents=True, exist_ok=True)
        staging = self.root / f".tmp-{target.name}-{uuid.uuid4().hex[:8]}"
        staging.mkdir()
        try:
            subprocess.run(
                self._build_install_cmd(staging, manifest.pip_dependencies),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as exc:
            shutil.rmtree(staging, ignore_errors=True)
            detail = exc.stderr.decode(errors="replace").strip() if exc.stderr else str(exc)
            logger.error("Failed to install dependencies for plugin '%s': %s", manifest.name, detail)
            raise PluginDependencyError(
                f"Failed to install dependencies for plugin '{manifest.name}': {detail}"
            ) from exc
        except OSError as exc:
            shutil.rmtree(staging, ignore_errors=True)
            logger.error("Failed to install dependencies for plugin '%s': %s", manifest.name, exc)
            raise PluginDependencyError(
                f"Failed to install dependencies for plugin '{manifest.name}': {exc}"
            ) from exc

        (staging / COMPLETE_MARKER).write_text(
            "\n".join(sorted(manifest.pip_dependencies)) + "\n",
            encoding="utf-8",
        )
        if target.exists() and not (target / COMPLETE_MARKER).exists():
            shutil.rmtree(target, ignore_errors=True)
        try:
            os.replace(staging, target)
        except OSError as exc:
            shutil.rmtree(staging, ignore_errors=True)
            if not (target / COMPLETE_MARKER).exists():
                raise PluginDependencyError(
                    f"Failed to store dependencies for plugin '{manifest.name}': {exc}"
                ) from exc
        return target

    @staticmethod
    def activate(path: Optional[Path]) -> None:
        if path is None:
            return
        entry = str(path)
        if entry in sys.path:
            return
        site.addsitedir(entry)
        if entry not in sys.path:
            sys.path.append(entry)

    def prune(self, manifests: Iterable[PluginManifest]) -> list[str]:
        if not self.root.is_dir():
            return []
        keep = {
            dependency_key(manifest.pip_dependencies)
            for manifest in manifests
            if manifest.pip_dependencies
        }
        pruned: list[str] = []
        now = time.time()
        for child in self.root.iterdir():
            if not child.is_dir():
                continue
            if child.name.startswith(".tmp-"):
                try:
                    stale = now - child.stat().st_mtime > STALE_TEMP_SECONDS
                except OSError:
                    continue
                if not stale:
                    continue
            elif child.name in keep:
                continue
            shutil.rmtree(child, ignore_errors=True)
            pruned.append(child.name)
        if pruned:
            logger.info("Pruned unused plugin dependency sets: %s", ", ".join(sorted(pruned)))
        return pruned

    @staticmethod
    def _build_install_cmd(target: Path, packages: list[str]) -> list[str]:
        if shutil.which("uv"):
            return [
                "uv",
                "pip",
                "install",
                "--quiet",
                "--python",
                sys.executable,
                "--target",
                str(target),
                *packages,
            ]
        return [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--target",
            str(target),
            *packages,
        ]
