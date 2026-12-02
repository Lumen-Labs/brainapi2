#!/usr/bin/env python3
"""Offline-consistent BrainAPI profile backup, verification, and restore."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO


ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lib.cypher_safety import (
    InvalidCypherIdentifier,
    create_database_if_not_exists_query,
    require_database_name,
    show_database_status_query,
)

ARCHIVER_IMAGE = "alpine:3.21.3"
APP_SERVICES = (
    "nginx",
    "brainapi",
    "brainapi-mcp",
    "brainapi-worker",
    "brainapi-conflict-worker",
    "brainapi-beat",
)
PROFILE_VOLUMES = {
    "light": ("redis-data", "brainapi-plugins"),
    "heavy": (
        "redis-data",
        "milvus-data",
        "etcd-data",
        "minio-data",
        "brainapi-plugins",
    ),
}
PROFILE_ALL_VOLUMES = {
    "light": ("redis-data", "postgres-data", "brainapi-plugins"),
    "heavy": (
        "redis-data",
        "neo4j-data",
        "neo4j-logs",
        "neo4j-plugins",
        "etcd-data",
        "minio-data",
        "milvus-data",
        "mongo-data",
        "mongo-config",
        "brainapi-plugins",
    ),
}


def _safe_neo4j_database_name(name: str) -> str | None:
    try:
        return require_database_name(name)
    except InvalidCypherIdentifier:
        return None


RESTORE_ORDER = {
    "light": ("redis-data", "postgres", "brainapi-plugins", "stack"),
    "heavy": (
        "redis-data",
        "etcd-data",
        "minio-data",
        "milvus-data",
        "neo4j",
        "mongo",
        "brainapi-plugins",
        "stack",
    ),
}
DEFAULT_PROJECT_NAMES = {
    "light": "brainapi",
    "heavy": "brainapi-heavy",
}


def default_project_name(profile: str, override: str | None = None) -> str:
    if override:
        return override
    return DEFAULT_PROJECT_NAMES[profile]


def _load_env(path: Path) -> dict[str, str]:
    values = dict(os.environ)
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values.setdefault(key.strip(), value.strip().strip("'\""))
    return values


def profile_compose_file(profile: str) -> Path:
    return (DEPLOY / f"docker-compose.{profile}.yaml").resolve()


def parse_compose_config_files_label(raw: str) -> list[Path]:
    text = (raw or "").strip()
    if not text:
        return []
    if "," in text:
        tokens = text.split(",")
    elif ".yaml:" in text or ".yml:" in text:
        tokens = text.split(":")
    else:
        tokens = [text]
    files: list[Path] = []
    seen: set[Path] = set()
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        path = Path(token).expanduser()
        try:
            path = path.resolve()
        except OSError:
            path = Path(token)
        if path in seen:
            continue
        seen.add(path)
        files.append(path)
    return files


def inspect_running_compose_files(project: str) -> list[Path] | None:
    listed = subprocess.run(
        [
            "docker",
            "ps",
            "-aq",
            "--filter",
            f"label=com.docker.compose.project={project}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode != 0:
        return None
    container_ids = [
        line.strip() for line in listed.stdout.splitlines() if line.strip()
    ]
    if not container_ids:
        return None
    inspected = subprocess.run(
        [
            "docker",
            "inspect",
            container_ids[0],
            "--format",
            '{{index .Config.Labels "com.docker.compose.project.config_files"}}',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if inspected.returncode != 0:
        return None
    files = parse_compose_config_files_label(inspected.stdout)
    return files or None


def resolve_compose_overrides(
    profile: str,
    project: str,
    extra_files: list[Path],
    *,
    inspect_project: bool = True,
) -> list[Path]:
    profile_file = profile_compose_file(profile)
    requested = [path.resolve() for path in extra_files]
    running_files = inspect_running_compose_files(project) if inspect_project else None
    if running_files is None:
        return requested
    stack_files = list(running_files)
    extras = [path for path in stack_files if path != profile_file]
    if requested:
        missing = [path for path in extras if path not in set(requested)]
        if missing:
            listed = ", ".join(str(path) for path in extras) or "(none)"
            raise RuntimeError(
                "Compose files for the running stack differ from --compose-file. "
                f"Running stack overrides: {listed}. Pass the same --compose-file "
                "overrides used to start the stack, or omit --compose-file to "
                "detect them."
            )
        return requested
    return extras


def restart_stopped_services(stack: "Stack", services: list[str]) -> None:
    if not services:
        return
    result = stack.run(["start", *services], check=False, capture=True)
    if stack.dry_run:
        return
    if result.returncode != 0:
        detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()
        raise RuntimeError(
            f"Failed to restart services after backup ({result.returncode}): "
            f"{detail or ', '.join(services)}"
        )


class Stack:
    def __init__(
        self,
        profile: str,
        env_file: Path,
        project: str,
        dry_run: bool,
        compose_files: list[Path] | None = None,
    ):
        self.profile = profile
        self.env_file = env_file.resolve()
        self.project = project
        self.dry_run = dry_run
        self.compose_files = [profile_compose_file(profile)]
        self.compose_files.extend(path.resolve() for path in (compose_files or []))
        self.env = _load_env(self.env_file)
        self.env["BRAINAPI_ENV_FILE"] = str(self.env_file)
        self.base = [
            "docker",
            "compose",
            "--project-name",
            project,
            "--env-file",
            str(self.env_file),
        ]
        for compose_file in self.compose_files:
            self.base.extend(["-f", str(compose_file)])

    def run(
        self,
        args: list[str],
        *,
        stdout: BinaryIO | int | None = None,
        stdin: BinaryIO | int | None = None,
        capture: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        command = [*self.base, *args]
        if self.dry_run:
            print("+", shlex.join(command))
            return subprocess.CompletedProcess(command, 0, stdout="" if capture else None)
        return subprocess.run(
            command,
            env=self.env,
            stdin=stdin,
            stdout=subprocess.PIPE if capture else stdout,
            stderr=subprocess.PIPE if capture else None,
            text=capture,
            check=check,
        )

    def docker(
        self,
        args: list[str],
        *,
        stdout: BinaryIO | int | None = None,
        stdin: BinaryIO | int | None = None,
        capture: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        command = ["docker", *args]
        if self.dry_run:
            print("+", shlex.join(command))
            return subprocess.CompletedProcess(command, 0, stdout="" if capture else None)
        return subprocess.run(
            command,
            env=self.env,
            stdin=stdin,
            stdout=subprocess.PIPE if capture else stdout,
            stderr=subprocess.PIPE if capture else None,
            text=capture,
            check=check,
        )

    def volume_name(self, key: str) -> str:
        return f"{self.project}_{key}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_stream(stack: Stack, args: list[str], destination: Path) -> None:
    if stack.dry_run:
        stack.run(args)
        destination.touch()
        return
    try:
        with destination.open("wb") as output:
            stack.run(args, stdout=output)
        if destination.stat().st_size == 0:
            raise RuntimeError(f"Backup produced an empty file: {destination.name}")
    except Exception:
        destination.unlink(missing_ok=True)
        raise


def _dump_postgres_brain_databases(stack: Stack, destination: Path) -> None:
    script = r'''
set -eu
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
psql -U "$POSTGRES_USER" -d postgres -Atc \
  "SELECT datname FROM pg_database WHERE datistemplate = false AND left(datname, 6) = 'brain_' ORDER BY datname" |
while IFS= read -r database; do
  test -n "$database" || continue
  pg_dump -U "$POSTGRES_USER" -d "$database" --format=custom --file="$tmp/$database.dump"
done
tar -C "$tmp" -czf - .
'''.strip()
    _write_stream(
        stack,
        ["exec", "-T", "postgres", "sh", "-c", script],
        destination,
    )


def _restore_postgres_brain_databases(
    stack: Stack, archive: Path, pg_user: str
) -> None:
    with tempfile.TemporaryDirectory(prefix="brainapi-postgres-restore-") as tmp:
        tmp_path = Path(tmp)
        if not stack.dry_run:
            subprocess.run(
                ["tar", "-C", str(tmp_path), "-xzf", str(archive)], check=True
            )
        dumps = sorted(tmp_path.glob("brain_*.dump"))
        if stack.dry_run:
            dumps = [tmp_path / "brain_example.dump"]
        for dump in dumps:
            database = dump.stem
            if not database.replace("_", "").isalnum() or not database.startswith(
                "brain_"
            ):
                raise RuntimeError(f"Invalid PostgreSQL brain dump name: {dump.name}")
            stack.run(
                ["exec", "-T", "postgres", "createdb", "-U", pg_user, database],
                check=False,
            )
            if stack.dry_run:
                stack.run(
                    [
                        "exec",
                        "-T",
                        "postgres",
                        "pg_restore",
                        "-U",
                        pg_user,
                        "-d",
                        database,
                        "--clean",
                        "--if-exists",
                    ]
                )
            else:
                with dump.open("rb") as source:
                    stack.run(
                        [
                            "exec",
                            "-T",
                            "postgres",
                            "pg_restore",
                            "-U",
                            pg_user,
                            "-d",
                            database,
                            "--clean",
                            "--if-exists",
                        ],
                        stdin=source,
                    )


def _neo4j_user_databases(stack: Stack) -> list[str]:
    if stack.dry_run:
        return ["neo4j"]
    result = stack.docker(
        [
            "run",
            "--rm",
            "--user",
            "0",
            "-v",
            f"{stack.volume_name('neo4j-data')}:/data:ro",
            ARCHIVER_IMAGE,
            "sh",
            "-c",
            "find /data/databases -mindepth 1 -maxdepth 1 -type d | sed 's|.*/||'",
        ],
        capture=True,
        check=False,
    )
    output = ((result.stdout or "") + (result.stderr or "")).strip()
    if result.returncode != 0:
        raise RuntimeError(
            f"failed to list Neo4j databases ({result.returncode}): {output or 'no output'}"
        )
    names = []
    for raw in (result.stdout or "").split():
        name = raw.strip()
        safe = _safe_neo4j_database_name(name)
        if safe is None:
            continue
        names.append(safe)
    if "neo4j" not in names:
        names.append("neo4j")
    return sorted(set(names))


def _ensure_neo4j_database(stack: Stack, database: str) -> None:
    if database == "neo4j" or stack.dry_run:
        return
    user = stack.env.get("NEO4J_USERNAME", "neo4j")
    password = stack.env.get("NEO4J_PASSWORD", "")
    stack.run(
        [
            "exec",
            "-T",
            "neo4j",
            "cypher-shell",
            "-u",
            user,
            "-p",
            password,
            "-d",
            "system",
            create_database_if_not_exists_query(database),
        ]
    )
    for _ in range(30):
        status = stack.run(
            [
                "exec",
                "-T",
                "neo4j",
                "cypher-shell",
                "-u",
                user,
                "-p",
                password,
                "-d",
                "system",
                show_database_status_query(database),
            ],
            capture=True,
            check=False,
        )
        if "online" in (status.stdout or "").lower():
            return
        time.sleep(0.2)
    raise RuntimeError(f"Neo4j database {database} did not come online")


def _chown_neo4j_data(stack: Stack) -> None:
    stack.docker(
        [
            "run",
            "--rm",
            "--user",
            "0",
            "-v",
            f"{stack.volume_name('neo4j-data')}:/data",
            ARCHIVER_IMAGE,
            "chown",
            "-R",
            "7474:7474",
            "/data",
        ]
    )


def _neo4j_admin(stack: Stack, volume: str, args: list[str]) -> None:
    result = stack.run(
        [
            "run",
            "--rm",
            "--no-deps",
            "--user",
            "0",
            "--entrypoint",
            "neo4j-admin",
            "-v",
            volume,
            "neo4j",
            *args,
        ],
        capture=True,
        check=False,
    )
    output = ((result.stdout or "") + (result.stderr or "")).strip()
    if output:
        print(output, file=sys.stderr)
    if stack.dry_run:
        return
    if result.returncode != 0:
        raise RuntimeError(
            f"neo4j-admin {' '.join(args)} failed ({result.returncode}): {output or 'no output'}"
        )


def _archive_volume(stack: Stack, key: str, destination: Path) -> None:
    if stack.dry_run:
        stack.docker(["run", "--rm", "-v", f"{stack.volume_name(key)}:/source:ro", ARCHIVER_IMAGE, "tar", "-C", "/source", "-czf", "-", "."])
        destination.touch()
        return
    try:
        with destination.open("wb") as output:
            stack.docker(
                [
                    "run",
                    "--rm",
                    "-v",
                    f"{stack.volume_name(key)}:/source:ro",
                    ARCHIVER_IMAGE,
                    "tar",
                    "-C",
                    "/source",
                    "-czf",
                    "-",
                    ".",
                ],
                stdout=output,
            )
        if destination.stat().st_size == 0:
            raise RuntimeError(f"Backup produced an empty file: {destination.name}")
    except Exception:
        destination.unlink(missing_ok=True)
        raise


def _restore_volume(stack: Stack, key: str, archive: Path) -> None:
    if stack.dry_run:
        stack.docker(["run", "--rm", "-i", "-v", f"{stack.volume_name(key)}:/target", ARCHIVER_IMAGE, "tar", "-C", "/target", "-xzf", "-"])
        return
    with archive.open("rb") as source:
        stack.docker(
            [
                "run",
                "--rm",
                "-i",
                "-v",
                f"{stack.volume_name(key)}:/target",
                ARCHIVER_IMAGE,
                "tar",
                "-C",
                "/target",
                "-xzf",
                "-",
            ],
            stdin=source,
        )


def _running_services(stack: Stack) -> list[str]:
    result = stack.run(
        ["ps", "--services", "--filter", "status=running"], capture=True
    )
    return [line for line in (result.stdout or "").splitlines() if line]


def _current_image(stack: Stack) -> str:
    result = stack.run(["config", "--format", "json"], capture=True)
    if stack.dry_run:
        return stack.env.get("BRAINAPI_IMAGE", "dry-run")
    config = json.loads(result.stdout)
    return str(config["services"]["brainapi"]["image"])


def _manifest(backup_dir: Path) -> dict:
    return json.loads((backup_dir / "manifest.json").read_text(encoding="utf-8"))


def verify_backup(backup_dir: Path, expected_profile: str | None = None) -> dict:
    manifest = _manifest(backup_dir)
    if manifest.get("format_version") != 1:
        raise RuntimeError("Unsupported backup manifest format")
    if expected_profile and manifest.get("profile") != expected_profile:
        raise RuntimeError("Backup profile does not match the requested profile")
    for name, expected in manifest.get("checksums", {}).items():
        path = backup_dir / name
        if not path.is_file():
            raise RuntimeError(f"Missing backup artifact: {name}")
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch: {name}")
    return manifest


def _compose_app_services(stack: Stack) -> list[str]:
    result = stack.run(["config", "--format", "json"], capture=True)
    if stack.dry_run:
        return list(APP_SERVICES)
    services = json.loads(result.stdout or "{}").get("services", {})
    return [name for name in APP_SERVICES if name in services]


def backup(stack: Stack, backup_root: Path) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_root = backup_root.expanduser().resolve()
    backup_root.mkdir(parents=True, mode=0o700, exist_ok=True)
    backup_root.chmod(stat.S_IRWXU)
    destination = backup_root / f"{stack.profile}-{timestamp}"
    destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    destination.chmod(stat.S_IRWXU)
    running = _running_services(stack)

    try:
        app_services = _compose_app_services(stack)
        if app_services:
            stack.run(["stop", *app_services])
        if stack.profile == "light":
            pg_user = stack.env.get("POSTGRES_USERNAME", "brainapi")
            pg_db = stack.env.get("POSTGRES_SYSTEM_DATABASE", "brainapi")
            _write_stream(
                stack,
                ["exec", "-T", "postgres", "pg_dump", "-U", pg_user, "-d", pg_db, "--format=custom"],
                destination / "postgres.dump",
            )
            _dump_postgres_brain_databases(
                stack, destination / "postgres-brains.tar.gz"
            )
            stack.run(["exec", "-T", "redis", "sh", "-c", 'redis-cli -a "$REDIS_PASSWORD" SAVE'])
            stack.run(["stop", "redis", "postgres"])
        else:
            mongo_user = stack.env.get("MONGO_USERNAME", "brainapi")
            _write_stream(
                stack,
                ["exec", "-T", "mongo", "sh", "-c", f'mongodump --archive --gzip --username {shlex.quote(mongo_user)} --password "$MONGO_INITDB_ROOT_PASSWORD" --authenticationDatabase admin'],
                destination / "mongo.archive.gz",
            )
            stack.run(["exec", "-T", "redis", "sh", "-c", 'redis-cli -a "$REDIS_PASSWORD" SAVE'])
            stack.run(["stop", "neo4j", "mongo", "milvus", "etcd", "minio", "redis"])
            neo_dir = destination / "neo4j"
            neo_dir.mkdir(mode=0o777)
            for database in _neo4j_user_databases(stack):
                _neo4j_admin(
                    stack,
                    f"{neo_dir}:/backup",
                    [
                        "database",
                        "dump",
                        database,
                        "--to-path=/backup",
                        "--overwrite-destination=true",
                    ],
                )
            if not stack.dry_run:
                subprocess.run(["tar", "-C", str(neo_dir), "-czf", str(destination / "neo4j.dumps.tar.gz"), "."], check=True)
                for child in neo_dir.iterdir():
                    child.unlink()
                neo_dir.rmdir()

        for volume in PROFILE_VOLUMES[stack.profile]:
            _archive_volume(stack, volume, destination / f"{volume}.tar.gz")

        artifacts = sorted(path for path in destination.iterdir() if path.is_file())
        manifest = {
            "format_version": 1,
            "profile": stack.profile,
            "brainapi_image": _current_image(stack),
            "brainapi_version": _current_image(stack).rsplit(":", 1)[-1],
            "timestamp": timestamp,
            "services": (
                ["postgres", "redis", "brainapi-plugins"]
                if stack.profile == "light"
                else ["neo4j", "mongo", "redis", "milvus", "etcd", "minio", "brainapi-plugins"]
            ),
            "restore_order": list(RESTORE_ORDER[stack.profile]),
            "checksums": {path.name: _sha256(path) for path in artifacts},
        }
        (destination / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        verify_backup(destination, stack.profile)
        return destination
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    finally:
        restart_stopped_services(stack, running)


def _assert_empty_stopped(stack: Stack) -> None:
    running = _running_services(stack)
    if running:
        raise RuntimeError("Restore target must be stopped; running: " + ", ".join(running))
    for key in PROFILE_ALL_VOLUMES[stack.profile]:
        volume = stack.volume_name(key)
        exists = stack.docker(["volume", "inspect", volume], check=False).returncode == 0
        if not exists or stack.dry_run:
            continue
        result = stack.docker(
            ["run", "--rm", "-v", f"{volume}:/source:ro", ARCHIVER_IMAGE, "sh", "-c", "test -z \"$(find /source -mindepth 1 -maxdepth 1 -print -quit)\""],
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Restore target volume is not empty: {volume}")


def restore(stack: Stack, backup_dir: Path) -> None:
    manifest = verify_backup(backup_dir, stack.profile)
    if manifest["brainapi_image"] != _current_image(stack):
        raise RuntimeError("Backup image does not match BRAINAPI_IMAGE")
    _assert_empty_stopped(stack)
    stack.run(["up", "--no-start"])

    for key in PROFILE_VOLUMES[stack.profile]:
        _restore_volume(stack, key, backup_dir / f"{key}.tar.gz")

    if stack.profile == "light":
        stack.run(["up", "-d", "--wait", "postgres"])
        pg_user = stack.env.get("POSTGRES_USERNAME", "brainapi")
        pg_db = stack.env.get("POSTGRES_SYSTEM_DATABASE", "brainapi")
        if stack.dry_run:
            stack.run(["exec", "-T", "postgres", "pg_restore", "-U", pg_user, "-d", pg_db, "--clean", "--if-exists"])
        else:
            with (backup_dir / "postgres.dump").open("rb") as source:
                stack.run(["exec", "-T", "postgres", "pg_restore", "-U", pg_user, "-d", pg_db, "--clean", "--if-exists"], stdin=source)
        _restore_postgres_brain_databases(
            stack, backup_dir / "postgres-brains.tar.gz", pg_user
        )
    else:
        stack.run(["up", "-d", "--wait", "neo4j"])
        with tempfile.TemporaryDirectory(prefix="brainapi-neo4j-restore-") as tmp:
            tmp_path = Path(tmp)
            if not stack.dry_run:
                subprocess.run(["tar", "-C", str(tmp_path), "-xzf", str(backup_dir / "neo4j.dumps.tar.gz")], check=True)
            databases = [
                name
                for path in sorted(tmp_path.glob("*.dump"))
                if (name := _safe_neo4j_database_name(path.stem)) is not None
            ]
            if stack.dry_run:
                databases = ["neo4j"]
            for database in databases:
                _ensure_neo4j_database(stack, database)
            stack.run(["stop", "neo4j"])
            for database in databases:
                _neo4j_admin(
                    stack,
                    f"{tmp_path}:/backup:ro",
                    [
                        "database",
                        "load",
                        database,
                        "--from-path=/backup",
                        "--overwrite-destination=true",
                    ],
                )
        _chown_neo4j_data(stack)
        stack.run(["up", "-d", "--wait", "mongo"])
        mongo_user = stack.env.get("MONGO_USERNAME", "brainapi")
        if stack.dry_run:
            stack.run(["exec", "-T", "mongo", "sh", "-c", f'mongorestore --archive --gzip --drop --username {shlex.quote(mongo_user)} --password "$MONGO_INITDB_ROOT_PASSWORD" --authenticationDatabase admin'])
        else:
            with (backup_dir / "mongo.archive.gz").open("rb") as source:
                stack.run(["exec", "-T", "mongo", "sh", "-c", f'mongorestore --archive --gzip --drop --username {shlex.quote(mongo_user)} --password "$MONGO_INITDB_ROOT_PASSWORD" --authenticationDatabase admin'], stdin=source)

    stack.run(["up", "-d", "--wait"])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("backup", "verify", "restore"))
    parser.add_argument("--profile", choices=("light", "heavy"), required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument(
        "--project-name",
        default=None,
        help=(
            "Compose project name. Defaults to brainapi (light) or "
            "brainapi-heavy (heavy), matching the compose `name:` field."
        ),
    )
    parser.add_argument("--backup-dir", type=Path, default=Path(os.getenv("BACKUP_DIR", "/srv/brainapi/backups")))
    parser.add_argument("--archive", type=Path, help="Backup directory for verify/restore")
    parser.add_argument(
        "--compose-file",
        action="append",
        default=[],
        type=Path,
        help=(
            "Additional Compose override file; may be repeated. "
            "If omitted, backup inspects the running stack and uses the same "
            "files. A mismatch with the running stack is an error."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "verify":
            if not args.archive:
                raise RuntimeError("--archive is required for verify")
            verify_backup(args.archive.resolve(), args.profile)
            print(f"Verified {args.archive}")
            return 0
        project = default_project_name(args.profile, args.project_name)
        stack = Stack(
            args.profile,
            args.env_file,
            project,
            args.dry_run,
            resolve_compose_overrides(args.profile, project, args.compose_file),
        )
        if args.command == "backup":
            destination = backup(stack, args.backup_dir)
            print(destination)
        else:
            if not args.archive:
                raise RuntimeError("--archive is required for restore")
            restore(stack, args.archive.resolve())
            print(f"Restored {args.archive}")
        return 0
    except (KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"backup_restore: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
