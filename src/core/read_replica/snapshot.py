"""Export, import, and logical-replication helpers for per-brain databases."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.read_replica.revision import get_published_revision
from src.lib.postgresql._naming import brain_db_name

MANIFEST_NAME = "manifest.json"
DUMP_NAME = "brain.dump"


def _utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _pg_env() -> dict[str, str]:
    from src.config import config

    env = os.environ.copy()
    if config.postgresql.password:
        env["PGPASSWORD"] = str(config.postgresql.password)
    return env


def _pg_base_args() -> list[str]:
    from src.config import config

    config.postgresql.validate_credentials()
    return [
        "-h",
        str(config.postgresql.host),
        "-p",
        str(config.postgresql.port),
        "-U",
        str(config.postgresql.username),
    ]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"{name} is required for brain snapshot export/import")
    return found


def inspect_replica_identity(brain_id: str) -> dict[str, Any]:
    from src.lib.postgresql._provisioning import borrow, get_brain_pool

    pool = get_brain_pool(brain_id, write=True)
    tables: list[dict[str, Any]] = []
    with borrow(pool) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.relname,
                       c.relreplident,
                       EXISTS (
                           SELECT 1 FROM pg_index i
                           WHERE i.indrelid = c.oid AND i.indisprimary
                       ) AS has_pk
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public' AND c.relkind = 'r'
                ORDER BY c.relname
                """
            )
            for name, ident, has_pk in cur.fetchall():
                identity = {"d": "default", "n": "nothing", "f": "full", "i": "index"}.get(
                    ident, ident
                )
                compatible = bool(has_pk) or ident in {"f", "i"}
                tables.append(
                    {
                        "table": name,
                        "has_primary_key": bool(has_pk),
                        "replica_identity": identity,
                        "logical_replication_ready": compatible,
                    }
                )
    missing = [row["table"] for row in tables if not row["logical_replication_ready"]]
    return {
        "brain_id": brain_id,
        "database": brain_db_name(brain_id),
        "tables": tables,
        "logical_replication_ready": not missing,
        "tables_missing_identity": missing,
        "notes": [
            "Each brain is a separate Postgres database; CREATE DATABASE is not replicated.",
            "Create the empty brain database on the replica before starting a subscription.",
            "Logical replication is per database, so each brain needs its own publication.",
        ],
    }


def ensure_replica_identity(brain_id: str) -> dict[str, Any]:
    from psycopg2 import sql

    from src.lib.postgresql._provisioning import borrow, get_brain_pool

    report = inspect_replica_identity(brain_id)
    missing = report["tables_missing_identity"]
    if not missing:
        return report
    pool = get_brain_pool(brain_id, write=True)
    with borrow(pool) as conn:
        with conn.cursor() as cur:
            for table in missing:
                cur.execute(
                    sql.SQL("ALTER TABLE {} REPLICA IDENTITY FULL").format(
                        sql.Identifier(table)
                    )
                )
        conn.commit()
    return inspect_replica_identity(brain_id)


def publication_name(brain_id: str) -> str:
    raw = f"brainapi_{brain_db_name(brain_id)}"
    return raw[:63]


def create_publication(brain_id: str) -> dict[str, Any]:
    from psycopg2 import sql

    from src.lib.postgresql._provisioning import borrow, get_brain_pool

    ensure_replica_identity(brain_id)
    name = publication_name(brain_id)
    pool = get_brain_pool(brain_id, write=True)
    with borrow(pool) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_publication WHERE pubname = %s", (name,))
            if cur.fetchone() is None:
                cur.execute(
                    sql.SQL("CREATE PUBLICATION {} FOR ALL TABLES").format(
                        sql.Identifier(name)
                    )
                )
        conn.commit()
    report = inspect_replica_identity(brain_id)
    report["publication"] = name
    return report


def export_brain_snapshot(brain_id: str, destination: str | Path) -> dict[str, Any]:
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    dump_path = dest / DUMP_NAME
    pg_dump = _require_tool("pg_dump")
    dbname = brain_db_name(brain_id)
    revision = get_published_revision(brain_id)
    cmd = [
        pg_dump,
        *_pg_base_args(),
        "-d",
        dbname,
        "-Fc",
        "--no-owner",
        "--no-acl",
        "-f",
        str(dump_path),
    ]
    subprocess.run(cmd, check=True, env=_pg_env())
    identity = inspect_replica_identity(brain_id)
    manifest = {
        "brain_id": brain_id,
        "database": dbname,
        "published_revision": revision,
        "created_at": _utcnow(),
        "format": "pg_dump_custom",
        "dump_file": DUMP_NAME,
        "sha256": _sha256_file(dump_path),
        "logical_replication_ready": identity["logical_replication_ready"],
        "tables_missing_identity": identity["tables_missing_identity"],
    }
    (dest / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _verified_dump(directory: Path, manifest: dict[str, Any]) -> tuple[Path, str]:
    dump_path = directory / str(manifest.get("dump_file") or DUMP_NAME)
    if not dump_path.is_file():
        raise FileNotFoundError(f"snapshot dump not found: {dump_path}")
    expected = str(manifest.get("sha256") or "")
    actual = _sha256_file(dump_path)
    if expected and actual != expected:
        raise ValueError("snapshot dump checksum does not match manifest")
    return dump_path, actual


def load_snapshot_manifest(source: str | Path) -> dict[str, Any]:
    path = Path(source)
    manifest_path = path / MANIFEST_NAME if path.is_dir() else path
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload.get("brain_id"):
        raise ValueError("snapshot manifest is missing brain_id")
    return payload


def import_brain_snapshot(
    source: str | Path,
    *,
    brain_id: str | None = None,
    drop_existing: bool = False,
) -> dict[str, Any]:
    from src.core.read_replica.mode import is_read_only_replica
    from src.lib.postgresql._provisioning import (
        drop_brain_database,
        ensure_database_exists,
    )

    if is_read_only_replica() and drop_existing:
        raise RuntimeError("READ_ONLY_REPLICA hosts cannot drop brain databases")
    src = Path(source)
    directory = src if src.is_dir() else src.parent
    manifest = load_snapshot_manifest(directory)
    target_brain = brain_id or str(manifest["brain_id"])
    dump_path, actual = _verified_dump(directory, manifest)
    dbname = brain_db_name(target_brain)
    if drop_existing:
        drop_brain_database(target_brain)
    ensure_database_exists(dbname, admin=True)
    pg_restore = _require_tool("pg_restore")
    cmd = [
        pg_restore,
        *_pg_base_args(),
        "-d",
        dbname,
        "--no-owner",
        "--no-acl",
        "--exit-on-error",
        str(dump_path),
    ]
    subprocess.run(cmd, check=True, env=_pg_env())
    return {
        "brain_id": target_brain,
        "database": dbname,
        "published_revision": get_published_revision(target_brain),
        "imported_revision": manifest.get("published_revision"),
        "sha256": actual,
    }
