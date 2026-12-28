from __future__ import annotations

from importlib import import_module
from typing import Any, NamedTuple

from src.config import config
from src.core.backups.errors import BackupError

PROFILES = {
    ("postgresql", "networkx", "postgresql"): "src.lib.postgresql.backup_storage",
    ("mongo", "neo4j", "milvus"): "src.core.backups.heavy_storage",
}


class PendingImport(NamedTuple):
    brain_id: str
    job_id: str


class BrainExistsError(Exception):
    pass


def backup_storage() -> Any:
    module = PROFILES.get((config.data_db, config.graph_db, config.vector_db))
    if module is None:
        raise BackupError(
            "BACKUP_PROFILE_UNSUPPORTED",
            "Export and import do not work with this combination of databases.",
            "Use the light (PostgreSQL) or heavy (MongoDB, Neo4j and Milvus) profile.",
            status_code=501,
        )
    return import_module(module)
