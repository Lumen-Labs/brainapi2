from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import jsonschema
import psycopg2
from brain_archive import ArchiveError, Repository

from src.config import config
from src.core.backups.backup_creator import require_supported_profile
from src.core.backups.embeddings import match_embeddings
from src.core.backups.errors import BackupError
from src.core.backups.jobs import RunningJob, is_active, job_folder, run_job
from src.core.backups.locks import hold_brain_lock

logger = logging.getLogger(__name__)

UPLOAD_NAME = "upload.brain"
MAX_MEMBER_BYTES = 256 * 1024 * 1024
MAX_UNPACKED_BYTES = 2**40


def _lifecycle() -> Any:
    from src.core.instances import cache_adapter, data_adapter, graph_adapter, vector_store_adapter
    from src.services.brain_lifecycle import BrainLifecycleService

    return BrainLifecycleService(
        data_client=data_adapter.data,
        graph_client=graph_adapter.graph,
        vector_client=vector_store_adapter.vector_store,
        cache_client=cache_adapter.cache,
    )


def require_free_name(brain_id: str) -> None:
    from src.core.instances import data_adapter
    from src.lib.postgresql._naming import brain_db_name
    from src.lib.postgresql.backup_database import database_exists, database_has_rows
    from src.lib.postgresql.backup_reader import connect_brain

    name = brain_db_name(brain_id)
    plain = name.removeprefix("brain_")
    taken = any(data_adapter.get_brain(name_key=key) for key in {brain_id, plain}) or any(
        brain_db_name(brain.name_key) == name and brain.name_key != plain
        for brain in data_adapter.get_brains_list()
    )
    if not taken and database_exists(brain_id):
        connection = connect_brain(brain_id)
        try:
            taken = database_has_rows(connection)
        finally:
            connection.close()
    if taken:
        raise name_taken()


def name_taken() -> BackupError:
    return BackupError(
        "BRAIN_ALREADY_EXISTS",
        "A brain with this name already exists or its storage still holds data.",
        "Import under another name, or delete the existing brain first. Names that "
        "differ only in upper and lower case count as the same name.",
    )


def open_archive(repository: Repository, upload: Path) -> tuple[str, dict]:
    from src.core.saving.node_policy import validate_node_policy, validate_optional_pipeline_mode
    from src.lib.postgresql.backup_reader import STREAM_KINDS

    try:
        snapshot_id = repository.unpack(upload, MAX_UNPACKED_BYTES, MAX_MEMBER_BYTES)
        manifest = repository.manifest(snapshot_id)
        if manifest["kind"] != "brain":
            raise ArchiveError("the archive holds a set of brains, not one brain")
        repository.verify(snapshot_id)
    except (ArchiveError, jsonschema.ValidationError, KeyError, ValueError, EOFError) as error:
        logger.info("backup_archive_rejected reason=%s", error)
        raise BackupError(
            "ARCHIVE_INVALID",
            "The file is not a complete, undamaged brain archive.",
            "Download the export again and compare its size and SHA-256.",
            status_code=422,
            details={"reason": getattr(error, "message", None) or str(error)},
        ) from error
    unknown = [
        item["name"]
        for item in manifest["streams"]
        if STREAM_KINDS.get(item["name"]) != item["kind"]
    ]
    if manifest["source"].get("system") != "brainapi" or unknown:
        raise BackupError(
            "ARCHIVE_UNSUPPORTED",
            "This archive was not made by a BrainAPI version this server understands.",
            "Update this server, or export the brain again.",
            status_code=422,
            details={"unknown_streams": unknown},
        )
    settings = manifest["brain"].get("settings") or {}
    try:
        return snapshot_id, {
            "ingest_node_policy": validate_node_policy(settings.get("ingest_node_policy")),
            "ingest_pipeline_mode": validate_optional_pipeline_mode(
                settings.get("ingest_pipeline_mode")
            ),
            "enabled_plugins": [str(name) for name in settings.get("enabled_plugins") or []],
        }
    except ValueError as error:
        raise BackupError(
            "ARCHIVE_UNSUPPORTED",
            "The archive uses brain settings this server does not know.",
            "Update this server, then retry.",
            status_code=422,
            details={"reason": str(error)},
        ) from error


def discard_import(pending: Any) -> None:
    from src.lib.postgresql.backup_database import drop_database, finish_import

    _lifecycle().delete_unlocked(pending.brain_id)
    if not pending.created or not drop_database(pending.brain_id):
        finish_import(pending.brain_id)


def remove_abandoned_imports(held: str | None = None) -> None:
    from src.core.instances import cache_adapter
    from src.lib.postgresql.backup_database import pending_imports

    for pending in pending_imports():
        if is_active(pending.job_id):
            continue
        try:
            if pending.brain_id == held:
                discard_import(pending)
            else:
                with hold_brain_lock(cache_adapter.cache.client, pending.brain_id):
                    if not is_active(pending.job_id):
                        discard_import(pending)
            logger.info("backup_abandoned_import_removed brain_id=%s", pending.brain_id)
        except BackupError as error:
            logger.info(
                "backup_abandoned_import_kept brain_id=%s code=%s", pending.brain_id, error.code
            )


def _load(repository: Repository, snapshot_id: str, brain_id: str, job: RunningJob, check) -> None:
    from src.lib.postgresql.backup_reader import connect_brain, prepare_connection
    from src.lib.postgresql.backup_writer import LOAD_ORDER, PostgresLoader

    streams = {item["name"]: item for item in repository.manifest(snapshot_id)["streams"]}
    connection = connect_brain(brain_id)
    try:
        loader = PostgresLoader(connection)
        loader.prepare(brain_id, set(streams))
        prepare_connection(connection)
        for name in LOAD_ORDER:
            if name not in streams:
                continue
            check()
            job.update(stage=f"loading {name}")
            loader.load(name, job.count(name, repository.read(snapshot_id, name)))
            connection.commit()
    finally:
        connection.close()


def _compare(repository: Repository, snapshot_id: str, brain_id: str) -> None:
    from src.lib.postgresql.backup_reader import open_snapshot

    expected = {
        item["name"]: (item["count"], item["digest"])
        for item in repository.manifest(snapshot_id)["streams"]
    }
    with open_snapshot(brain_id) as snapshot:
        found = {}
        for name, (kind, rows) in snapshot.streams().items():
            digest = repository.digest(kind, rows())
            if digest["count"] or name in expected:
                found[name] = (digest["count"], digest["digest"])
        left_out = [item["name"] for item in snapshot.excluded if item["count"]]
    different = sorted(
        name for name in expected.keys() | found.keys() if expected.get(name) != found.get(name)
    )
    if different or left_out:
        raise BackupError(
            "IMPORT_VERIFICATION_FAILED",
            "The imported data does not match the archive, so it was removed.",
            "Make sure nothing writes to this brain during the import, then retry.",
            details={"streams": different, "tables": left_out},
        )


def _installed_plugins() -> set[str]:
    import os

    from src.services.plugin_enablement import installed_catalog

    default = Path(__file__).resolve().parents[3] / "plugins"
    return {item.name for item in installed_catalog(os.getenv("PLUGINS_DIR") or default)}


def _restore_plugins(brain_id: str, wanted: list[str]) -> list[str]:
    from src.core.instances import data_adapter

    if not wanted:
        return []
    installed = _installed_plugins()
    present = sorted(set(wanted) & installed)
    if present:
        data_adapter.set_brain_enabled_plugins(name_key=brain_id, plugins=present)
    return sorted(set(wanted) - installed)


def restore(
    repository: Repository,
    snapshot_id: str,
    settings: dict,
    brain_id: str,
    job: RunningJob,
    check,
) -> dict:
    from src.core.instances import graph_adapter
    from src.lib.postgresql.backup_database import begin_import, finish_import
    from src.lib.postgresql.backup_writer import build_vector_indexes
    from src.lib.postgresql.data import PostgreSQLDataClient
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    require_free_name(brain_id)
    pending = begin_import(brain_id, job.job["id"])
    try:
        PostgreSQLDataClient().create_brain(
            brain_id, settings["ingest_node_policy"], settings["ingest_pipeline_mode"]
        )
    except psycopg2.errors.UniqueViolation as error:
        finish_import(brain_id)
        raise name_taken() from error
    except BaseException:
        discard_import(pending)
        raise
    try:
        _load(repository, snapshot_id, brain_id, job, check)
        job.update(stage="comparing with the archive")
        _compare(repository, snapshot_id, brain_id)
        check()
        job.update(stage="building indexes")
        build_vector_indexes(brain_id)
        graph = NetworkXGraphClient()
        graph.rebuild_hub_bridge_index(brain_id)
        graph.rebuild_topic_index(brain_id)
        graph_adapter.graph._store.invalidate_brain(brain_id)
        missing_plugins = _restore_plugins(brain_id, settings["enabled_plugins"])
        check()
        finish_import(brain_id)
    except BaseException:
        try:
            discard_import(pending)
        except Exception:
            logger.exception("backup_import_cleanup_failed brain_id=%s", brain_id)
        raise
    return {"plugins_not_installed": missing_plugins}


def run_import(job_id: str) -> None:
    from src.core.instances import cache_adapter

    with run_job(job_id) as job:
        if job is None:
            return
        require_supported_profile()
        brain_id = job.job["brain_id"]
        upload = job_folder(job_id) / "work" / UPLOAD_NAME
        repository = Repository(job_folder(job_id) / "work" / "repository")
        with hold_brain_lock(cache_adapter.cache.client, brain_id) as check:
            remove_abandoned_imports(held=brain_id)
            require_free_name(brain_id)
            job.update(stage="checking the archive")
            snapshot_id, settings = open_archive(repository, upload)
            upload.unlink()
            source = repository.manifest(snapshot_id)
            loaded_id, embeddings = match_embeddings(
                repository, snapshot_id, reembed=bool(job.job["options"].get("reembed")), job=job
            )
            outcome = restore(repository, loaded_id, settings, brain_id, job, check)
        job.job["result"] = {
            "brain_id": brain_id,
            "snapshot": snapshot_id,
            "source_brain": source["brain"]["name"],
            "source_created_at": source["created_at"],
            "source_version": source["source"].get("version"),
            "records": {
                item["name"]: item["count"] for item in repository.manifest(loaded_id)["streams"]
            },
            "embeddings": embeddings,
            "excluded": source["excluded"],
            "search_enabled": bool(config.search_enabled),
            **outcome,
        }
