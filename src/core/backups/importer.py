from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from brain_archive import Repository

from src.config import config
from src.core.backups import archive_check
from src.core.backups.embeddings import match_embeddings
from src.core.backups.errors import BackupError
from src.core.backups.jobs import (
    RunningJob,
    import_memory_bytes,
    is_active,
    job_folder,
    max_import_bytes,
    require_disk_headroom,
    reserved_disk_bytes,
    run_job,
)
from src.core.backups.locks import hold_brain_lock
from src.core.backups.storage import BrainExistsError, backup_storage

logger = logging.getLogger(__name__)

UPLOAD_NAME = "upload.brain"
CHECK_TIMEOUT_SECONDS = 3600
CHECK_ENVIRONMENT = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
    "ARROW_DEFAULT_MEMORY_POOL": "system",
}
DISK_CHECK_SECONDS = 1.0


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
    if backup_storage().name_in_use(brain_id):
        raise name_taken()


def name_taken() -> BackupError:
    return BackupError(
        "BRAIN_ALREADY_EXISTS",
        "A brain with this name already exists or its storage still holds data.",
        "Import under another name, or delete the existing brain first. Names that "
        "differ only in upper and lower case count as the same name.",
    )


def archive_too_large() -> BackupError:
    return BackupError(
        "ARCHIVE_TOO_LARGE",
        "The archive holds more data than this server can import.",
        "Raise BACKUP_MAX_IMPORT_BYTES or BACKUP_IMPORT_MEMORY_BYTES on the server, then retry.",
        status_code=413,
        details={"limit_bytes": max_import_bytes(), "memory_bytes": import_memory_bytes()},
    )


def archive_invalid(reason: str) -> BackupError:
    logger.info("backup_archive_rejected reason=%s", reason)
    return BackupError(
        "ARCHIVE_INVALID",
        "The file is not a complete, undamaged brain archive.",
        "Download the export again and compare its size and SHA-256.",
        status_code=422,
        details={"reason": reason},
    )


def check_archive(repository: Repository, upload: Path) -> str:
    require_disk_headroom()
    limits = (import_memory_bytes(), max_import_bytes(), reserved_disk_bytes())
    command = [sys.executable, "-I", archive_check.__file__, repository.root, upload, *limits]
    try:
        done = subprocess.run(
            [str(part) for part in command],
            capture_output=True,
            text=True,
            timeout=CHECK_TIMEOUT_SECONDS,
            env={**os.environ, **CHECK_ENVIRONMENT},
        )
    except subprocess.TimeoutExpired as error:
        raise archive_too_large() from error
    if done.returncode == archive_check.DISK_FULL_EXIT:
        require_disk_headroom()
        raise archive_too_large()
    if done.returncode in (-signal.SIGABRT, -signal.SIGKILL):
        raise archive_too_large()
    if done.returncode == -signal.SIGSEGV:
        raise archive_invalid("unreadable segment")
    if done.returncode:
        raise RuntimeError(f"archive check failed ({done.returncode}): {done.stderr[-2000:]}")
    found = json.loads(done.stdout)
    if found.get("error") == "too_large":
        raise archive_too_large()
    if found.get("error"):
        raise archive_invalid(found["reason"])
    return found["snapshot"]


def open_archive(repository: Repository, upload: Path) -> tuple[str, dict]:
    from src.constants.conflicts import parse_conflict_detect_mode
    from src.lib.postgresql.backup_reader import STREAM_KINDS

    snapshot_id = check_archive(repository, upload)
    manifest = repository.manifest(snapshot_id)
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
            "conflict_detect": parse_conflict_detect_mode(settings.get("conflict_detect") or "off")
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
    _lifecycle().delete_unlocked(pending.brain_id)
    backup_storage().forget_import(pending.brain_id)


def remove_abandoned_imports(held: str | None = None) -> None:
    from src.core.instances import cache_adapter

    for pending in backup_storage().pending_imports():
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


def leave_out_unsupported(manifest: dict, skip_spreadsheets: bool) -> list[dict]:
    unsupported = backup_storage().UNSUPPORTED_STREAMS
    found = [
        {"name": item["name"], "count": item["count"]}
        for item in manifest["streams"]
        if item["name"] in unsupported and item["count"]
    ]
    if found and not skip_spreadsheets:
        raise BackupError(
            "SPREADSHEETS_UNSUPPORTED",
            "The archive holds spreadsheets, and this server cannot store them.",
            "Import into a server with the PostgreSQL (light) profile to keep them, or "
            "import again with skip_spreadsheets=true to leave them out.",
            status_code=422,
            details={item["name"]: item["count"] for item in found},
        )
    return found


def _guard_disk(records: Iterable[dict]) -> Iterator[dict]:
    checked = 0.0
    for record in records:
        if time.monotonic() - checked > DISK_CHECK_SECONDS:
            checked = time.monotonic()
            require_disk_headroom()
        yield record


def _load(repository: Repository, snapshot_id: str, brain_id: str, job: RunningJob, check) -> None:
    storage = backup_storage()
    streams = {
        item["name"]
        for item in repository.manifest(snapshot_id)["streams"]
        if item["name"] not in storage.UNSUPPORTED_STREAMS
    }
    with storage.open_loader(brain_id, streams) as loader:
        for name in storage.LOAD_ORDER:
            if name not in streams:
                continue
            check()
            job.update(stage=f"loading {name}")
            records = _guard_disk(repository.read(snapshot_id, name))
            loader.load(name, job.count(name, records))


def _compare(repository: Repository, snapshot_id: str, brain_id: str) -> None:
    storage = backup_storage()
    expected = {
        item["name"]: (item["count"], item["digest"])
        for item in repository.manifest(snapshot_id)["streams"]
        if item["count"] and item["name"] not in storage.UNSUPPORTED_STREAMS
    }
    with storage.open_snapshot(brain_id) as snapshot:
        found = {}
        for name, (kind, rows) in snapshot.streams().items():
            digest = repository.digest(kind, rows())
            if digest["count"]:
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


def restore(
    repository: Repository,
    snapshot_id: str,
    settings: dict,
    brain_id: str,
    job: RunningJob,
    check,
) -> None:
    from src.core.read_replica.revision import bump_published_revision
    from src.core.saving.conflicts import invalidate_brain_conflict_detect_cache

    storage = backup_storage()
    require_free_name(brain_id)
    pending = storage.begin_import(brain_id, job.job["id"])
    try:
        storage.create_brain(brain_id, settings)
    except BrainExistsError as error:
        storage.finish_import(brain_id)
        raise name_taken() from error
    except BaseException:
        discard_import(pending)
        raise
    try:
        if job.job["options"].get("merge_transfer"):
            from src.core.instances import data_adapter

            # A temporary name alone never authorizes deleting a brain. Keep
            # the registry identity while the import owns the lifecycle lock.
            created = data_adapter.get_brain(name_key=brain_id)
            job.update(merge_brain_id=str(created.id))
        _load(repository, snapshot_id, brain_id, job, check)
        job.update(stage="comparing with the archive")
        _compare(repository, snapshot_id, brain_id)
        check()
        job.update(stage="building indexes")
        storage.build_indexes(brain_id)
        check()
        bump_published_revision(brain_id)
        invalidate_brain_conflict_detect_cache(brain_id)
        storage.finish_import(brain_id)
    except BaseException:
        try:
            discard_import(pending)
        except Exception:
            logger.exception("backup_import_cleanup_failed brain_id=%s", brain_id)
        raise


def run_import(job_id: str) -> None:
    from src.core.instances import cache_adapter

    with run_job(job_id) as job:
        if job is None:
            return
        backup_storage()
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
            left_out = leave_out_unsupported(
                source, bool(job.job["options"].get("skip_spreadsheets"))
            )
            loaded_id, embeddings = match_embeddings(
                repository, snapshot_id, reembed=bool(job.job["options"].get("reembed")), job=job
            )
            restore(repository, loaded_id, settings, brain_id, job, check)
        job.job["result"] = {
            "brain_id": brain_id,
            "snapshot": snapshot_id,
            "source_brain": source["brain"]["name"],
            "source_created_at": source["created_at"],
            "source_version": source["source"].get("version"),
            "records": {
                item["name"]: item["count"]
                for item in repository.manifest(loaded_id)["streams"]
                if item["name"] not in backup_storage().UNSUPPORTED_STREAMS
            },
            "left_out": left_out,
            "embeddings": embeddings,
            "excluded": source["excluded"],
            "search_enabled": bool(config.search_enabled),
        }
