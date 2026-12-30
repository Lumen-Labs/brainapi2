"""Short-lived merge copies using the archive worker and its verified imports."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from src.core.backups import jobs
from src.core.backups.errors import BackupError
from src.services.brain_lifecycle import BrainCleanupError, BrainLifecycleBusyError


def _key(transfer_id: str) -> str:
    # Validate even when called outside the HTTP route by the expiry sweep.
    jobs.job_folder(transfer_id)
    return f"mrg{transfer_id}"


def _upload(transfer_id: str) -> Path:
    return jobs.backups_dir() / "uploads" / f"{_key(transfer_id)}.part"


def _conflict() -> BackupError:
    return BackupError(
        "MERGE_TRANSFER_CONFLICT", "The transfer identity has changed.",
        "Prepare a new merge review.",
    )


def _existing(transfer_id: str, kind: str) -> dict | None:
    try:
        job = jobs.read_job(transfer_id)
    except BackupError as error:
        if error.code == "BACKUP_JOB_NOT_FOUND":
            return None
        raise
    if job["kind"] != kind or job["options"].get("merge_transfer") != transfer_id:
        raise _conflict()
    if kind == "import" and job["brain_id"] != _key(transfer_id):
        raise _conflict()
    return job


def is_temporary_copy(brain) -> bool:
    """Keep merge copies out of off-site backups and ordinary brain listings."""
    if not re.fullmatch(r"mrg[0-9a-f]{32}", brain.name_key):
        return False
    try:
        job = _existing(brain.name_key[3:], "import")
    except BackupError:
        return False
    if not job or job.get("merge_released"):
        return False
    owner = job.get("merge_brain_id")
    return str(brain.id) == owner if owner else job["status"] in jobs.ACTIVE


def export_source(transfer_id: str, brain_id: str) -> dict:
    from src.services.api.controllers import backups

    brain_id = backups.checked_brain_id(brain_id)
    job = _existing(transfer_id, "export")
    if job:
        if job["brain_id"] != brain_id or job.get("merge_released"):
            raise _conflict()
        return backups.public_job(job)
    backups.require_backup_support()
    job = jobs.create_job("export", brain_id, merge_transfer=transfer_id)
    backups.dispatch("export", transfer_id)
    return backups.public_job(job)


def open_upload(transfer_id: str, size: int) -> dict:
    from src.services.api.controllers import backups

    if _existing(transfer_id, "import"):
        raise _conflict()
    backups.require_backup_support()
    backups.require_upload_size(size)
    jobs.require_free_space(2 * size)
    path = _upload(transfer_id)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.touch(mode=0o600, exist_ok=True)
    return {"id": path.stem, "received": path.stat().st_size}


def import_copy(transfer_id: str, sha256: str) -> dict:
    from src.core.backups.backup_creator import file_digest
    from src.services.api.controllers import backups

    job = _existing(transfer_id, "import")
    if job:
        if job["options"].get("merge_digest") != sha256 or job.get("merge_released"):
            raise _conflict()
        return backups.public_job(job)
    upload = _upload(transfer_id)
    if not upload.is_file() or file_digest(upload) != sha256:
        raise BackupError(
            "IMPORT_VERIFICATION_FAILED",
            "The temporary copy did not match the source export.",
            "Prepare a new merge review.",
        )
    brain_id = backups.prepare_import(_key(transfer_id), upload.stat().st_size)
    return backups.start_import(
        brain_id, upload, reembed=False, skip_spreadsheets=False,
        merge_transfer=transfer_id, merge_digest=sha256,
    )


def _remove_brain(job: dict) -> None:
    from src.core.backups.importer import _lifecycle
    from src.core.backups.storage import backup_storage
    from src.core.instances import data_adapter

    lifecycle = _lifecycle()
    key = job["brain_id"]
    with lifecycle.lock_brains(key):
        brain = data_adapter.get_brain(name_key=key)
        if brain is not None:
            if not job.get("merge_brain_id") or str(brain.id) != job["merge_brain_id"]:
                raise _conflict()
            lifecycle.delete_unlocked(key)
        storage = backup_storage()
        if any(p.job_id == job["id"] and p.brain_id == key for p in storage.pending_imports()):
            storage.forget_import(key)


def release(transfer_id: str, kind: str) -> None:
    """Retire only our own transfer. Keep a tombstone until backup retention ends."""
    job = _existing(transfer_id, kind)
    if kind == "import":
        _upload(transfer_id).unlink(missing_ok=True)
    if not job or job.get("merge_released"):
        return
    folder = jobs.job_folder(transfer_id)
    if job["status"] == "queued":
        # Claim the same marker as run_job. A delayed worker must not be able
        # to create the temporary brain after the dashboard frees its slot.
        try:
            (folder / "claimed").touch(exist_ok=False)
        except FileExistsError:
            pass
        else:
            job["status"] = "interrupted"
    if job["status"] in jobs.ACTIVE:
        raise BackupError(
            "MERGE_TRANSFER_BUSY", "The copy is still being prepared.",
            "Retry cleanup when the transfer finishes.",
        )
    if kind == "import" and job.get("merge_brain_id"):
        try:
            _remove_brain(job)
        except (BrainCleanupError, BrainLifecycleBusyError) as error:
            raise BackupError(
                "MERGE_TRANSFER_BUSY", "The temporary copy cannot be cleared yet.",
                "Retry cleanup shortly.",
            ) from error
    (folder / "archive.brain").unlink(missing_ok=True)
    if (folder / "work").is_dir():
        shutil.rmtree(folder / "work")
    jobs.RunningJob(job).update(merge_released=True)
