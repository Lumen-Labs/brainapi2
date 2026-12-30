from __future__ import annotations

import fcntl
import re
import shutil
import uuid
from pathlib import Path
from typing import AsyncIterator

from src.core.backups import jobs
from src.core.backups.errors import BackupError
from src.services.brain_lifecycle import InvalidBrainIdError, validate_brain_id
from src.services.data.main import data_adapter

SPACE_CHECK_BYTES = 64 * 1024 * 1024
PUBLIC_FIELDS = (
    "id",
    "kind",
    "brain_id",
    "status",
    "stage",
    "progress",
    "created_at",
    "updated_at",
    "error",
    "result",
)


def require_backup_support() -> None:
    from src.core.backups.storage import backup_storage

    backup_storage()


def checked_brain_id(brain_id: str) -> str:
    try:
        return validate_brain_id(brain_id)
    except InvalidBrainIdError as error:
        raise BackupError(
            "BRAIN_ID_INVALID",
            str(error),
            "Use an alphanumeric brain ID that starts with a letter.",
            status_code=400,
        ) from error


def dispatch(kind: str, job_id: str) -> None:
    from src.workers.tasks.backups import (
        back_up_offsite,
        export_brain,
        import_brain,
        restore_offsite,
    )

    task = {
        "export": export_brain,
        "import": import_brain,
        "backup": back_up_offsite,
        "restore": restore_offsite,
    }[kind]
    try:
        task.apply_async(args=[job_id], queue="consolidate_graph")
    except Exception as error:
        failure = BackupError(
            "BACKUP_QUEUE_UNAVAILABLE",
            "The task could not be handed to a worker.",
            "Check Redis and the worker, then retry.",
            status_code=503,
        )
        jobs.fail_job(job_id, failure)
        raise failure from error


def worker_cannot_see(job_id: str) -> bool:
    from src.core.instances import cache_adapter

    return bool(cache_adapter.get(key=f"backup-unreachable:{job_id}", brain_id="system"))


def clean_up() -> None:
    from src.core.backups.importer import remove_abandoned_imports

    remove_abandoned_imports()


def public_job(job: dict) -> dict:
    view = {name: job[name] for name in PUBLIC_FIELDS}
    if job["kind"] == "import" and job["status"] == "interrupted":
        clean_up()
    if job["kind"] == "export" and job["status"] == "completed":
        view["download_path"] = f"/system/exports/{job['id']}/download"
    return view


def start_export(brain_id: str) -> dict:
    require_backup_support()
    brain_id = checked_brain_id(brain_id)
    if data_adapter.get_brain(name_key=brain_id) is None:
        raise BackupError(
            "BRAIN_NOT_FOUND",
            "The brain was not found.",
            "List brains and retry with an existing brain ID.",
            status_code=404,
        )
    for job in jobs.list_jobs():
        if job.get("options", {}).get("merge_transfer"):
            continue
        if (job["kind"], job["brain_id"]) == ("export", brain_id) and job["status"] in jobs.ACTIVE:
            return public_job(job)
    job = jobs.create_job("export", brain_id)
    dispatch("export", job["id"])
    return public_job(job)


def start_backup(links_url: str, token: str, brains: list[str] | None) -> dict:
    from src.core.backups.offsite import require_https

    require_backup_support()
    require_https(links_url)
    jobs.require_disk_headroom()
    if brains is not None:
        brains = [checked_brain_id(brain) for brain in brains]
    for job in jobs.list_jobs():
        if job["kind"] == "backup" and job["status"] in jobs.ACTIVE:
            if job["options"]["links_url"] == links_url:
                return public_job(job)
            raise BackupError(
                "BACKUP_ALREADY_RUNNING",
                "Another backup is already running on this server.",
                "Wait for it to finish, then retry.",
                details={"task_id": job["id"]},
            )
    job = jobs.create_job("backup", None, links_url=links_url, token=token, brains=brains)
    dispatch("backup", job["id"])
    return public_job(job)


def start_restore(
    links_url: str, token: str, snapshot: str, brain_id: str, brain_key: str
) -> dict:
    from src.core.backups.importer import require_free_name
    from src.core.backups.offsite import require_https

    require_backup_support()
    require_https(links_url)
    brain_id = checked_brain_id(brain_id)
    brain_key = checked_brain_id(brain_key)
    if not re.fullmatch(r"[0-9a-f]{64}", snapshot or ""):
        raise BackupError(
            "BACKUP_JOB_NOT_FOUND",
            "This backup does not exist.",
            "Choose another backup.",
            status_code=404,
        )
    jobs.require_disk_headroom()
    require_free_name(brain_id)
    job = jobs.create_job(
        "restore",
        brain_id,
        links_url=links_url,
        token=token,
        snapshot=snapshot,
        brain_key=brain_key,
    )
    dispatch("restore", job["id"])
    return public_job(job)


def get_job(job_id: str, kind: str) -> dict:
    job = jobs.read_job(job_id, kind)
    if job["status"] == "queued" and worker_cannot_see(job_id):
        jobs.fail_job(
            job_id,
            BackupError(
                "BACKUP_STORAGE_NOT_SHARED",
                "The worker cannot see the backup folder.",
                "Give the API and the worker the same shared BACKUPS_DIR, then retry.",
            ),
        )
        job = jobs.read_job(job_id, kind)
    return public_job(job)


def export_file(job_id: str) -> tuple[Path, str]:
    from src.core.backups.backup_creator import ARCHIVE_NAME

    job = jobs.read_job(job_id, "export")
    path = jobs.job_folder(job_id) / ARCHIVE_NAME
    if job["status"] != "completed" or not path.is_file():
        raise BackupError(
            "BACKUP_NOT_READY",
            "This export has no file to download.",
            "Wait until its status is completed.",
        )
    return path, f"{job['brain_id']}-{job['created_at'][:10]}.brain"


def prepare_import(brain_id: str, size: int | None) -> str:
    from src.core.backups.importer import require_free_name

    require_backup_support()
    brain_id = checked_brain_id(brain_id)
    active = [
        job
        for job in jobs.list_jobs()
        if (job["kind"], job["brain_id"]) == ("import", brain_id) and job["status"] in jobs.ACTIVE
    ]
    if active:
        raise BackupError(
            "IMPORT_ALREADY_RUNNING",
            "An import into this brain is already running.",
            "Follow the running task.",
            details={"task_id": active[0]["id"]},
        )
    clean_up()
    require_free_name(brain_id)
    require_upload_size(size or 0)
    jobs.require_free_space(2 * (size or 0))
    return brain_id


def require_upload_size(size: int) -> None:
    limit = jobs.max_upload_bytes()
    if size > limit:
        raise BackupError(
            "ARCHIVE_TOO_LARGE",
            "The archive is larger than this server accepts.",
            "Raise BACKUP_MAX_UPLOAD_BYTES on the server, then retry.",
            status_code=413,
            details={"limit_bytes": limit},
        )


def new_upload_path() -> Path:
    folder = jobs.backups_dir() / "uploads"
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    return folder / f"{uuid.uuid4().hex}.part"


def upload_path(upload_id: str) -> Path:
    uploads = (jobs.backups_dir() / "uploads").glob("*.part")
    path = next((path for path in uploads if path.stem == upload_id), None)
    if path is None:
        raise BackupError(
            "UPLOAD_NOT_FOUND",
            "This upload does not exist or has expired.",
            "Start a new upload.",
            status_code=404,
        )
    return path


def begin_upload(size: int) -> dict:
    require_backup_support()
    jobs.remove_expired_jobs()
    require_upload_size(size)
    jobs.require_free_space(2 * size)
    path = new_upload_path()
    path.touch(mode=0o600)
    return {"id": path.stem, "received": 0}


async def append_upload(upload_id: str, offset: int, chunks: AsyncIterator[bytes]) -> dict:
    path = upload_path(upload_id)
    with path.open("r+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BackupError(
                "UPLOAD_BUSY",
                "Another part of this upload is still arriving.",
                "Wait for it to finish, then retry.",
            ) from error
        received = stream.seek(0, 2)
        if offset != received:
            raise BackupError(
                "UPLOAD_OFFSET_MISMATCH",
                "This part does not start where the upload stopped.",
                "Continue from the number of bytes in received.",
                details={"received": received},
            )
        jobs.require_free_space(received)
        try:
            async for chunk in chunks:
                received += len(chunk)
                require_upload_size(received)
                stream.write(chunk)
            stream.flush()
        except BaseException:
            stream.seek(offset)
            stream.truncate()
            raise
    return {"id": upload_id, "received": received}


async def receive_upload(chunks: AsyncIterator[bytes]) -> Path:
    path = new_upload_path()
    received = checked = 0
    try:
        with path.open("wb") as stream:
            async for chunk in chunks:
                received += len(chunk)
                require_upload_size(received)
                if received - checked >= SPACE_CHECK_BYTES:
                    checked = received
                    jobs.require_free_space(received)
                stream.write(chunk)
        if not received:
            raise BackupError(
                "ARCHIVE_INVALID",
                "The request has no archive in its body.",
                "Send the .brain file as the raw request body.",
                status_code=422,
            )
        return path
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def start_import(brain_id: str, upload: Path, **options: bool | str) -> dict:
    from src.core.backups.importer import UPLOAD_NAME

    try:
        job = jobs.create_job("import", brain_id, **options)
        work = jobs.job_folder(job["id"]) / "work"
        work.mkdir()
        upload.replace(work / UPLOAD_NAME)
    except BaseException:
        upload.unlink(missing_ok=True)
        raise
    try:
        dispatch("import", job["id"])
    except BackupError:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return public_job(job)
