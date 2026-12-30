from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.core.backups.errors import BackupError

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 10
STALE_SECONDS = 120
ABANDONED_UPLOAD_SECONDS = 3600
ACTIVE = ("queued", "running")
FREE_SPACE_MARGIN = 200 * 1024 * 1024
MAX_RESERVED_DISK_BYTES = 5 * 1024**3
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def backups_dir() -> Path:
    return Path(os.getenv("BACKUPS_DIR") or PROJECT_ROOT / "backups")


def retention_seconds() -> float:
    return float(os.getenv("BACKUP_RETENTION_HOURS") or 24) * 3600


def max_upload_bytes() -> int:
    return int(os.getenv("BACKUP_MAX_UPLOAD_BYTES") or 10 * 1024**3)


def max_import_bytes() -> int:
    return int(os.getenv("BACKUP_MAX_IMPORT_BYTES") or 20 * 1024**3)


def import_memory_bytes() -> int:
    return int(os.getenv("BACKUP_IMPORT_MEMORY_BYTES") or 768 * 1024**2)


def job_folder(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise BackupError(
            "BACKUP_JOB_NOT_FOUND",
            "This backup task does not exist.",
            "Check the task ID.",
            status_code=404,
        )
    return backups_dir() / "jobs" / job_id


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(job: dict) -> None:
    folder = job_folder(job["id"])
    handle, temporary = tempfile.mkstemp(dir=folder, prefix=".job-")
    with os.fdopen(handle, "w") as stream:
        json.dump({**job, "updated_at": _now()}, stream)
    os.replace(temporary, folder / "job.json")


def _load(job_id: str) -> dict | None:
    try:
        return json.loads((job_folder(job_id) / "job.json").read_text())
    except FileNotFoundError:
        return None


def create_job(kind: str, brain_id: str | None, **options: Any) -> dict:
    remove_expired_jobs()
    job = {
        # A merge worker reserves its server-generated ID before dispatch so
        # a lost response can be reconciled without a second import.
        "id": options.get("merge_transfer") or uuid.uuid4().hex,
        "kind": kind,
        "brain_id": brain_id,
        "status": "queued",
        "stage": "queued",
        "progress": {},
        "options": options,
        "created_at": _now(),
        "error": None,
        "result": None,
    }
    folder = job_folder(job["id"])
    try:
        folder.mkdir(parents=True, mode=0o700)
    except OSError as error:
        raise BackupError(
            "BACKUP_STORAGE_UNAVAILABLE",
            "The backup folder cannot be written.",
            "Check that BACKUPS_DIR exists and that the API can write to it.",
            status_code=503,
        ) from error
    _write(job)
    return read_job(job["id"])


def read_job(job_id: str, kind: str | None = None) -> dict:
    job = _load(job_id)
    if job is None or (kind and job["kind"] != kind):
        raise BackupError(
            "BACKUP_JOB_NOT_FOUND",
            "This backup task does not exist or has expired.",
            "Start a new one.",
            status_code=404,
        )
    if job["status"] == "running" and _age(job) > STALE_SECONDS:
        job["status"] = "interrupted"
        job["error"] = {
            "code": "BACKUP_INTERRUPTED",
            "message": "The worker stopped before this task finished.",
            "resolution": "Start it again.",
        }
    if job["status"] == "queued" and _age(job) > retention_seconds():
        job["status"] = "interrupted"
        job["error"] = {
            "code": "BACKUP_NOT_STARTED",
            "message": "No worker picked up this task.",
            "resolution": "Check that a worker is running, then start it again.",
        }
    return job


def _age(job: dict) -> float:
    updated = datetime.fromisoformat(job["updated_at"])
    return (datetime.now(timezone.utc) - updated).total_seconds()


def list_jobs() -> list[dict]:
    folder = backups_dir() / "jobs"
    found = []
    for path in folder.glob("*/job.json") if folder.is_dir() else ():
        try:
            found.append(read_job(path.parent.name))
        except (BackupError, json.JSONDecodeError):
            continue
    return sorted(found, key=lambda job: job["created_at"])


def is_active(job_id: str) -> bool:
    try:
        return read_job(job_id)["status"] in ACTIVE
    except BackupError:
        return False


def remove_expired_jobs() -> None:
    for part in (backups_dir() / "uploads").glob("*.part"):
        if time.time() - part.stat().st_mtime > ABANDONED_UPLOAD_SECONDS:
            part.unlink(missing_ok=True)
    for job in list_jobs():
        if job["status"] not in ACTIVE and _age(job) > retention_seconds():
            if job["options"].get("merge_transfer") and not job.get("merge_released"):
                from src.services.brain_merge.transfers import release

                try:
                    release(job["id"], job["kind"])
                except Exception:
                    # Preserve the ownership receipt for the next cleanup pass.
                    logger.exception("merge_transfer_cleanup_pending job_id=%s", job["id"])
                    continue
            shutil.rmtree(job_folder(job["id"]), ignore_errors=True)


def fail_job(job_id: str, error: BackupError) -> None:
    job = _load(job_id)
    if job and job["status"] in ACTIVE:
        _write({**job, "status": "failed", "error": error.as_dict()})


def _disk_usage():
    folder = backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(folder)


def require_free_space(needed: int) -> None:
    free = _disk_usage().free
    if free < needed + FREE_SPACE_MARGIN:
        raise BackupError(
            "BACKUP_DISK_FULL",
            "There is not enough free disk space for this backup task.",
            "Free some space in BACKUPS_DIR, then retry.",
            status_code=507,
            details={"free_bytes": free, "needed_bytes": needed + FREE_SPACE_MARGIN},
        )


def reserved_disk_bytes() -> int:
    total = _disk_usage().total
    return max(FREE_SPACE_MARGIN, min(total // 10, MAX_RESERVED_DISK_BYTES))


def require_disk_headroom() -> None:
    require_free_space(reserved_disk_bytes() - FREE_SPACE_MARGIN)


class RunningJob:
    def __init__(self, job: dict) -> None:
        self.job = job
        self.folder = job_folder(job["id"])
        self._lock = threading.Lock()
        self._written = 0.0

    def update(self, **changes: Any) -> None:
        with self._lock:
            self.job.update(changes)
            _write(self.job)
            self._written = time.monotonic()

    def count(self, stream: str, records: Any) -> Iterator:
        done = 0
        for done, record in enumerate(records, 1):
            if done % 500 == 0 and time.monotonic() - self._written > 2:
                self.update(progress={**self.job["progress"], stream: done})
            yield record
        self.update(progress={**self.job["progress"], stream: done})


def _beat(running: RunningJob, stop: threading.Event) -> None:
    while not stop.wait(HEARTBEAT_SECONDS):
        try:
            running.update()
        except OSError:
            logger.warning("backup_heartbeat_failed job_id=%s", running.job["id"])


@contextmanager
def run_job(job_id: str) -> Iterator[RunningJob | None]:
    job = _load(job_id)
    if job is None or job["status"] != "queued":
        yield None
        return
    try:
        (job_folder(job_id) / "claimed").touch(exist_ok=False)
    except FileExistsError:
        yield None
        return
    running, stop = RunningJob(job), threading.Event()
    running.update(status="running", stage="starting")
    heartbeat = threading.Thread(target=_beat, args=(running, stop), daemon=True)
    heartbeat.start()
    try:
        yield running
        outcome = {"status": "completed", "stage": "completed"}
    except BackupError as error:
        logger.info("backup_job_failed job_id=%s code=%s", job_id, error.code)
        outcome = {"status": "failed", "error": error.as_dict()}
    except Exception as error:
        logger.exception("backup_job_failed job_id=%s", job_id)
        full = isinstance(error, OSError) and error.errno == 28
        outcome = {
            "status": "failed",
            "error": {
                "code": "BACKUP_DISK_FULL" if full else "BACKUP_FAILED",
                "message": "The disk filled up." if full else "The task failed unexpectedly.",
                "resolution": "Free some space, then retry."
                if full
                else f"Check the worker logs for task {job_id}.",
            },
        }
    finally:
        stop.set()
        heartbeat.join()
        shutil.rmtree(running.folder / "work", ignore_errors=True)
    running.update(**outcome)
