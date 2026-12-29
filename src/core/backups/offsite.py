from __future__ import annotations

import hashlib
import logging
import time
from itertools import islice
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

import httpx
from brain_archive import ArchiveError, Repository

from src.constants.data import BRAIN_VERSION
from src.core.backups.backup_creator import file_digest, locked_brain, write_snapshot
from src.core.backups.errors import BackupError
from src.core.backups.jobs import RunningJob, backups_dir, run_job
from src.core.backups.storage import backup_storage

logger = logging.getLogger(__name__)

ATTEMPTS = 6
BLOCK_BYTES = 1024 * 1024
LINKS_PER_REQUEST = 16
TIMEOUT = httpx.Timeout(60, write=300, read=300)


def require_https(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise BackupError(
            "BACKUP_ADDRESS_INVALID",
            "Backups can only be sent to an https address.",
            "Use an https address.",
            status_code=400,
        )
    return url


def _hide_signatures(record: logging.LogRecord) -> bool:
    if isinstance(record.args, tuple):
        record.args = tuple(
            item.copy_with(query=None) if isinstance(item, httpx.URL) else item
            for item in record.args
        )
    return True


def open_client() -> httpx.Client:
    logging.getLogger("httpx").addFilter(_hide_signatures)
    return httpx.Client(timeout=TIMEOUT, follow_redirects=False)


def _wait(attempt: int) -> None:
    time.sleep(min(2**attempt, 30))


def _unreachable() -> BackupError:
    return BackupError(
        "BACKUP_UPLOAD_FAILED",
        "The backup could not be uploaded.",
        "Check the server's internet connection, then retry. Uploaded parts are kept.",
        status_code=502,
    )


def _download_unreachable() -> BackupError:
    return BackupError(
        "BACKUP_DOWNLOAD_FAILED",
        "The backup could not be downloaded.",
        "Check the server's internet connection, then start the restore again.",
        status_code=502,
    )


class Destination:
    def __init__(self, client: httpx.Client, links_url: str, token: str) -> None:
        self.client = client
        self.links_url = require_https(links_url)
        self.headers = {"Authorization": f"Bearer {token}"}

    def missing(self, paths: list[str]) -> list[dict]:
        for attempt in range(ATTEMPTS):
            try:
                response = self.client.post(
                    self.links_url, json={"paths": paths}, headers=self.headers
                )
            except httpx.TransportError:
                _wait(attempt)
                continue
            if response.status_code == 200:
                links = response.json()["links"]
                if not {link["path"] for link in links} <= set(paths):
                    raise _unreachable()
                return links
            if response.status_code != 429 and response.status_code < 500:
                raise BackupError(
                    "BACKUP_REFUSED",
                    "This backup is no longer accepted.",
                    "Start a new backup.",
                    details={"status": response.status_code},
                )
            _wait(attempt)
        raise _unreachable()

    def send(self, file: Path, link: dict) -> int | None:
        size = file.stat().st_size
        response = self.client.put(
            require_https(link["url"]),
            content=_blocks(file),
            headers={**link["headers"], "Content-Length": str(size)},
        )
        if response.status_code in (200, 412):
            return size if response.status_code == 200 else 0
        logger.warning(
            "backup_upload_rejected path=%s status=%s", link["path"], response.status_code
        )
        return None

    def upload(self, root: Path, paths: list[str]) -> int:
        sent = 0
        for attempt in range(ATTEMPTS):
            links = self.missing(paths)
            if not links:
                return sent
            failed = False
            for link in links:
                try:
                    stored = self.send(root / link["path"], link)
                except httpx.TransportError as error:
                    logger.warning("backup_upload_interrupted error=%s", type(error).__name__)
                    stored = None
                failed = failed or stored is None
                sent += stored or 0
            if failed:
                _wait(attempt)
        if self.missing(paths):
            raise _unreachable()
        return sent


def _blocks(file: Path) -> Iterator[bytes]:
    with file.open("rb") as stream:
        while block := stream.read(BLOCK_BYTES):
            yield block


def _batches(paths: list[str]) -> Iterator[list[str]]:
    items = iter(paths)
    while batch := list(islice(items, LINKS_PER_REQUEST)):
        yield batch


def open_repository() -> Repository:
    root = backups_dir() / "offsite"
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    for leftover in root.glob(".index-*"):
        leftover.unlink(missing_ok=True)
    return Repository(root)


def latest_snapshots(repository: Repository) -> dict[str, str]:
    newest: dict[str, tuple[str, str]] = {}
    for snapshot_id in repository.snapshots():
        try:
            manifest = repository.manifest(snapshot_id)
        except ArchiveError:
            continue
        if manifest["kind"] == "brain":
            name = manifest["brain"]["name"]
            newest[name] = max(newest.get(name, ("", "")), (manifest["created_at"], snapshot_id))
    return {name: snapshot_id for name, (_, snapshot_id) in newest.items()}


def drop_damaged(repository: Repository) -> None:
    for folder in ("objects", "snapshots"):
        for path in (repository.root / folder).rglob("*"):
            if path.is_file() and file_digest(path) != path.stem:
                path.unlink()


def snapshot_brain(
    repository: Repository, brain_id: str, job: RunningJob, parent: str | None
) -> str:
    with locked_brain(brain_id) as brain:
        try:
            snapshot_id = write_snapshot(repository, brain, job, parent)
            job.update(stage="verifying")
            repository.verify(snapshot_id)
            return snapshot_id
        except ArchiveError:
            if parent is None:
                raise
            logger.warning("backup_previous_copy_unusable brain_id=%s", brain_id)
        drop_damaged(repository)
        snapshot_id = write_snapshot(repository, brain, job)
        repository.verify(snapshot_id)
        return snapshot_id


def back_up(job: RunningJob, destination: Destination, brain_ids: list[str] | None) -> dict:
    from src.core.instances import data_adapter

    existing = {brain.name_key for brain in data_adapter.get_brains_list()}
    chosen = sorted(existing if brain_ids is None else existing & set(brain_ids))
    repository = open_repository()
    previous = latest_snapshots(repository)
    members, sent = [], 0
    skipped = set(brain_ids or ()) - existing
    for position, brain_id in enumerate(chosen):
        done = {"brains": len(chosen), "brains_done": position}
        job.update(brain_id=brain_id, progress={**done, "sent_bytes": sent})
        try:
            snapshot_id = snapshot_brain(repository, brain_id, job, previous.get(brain_id))
        except BackupError as error:
            if error.code != "BRAIN_NOT_FOUND":
                raise
            skipped.add(brain_id)
            continue
        members.append({"name": brain_id, "snapshot": snapshot_id})
        job.update(stage="uploading")
        manifest = f"snapshots/{snapshot_id}.json"
        objects = sorted(repository.references(snapshot_id) - {manifest})
        for batch in _batches(objects):
            sent += destination.upload(repository.root, batch)
            job.update(progress={**done, "sent_bytes": sent})
        sent += destination.upload(repository.root, [manifest])
    if not members:
        raise BackupError(
            "BACKUP_HAS_NO_BRAINS",
            "There are no brains to back up.",
            "Create a brain, or choose other brains.",
        )
    backup_id = repository.write_set(
        members, source={"system": "brainapi", "version": BRAIN_VERSION}
    )
    sent += destination.upload(repository.root, [f"snapshots/{backup_id}.json"])
    kept = latest_snapshots(repository)
    repository.prune([snapshot for brain, snapshot in kept.items() if brain in existing])
    return {
        "snapshot": backup_id,
        "members": members,
        "skipped": sorted(skipped),
        "sent_bytes": sent,
    }


class Source:
    def __init__(self, client: httpx.Client, links_url: str, token: str) -> None:
        self.client = client
        self.links_url = require_https(links_url)
        self.headers = {"Authorization": f"Bearer {token}"}

    def links(self, paths: list[str]) -> list[dict]:
        for attempt in range(ATTEMPTS):
            try:
                response = self.client.post(
                    self.links_url,
                    json={"paths": paths, "download": True},
                    headers=self.headers,
                )
            except httpx.TransportError:
                _wait(attempt)
                continue
            if response.status_code == 200:
                links = response.json()["links"]
                if {link["path"] for link in links} != set(paths):
                    raise BackupError(
                        "BACKUP_INCOMPLETE",
                        "The backup is missing files in storage.",
                        "Choose another backup, or contact support.",
                    )
                return links
            if response.status_code != 429 and response.status_code < 500:
                raise BackupError(
                    "BACKUP_REFUSED",
                    "This restore is no longer accepted.",
                    "Start a new restore.",
                    details={"status": response.status_code},
                )
            _wait(attempt)
        raise _download_unreachable()

    def download(self, root: Path, paths: list[str]) -> None:
        for batch in _batches(paths):
            for link in self.links(batch):
                self._store(root, link)

    def _store(self, root: Path, link: dict) -> None:
        target = root / link["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = Path(link["path"]).stem
        for attempt in range(ATTEMPTS):
            try:
                response = self.client.get(require_https(link["url"]))
            except httpx.TransportError:
                _wait(attempt)
                continue
            if response.status_code == 200:
                body = response.content
                if hashlib.sha256(body).hexdigest() != digest:
                    raise BackupError(
                        "BACKUP_INCOMPLETE",
                        "A backup file arrived damaged.",
                        "Start the restore again.",
                    )
                target.write_bytes(body)
                return
            if response.status_code != 429 and response.status_code < 500:
                raise BackupError(
                    "BACKUP_INCOMPLETE",
                    "A backup file could not be downloaded.",
                    "Start the restore again.",
                    details={"status": response.status_code},
                )
            _wait(attempt)
        raise _download_unreachable()


def _brain_settings(manifest: dict) -> dict:
    from src.constants.conflicts import parse_conflict_detect_mode

    settings = manifest["brain"].get("settings") or {}
    try:
        return {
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


def _member_snapshot(manifest: dict, brain_key: str) -> str:
    if manifest["kind"] != "set":
        return ""
    member = next((item for item in manifest["members"] if item["name"] == brain_key), None)
    if member is None:
        raise BackupError(
            "BACKUP_HAS_NO_BRAINS",
            "This backup does not contain that brain.",
            "Choose a backup that includes the brain.",
        )
    return member["snapshot"]


def restore_from_storage(
    job: RunningJob, source: Source, snapshot_id: str, brain_id: str, brain_key: str
) -> dict:
    from src.core.backups.embeddings import match_embeddings
    from src.core.backups.importer import leave_out_unsupported, restore
    from src.core.backups.locks import hold_brain_lock
    from src.core.instances import cache_adapter

    repository = open_repository()
    job.update(stage="downloading")
    source.download(repository.root, [f"snapshots/{snapshot_id}.json"])
    manifest = repository.manifest(snapshot_id)
    snapshot_id = _member_snapshot(manifest, brain_key) or snapshot_id
    if manifest["kind"] == "set":
        source.download(repository.root, [f"snapshots/{snapshot_id}.json"])
        manifest = repository.manifest(snapshot_id)
    source.download(repository.root, sorted(repository.references(snapshot_id)))
    repository.verify(snapshot_id)
    leave_out_unsupported(manifest, skip_spreadsheets=False)
    with hold_brain_lock(cache_adapter.cache.client, brain_id) as check:
        loaded_id, embeddings = match_embeddings(repository, snapshot_id, reembed=False, job=job)
        restore(repository, loaded_id, _brain_settings(manifest), brain_id, job, check)
    return {
        "brain_id": brain_id,
        "snapshot": snapshot_id,
        "source_brain": manifest["brain"]["name"],
        "records": {
            item["name"]: item["count"] for item in repository.manifest(loaded_id)["streams"]
        },
        "embeddings": embeddings,
    }


def run_restore(job_id: str) -> None:
    with run_job(job_id) as job:
        if job is None:
            return
        backup_storage()
        options: dict[str, Any] = job.job["options"]
        token = options.pop("token")
        with open_client() as client:
            source = Source(client, options["links_url"], token)
            result = restore_from_storage(
                job, source, options["snapshot"], job.job["brain_id"], options["brain_key"]
            )
        job.update(brain_id=job.job["brain_id"], result=result, progress=result["records"])


def run_backup(job_id: str) -> None:
    with run_job(job_id) as job:
        if job is None:
            return
        backup_storage()
        options: dict[str, Any] = job.job["options"]
        token = options.pop("token")
        with open_client() as client:
            destination = Destination(client, options["links_url"], token)
            result = back_up(job, destination, options["brains"])
        job.update(
            brain_id=None,
            result=result,
            progress={
                "brains": len(result["members"]),
                "brains_done": len(result["members"]),
                "sent_bytes": result["sent_bytes"],
            },
        )
