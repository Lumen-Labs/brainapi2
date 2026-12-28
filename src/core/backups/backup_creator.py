from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from brain_archive import Repository

from src.config import config
from src.constants.data import BRAIN_VERSION, Brain
from src.core.backups.embeddings import current_embedding_model
from src.core.backups.errors import BackupError
from src.core.backups.jobs import RunningJob, require_free_space, run_job
from src.core.backups.locks import hold_brain_lock

ARCHIVE_NAME = "archive.brain"


def require_supported_profile() -> None:
    profile = (config.data_db, config.graph_db, config.vector_db)
    if profile != ("postgresql", "networkx", "postgresql"):
        raise BackupError(
            "BACKUP_PROFILE_UNSUPPORTED",
            "Export and import currently work only with the PostgreSQL (light) profile.",
            "Use the volume backup tooling for this deployment.",
            status_code=501,
        )


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_archive(brain: Brain, folder: Path, job: RunningJob) -> dict:
    from src.lib.postgresql.backup_codec import VECTOR_OWNERS
    from src.lib.postgresql.backup_reader import open_snapshot

    repository = Repository(folder / "work")
    started = datetime.now(timezone.utc).isoformat()
    model = current_embedding_model()
    with open_snapshot(brain.name_key) as snapshot:
        require_free_space(snapshot.database_bytes())
        streams = {
            name: (kind, partial(_counted, job, name, rows))
            for name, (kind, rows) in snapshot.streams().items()
        }
        snapshot_id = repository.write_brain(
            streams,
            source={"system": "brainapi", "version": BRAIN_VERSION, "profile": "postgresql"},
            brain={
                "name": brain.name_key,
                "settings": {
                    "ingest_node_policy": brain.ingest_node_policy,
                    "ingest_pipeline_mode": brain.ingest_pipeline_mode,
                    "enabled_plugins": brain.enabled_plugins,
                },
            },
            consistency=lambda: {
                "level": "snapshot",
                "started_at": started,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            },
            spaces=[
                {
                    "stream": f"vectors.{store}",
                    "owner": VECTOR_OWNERS[store][0],
                    "model": model,
                    "dimensions": dimensions,
                    "metric": "cosine",
                    "dtype": "float32",
                }
                for store, dimensions in sorted(snapshot.dimensions.items())
            ],
            excluded=[{"name": "access key", "reason": "secret"}, *snapshot.excluded],
        )
    job.update(stage="verifying")
    report = repository.verify(snapshot_id)
    job.update(stage="packing")
    partial_file, target = folder / "work" / "archive.partial", folder / ARCHIVE_NAME
    repository.pack(snapshot_id, partial_file)
    partial_file.replace(target)
    manifest = repository.manifest(snapshot_id)
    return {
        "snapshot": snapshot_id,
        "bytes": target.stat().st_size,
        "sha256": file_digest(target),
        "records": {name: item["count"] for name, item in report["streams"].items()},
        "embedding_model": model,
        "excluded": manifest["excluded"],
        "dangling_edges": report["dangling_edges"],
        "orphan_vectors": report["orphan_vectors"],
    }


def _counted(job: RunningJob, name: str, rows):
    job.update(stage=f"reading {name}")
    return job.count(name, rows())


def run_export(job_id: str) -> None:
    from src.core.instances import cache_adapter, data_adapter

    with run_job(job_id) as job:
        if job is None:
            return
        require_supported_profile()
        brain_id = job.job["brain_id"]
        with hold_brain_lock(cache_adapter.cache.client, brain_id):
            brain = data_adapter.get_brain(name_key=brain_id)
            if brain is None:
                raise BackupError(
                    "BRAIN_NOT_FOUND",
                    "The brain was not found.",
                    "List brains and retry with an existing brain ID.",
                    status_code=404,
                )
            job.job["result"] = write_archive(brain, job.folder, job)
