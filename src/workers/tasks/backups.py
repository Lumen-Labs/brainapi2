from src.workers.app import ingestion_app


def _run(job_id, runner):
    from src.core.backups.jobs import job_folder
    from src.core.instances import cache_adapter

    if not (job_folder(job_id) / "job.json").is_file():
        cache_adapter.set(
            key=f"backup-unreachable:{job_id}", value="1", brain_id="system", expires_in=86400
        )
        raise RuntimeError(
            "This worker cannot see the backup task. BACKUPS_DIR must be the same "
            "shared folder for the API and the worker."
        )
    runner(job_id)


@ingestion_app.task(name="src.workers.tasks.backups.export_brain", acks_late=False)
def export_brain(job_id):
    from src.core.backups.backup_creator import run_export

    _run(job_id, run_export)


@ingestion_app.task(name="src.workers.tasks.backups.import_brain", acks_late=False)
def import_brain(job_id):
    from src.core.backups.importer import run_import

    _run(job_id, run_import)


@ingestion_app.task(name="src.workers.tasks.backups.back_up_offsite", acks_late=False)
def back_up_offsite(job_id):
    from src.core.backups.offsite import run_backup

    _run(job_id, run_backup)


@ingestion_app.task(name="src.workers.tasks.backups.restore_offsite", acks_late=False)
def restore_offsite(job_id):
    from src.core.backups.offsite import run_restore

    _run(job_id, run_restore)
