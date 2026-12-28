from __future__ import annotations

import pytest
from brain_archive import Repository

from src.core.backups import jobs
from src.core.backups.backup_creator import ARCHIVE_NAME, file_digest, run_export
from backup_test_helpers import dump_tables, new_brain_name, requires_postgres, seed_brain

pytestmark = requires_postgres


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKUPS_DIR", str(tmp_path / "backups"))
    return tmp_path


def export(brain):
    job = jobs.create_job("export", brain)
    run_export(job["id"])
    return jobs.read_job(job["id"])


def test_an_export_is_complete_checked_and_has_no_access_key(folder):
    from src.core.instances import data_adapter

    brain = new_brain_name()
    seed_brain(brain)
    job = export(brain)
    assert job["status"] == "completed", job["error"]
    path = jobs.job_folder(job["id"]) / ARCHIVE_NAME
    result = job["result"]
    assert result["sha256"] == file_digest(path)
    assert result["bytes"] == path.stat().st_size
    assert result["records"]["chunks"] == 3
    assert job["progress"] == result["records"]
    assert not (jobs.job_folder(job["id"]) / "work").exists()

    pat = data_adapter.get_brain(name_key=brain).pat
    repository = Repository(folder / "opened")
    snapshot = repository.unpack(path)
    manifest = repository.manifest(snapshot)
    records = [list(repository.read(snapshot, item["name"])) for item in manifest["streams"]]
    assert pat and pat not in repr(manifest) + repr(records)
    assert manifest["brain"]["name"] == brain
    assert manifest["brain"]["settings"] == {"conflict_detect": "scan"}
    assert {"name": "access key", "reason": "secret"} in manifest["excluded"]


def test_two_exports_of_one_brain_have_the_same_records():
    brain = new_brain_name()
    seed_brain(brain)
    first, second = export(brain), export(brain)
    assert first["result"]["records"] == second["result"]["records"]


def test_an_export_of_a_missing_brain_fails_clearly():
    job = export(new_brain_name())
    assert (job["status"], job["error"]["code"]) == ("failed", "BRAIN_NOT_FOUND")


def test_an_export_refuses_a_brain_with_another_operation_running():
    from src.core.backups.locks import hold_brain_lock
    from src.core.instances import cache_adapter

    brain = new_brain_name()
    seed_brain(brain)
    with hold_brain_lock(cache_adapter.cache.client, brain):
        job = export(brain)
    assert job["status"] == "failed"
    assert export(brain)["status"] == "completed"


def test_exports_do_not_change_the_brain():
    brain = new_brain_name()
    seed_brain(brain)
    before = dump_tables(brain)
    assert export(brain)["status"] == "completed"
    assert dump_tables(brain) == before


def test_an_export_waits_until_staged_data_is_published(folder, monkeypatch):
    from src.core.backups import backup_creator
    from src.core.saving.ingest_access_gate import publication_gate

    locks = folder / "locks"
    locks.mkdir()
    monkeypatch.setenv("STAGED_INGESTION_ENABLED", "1")
    monkeypatch.setenv("INGEST_PUBLICATION_LOCK_DIR", str(locks))
    monkeypatch.setattr(backup_creator, "PUBLICATION_WAIT_SECONDS", 0)
    brain = new_brain_name()
    seed_brain(brain)
    with publication_gate(brain, "import-1"):
        job = export(brain)
    assert job["error"]["code"] == "BRAIN_PUBLICATION_BUSY"
    assert export(brain)["status"] == "completed"
