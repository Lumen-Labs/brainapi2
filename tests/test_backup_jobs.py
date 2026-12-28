from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.core.backups import jobs
from src.core.backups.backup_creator import ARCHIVE_NAME
from src.core.backups.errors import BackupError
from src.services.api.controllers import backups as controller

SYSTEM_PAT = "system-token"
HEADERS = {"BrainPAT": SYSTEM_PAT}


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKUPS_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def client():
    from src.services.api.app import app

    with (
        patch.dict(os.environ, {"BRAINPAT_TOKEN": SYSTEM_PAT}),
        patch.object(controller, "require_backup_support"),
        patch.object(controller, "worker_cannot_see", return_value=False),
        patch.object(controller, "dispatch") as dispatch,
        patch.object(controller, "data_adapter") as data,
    ):
        data.get_brain.side_effect = lambda name_key: None if name_key == "missing" else object()
        test_client = TestClient(app)
        test_client.dispatch = dispatch
        yield test_client


def age(job_id, seconds):
    path = jobs.job_folder(job_id) / "job.json"
    job = json.loads(path.read_text())
    job["updated_at"] = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()
    path.write_text(json.dumps(job))


def test_a_job_runs_once_and_reports_its_result():
    job = jobs.create_job("export", "demo")
    with jobs.run_job(job["id"]) as running:
        assert list(running.count("chunks", iter("abc"))) == ["a", "b", "c"]
        running.job["result"] = {"bytes": 1}
        with jobs.run_job(job["id"]) as second:
            assert second is None
    done = jobs.read_job(job["id"])
    assert (done["status"], done["progress"], done["result"]) == ("completed", {"chunks": 3}, {"bytes": 1})


def test_failures_are_recorded_without_internal_details():
    known, unknown = (jobs.create_job("export", "demo")["id"] for _ in range(2))
    with jobs.run_job(known):
        raise BackupError("NOPE", "message", "resolution")
    with jobs.run_job(unknown):
        raise RuntimeError("secret detail")
    assert jobs.read_job(known)["error"]["code"] == "NOPE"
    assert "secret" not in json.dumps(jobs.read_job(unknown))


def test_a_silent_worker_is_reported_as_interrupted_and_old_jobs_are_removed():
    stuck, old, queued = (jobs.create_job("export", "demo")["id"] for _ in range(3))
    with jobs.run_job(old):
        pass
    jobs._write({**jobs.read_job(stuck), "status": "running"})
    age(stuck, jobs.STALE_SECONDS + 1)
    assert jobs.read_job(stuck)["status"] == "interrupted"
    age(old, 25 * 3600)
    age(queued, 23 * 3600)
    jobs.remove_expired_jobs()
    assert not jobs.job_folder(old).exists()
    assert jobs.job_folder(stuck).exists() and jobs.read_job(queued)["status"] == "queued"
    age(queued, 25 * 3600)
    assert jobs.read_job(queued)["error"]["code"] == "BACKUP_NOT_STARTED"


def test_free_space_is_checked_first():
    with patch.object(shutil, "disk_usage") as usage:
        usage.return_value.free = jobs.FREE_SPACE_MARGIN + 10
        jobs.require_free_space(10)
        with pytest.raises(BackupError, match="free disk space"):
            jobs.require_free_space(11)


def test_disk_headroom_creates_a_missing_backups_folder(tmp_path, monkeypatch):
    missing = tmp_path / "fresh-backups"
    monkeypatch.setenv("BACKUPS_DIR", str(missing))
    assert not missing.exists()
    jobs.require_disk_headroom()
    assert missing.is_dir()
    assert jobs.reserved_disk_bytes() >= jobs.FREE_SPACE_MARGIN


@pytest.mark.parametrize("path", ["exports", "create-backup"])
def test_export_routes_start_one_task_per_brain(client, path):
    first = client.post(f"/system/brains/demo/{path}", headers=HEADERS)
    second = client.post(f"/system/brains/demo/{path}", headers=HEADERS)
    assert first.status_code == second.status_code == 202
    assert first.json()["id"] == second.json()["id"]
    assert first.json()["status"] == "queued"
    client.dispatch.assert_called_once_with("export", first.json()["id"])


def test_export_routes_need_the_system_key(client):
    for headers in ({}, {"BrainPAT": "brain-key"}):
        for method, path in (
            ("post", "/system/brains/demo/exports"),
            ("get", "/system/exports/" + "0" * 32),
            ("get", "/system/exports/" + "0" * 32 + "/download"),
        ):
            assert getattr(client, method)(path, headers=headers).status_code == 401
    client.dispatch.assert_not_called()


def test_export_routes_explain_problems(client):
    missing = client.post("/system/brains/missing/exports", headers=HEADERS)
    invalid = client.post("/system/brains/not-valid/exports", headers=HEADERS)
    unknown = client.get("/system/exports/" + "0" * 32, headers=HEADERS)
    traversal = client.get("/system/exports/..%2f..%2fetc", headers=HEADERS)
    assert (missing.status_code, invalid.status_code) == (404, 400)
    assert (unknown.status_code, traversal.status_code) == (404, 404)
    assert unknown.json()["error"]["code"] == "BACKUP_JOB_NOT_FOUND"


def test_the_file_is_served_only_when_the_export_is_complete(client):
    job_id = client.post("/system/brains/demo/exports", headers=HEADERS).json()["id"]
    early = client.get(f"/system/exports/{job_id}/download", headers=HEADERS)
    assert early.json()["error"]["code"] == "BACKUP_NOT_READY"
    with jobs.run_job(job_id) as running:
        (running.folder / ARCHIVE_NAME).write_bytes(b"archive")
    status = client.get(f"/system/exports/{job_id}", headers=HEADERS).json()
    response = client.get(status["download_path"], headers=HEADERS)
    assert response.content == b"archive"
    assert response.headers["cache-control"] == "no-store"
    assert "demo-" in response.headers["content-disposition"]


def test_a_worker_without_the_shared_folder_is_reported(client):
    job_id = client.post("/system/brains/demo/exports", headers=HEADERS).json()["id"]
    with patch.object(controller, "worker_cannot_see", return_value=True):
        job = client.get(f"/system/exports/{job_id}", headers=HEADERS).json()
    assert (job["status"], job["error"]["code"]) == ("failed", "BACKUP_STORAGE_NOT_SHARED")
