"""Merge transfers must be restartable without touching ordinary user archives."""

from __future__ import annotations

import hashlib
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.core.backups import jobs
from src.core.backups.errors import BackupError
from src.services.api.controllers import backups
from src.services.brain_merge import transfers
from src.services.brain_merge.compatibility import validate_source
from src.services.brain_merge.errors import BrainMergeError

ID = "d1" * 16
KEY = "mrg" + ID
URL = f"/system/brains/merge/transfers/{ID}"
AUTH = {"BrainPAT": "merge-system-test"}
ARCHIVE = b"example archive"
DIGEST = hashlib.sha256(ARCHIVE).hexdigest()


@pytest.fixture(autouse=True)
def temporary_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKUPS_DIR", str(tmp_path))


@pytest.fixture
def client():
    from src.services.api.app import app

    with (
        patch.dict(os.environ, {"BRAINPAT_TOKEN": AUTH["BrainPAT"]}),
        patch.object(backups, "require_backup_support"),
        patch.object(backups, "prepare_import", side_effect=lambda key, size: key),
        patch.object(backups, "dispatch") as dispatch,
        patch.object(backups, "data_adapter"),
    ):
        yield TestClient(app), dispatch


def test_compatibility_checks_real_workbook_presence_without_requiring_ui_gate():
    brain = SimpleNamespace(ingest_node_policy="atomic")
    cursor = MagicMock()
    cursor.fetchone.side_effect = [(False,), (True,), (False,), (True,), (True,)]
    connection = MagicMock()
    connection.cursor.return_value = nullcontext(cursor)
    service = SimpleNamespace(data=SimpleNamespace(data=SimpleNamespace(
        _brain_connection=lambda key: nullcontext(connection)
    )))
    assert validate_source(service, "source", brain)["ingest_node_policy"] == "atomic"
    assert validate_source(service, "source", brain)["embedding_model"]
    with pytest.raises(BrainMergeError) as failure:
        validate_source(service, "source", brain)
    assert failure.value.code == "SPREADSHEETS_UNSUPPORTED"
    cursor.fetchone.side_effect = RuntimeError("private connection detail")
    with pytest.raises(BrainMergeError) as failure:
        validate_source(service, "source", brain)
    assert failure.value.status_code == 503
    assert "private" not in str(failure.value)


def test_system_only(client):
    api, dispatch = client
    for headers in ({}, {"BrainPAT": "brain-key"}):
        for path in ("/export?brain_id=original", "/upload?size=12", f"/import?sha256={DIGEST}"):
            assert api.post(URL + path, headers=headers).status_code == 401
        assert api.delete(URL + "/import", headers=headers).status_code == 401
    dispatch.assert_not_called()


def test_export_receipt_is_reused_and_never_shared_with_ordinary_download(client):
    api, dispatch = client
    for _ in range(2):
        response = api.post(URL + "/export?brain_id=original", headers=AUTH)
        assert response.status_code == 200 and response.json()["id"] == ID
        assert "options" not in response.json()
    dispatch.assert_called_once_with("export", ID)
    assert api.post(URL + "/export?brain_id=another", headers=AUTH).status_code == 409
    ordinary = api.post("/system/brains/original/exports", headers=AUTH).json()
    assert ordinary["id"] != ID
    with jobs.run_job(ID) as running:
        assert api.delete(URL + "/export", headers=AUTH).status_code == 409
        path = running.folder / "archive.brain"
        path.write_bytes(ARCHIVE)
    assert api.delete(URL + "/export", headers=AUTH).json() == {"released": True}
    assert not path.exists()
    assert jobs.read_job(ordinary["id"])["status"] == "queued"
    with pytest.raises(BackupError, match="identity"):
        transfers.release(ordinary["id"], "export")


def test_import_verifies_bytes_before_dispatch_and_reconciles_a_lost_reply(client):
    api, dispatch = client
    create = f"{URL}/upload?size={len(ARCHIVE)}"
    assert api.post(create, headers=AUTH).json() == {"id": KEY, "received": 0}
    part = f"/system/imports/uploads/{KEY}?offset="
    assert api.put(part + "0", content=ARCHIVE[:4], headers=AUTH).json()["received"] == 4
    assert api.post(create, headers=AUTH).json()["received"] == 4
    assert api.post(URL + "/import?sha256=" + DIGEST, headers=AUTH).status_code == 409
    dispatch.assert_not_called()
    assert api.put(part + "4", content=ARCHIVE[4:], headers=AUTH).status_code == 200
    for _ in range(2):
        response = api.post(URL + "/import?sha256=" + DIGEST, headers=AUTH)
        assert response.status_code == 200
        assert response.json()["brain_id"] == KEY
        assert response.json()["id"] == ID
    dispatch.assert_called_once_with("import", ID)
    assert api.post(URL + "/import?sha256=" + "a" * 64, headers=AUTH).status_code == 409
    assert api.delete(URL + "/import", headers=AUTH).status_code == 200
    assert not (jobs.job_folder(ID) / "work").exists()
    with jobs.run_job(ID) as late_worker:
        assert late_worker is None


def test_delete_releases_only_the_same_registry_identity():
    jobs.create_job("import", KEY, merge_transfer=ID)
    with jobs.run_job(ID) as job:
        job.update(merge_brain_id="temporary-id")
    temporary = SimpleNamespace(id="temporary-id", name_key=KEY)
    replacement = SimpleNamespace(id="someone-else", name_key=KEY)
    assert transfers.is_temporary_copy(temporary)
    assert not transfers.is_temporary_copy(replacement)
    with (
        patch("src.core.backups.importer._lifecycle") as lifecycle,
        patch("src.core.backups.storage.backup_storage") as storage,
        patch("src.core.instances.data_adapter") as data,
    ):
        storage.return_value.pending_imports.return_value = []
        data.get_brain.return_value = replacement
        with pytest.raises(BackupError, match="identity"):
            transfers.release(ID, "import")
        lifecycle.return_value.delete_unlocked.assert_not_called()
        data.get_brain.return_value = temporary
        transfers.release(ID, "import")
        transfers.release(ID, "import")
        lifecycle.return_value.delete_unlocked.assert_called_once_with(KEY)
        assert not transfers.is_temporary_copy(temporary)


def test_failed_collision_does_not_authorize_deletion():
    jobs.create_job("import", KEY, merge_transfer=ID)
    with jobs.run_job(ID):
        raise BackupError("BRAIN_ALREADY_EXISTS", "name conflict", "retry")
    with patch.object(transfers, "_remove_brain") as remove:
        transfers.release(ID, "import")
        remove.assert_not_called()


def test_staging_is_hidden_from_discovery_and_dashboard_backfill(client):
    from src.adapters.data import DataAdapter
    from src.constants.data import Brain

    api, _ = client
    original = Brain(name_key="original", pat="original-pat")
    temporary = Brain(name_key=KEY, pat="temporary-pat")
    similar = Brain(name_key="mrg" + "e" * 32, pat="another-pat")
    adapter = DataAdapter()
    adapter.data = SimpleNamespace(get_brains_list=lambda: [original, temporary, similar])
    jobs.create_job("import", KEY, merge_transfer=ID)
    with jobs.run_job(ID) as running:
        running.update(merge_brain_id=temporary.id)
        assert adapter.get_brains_list() == [original, similar]
    with patch("src.services.api.controllers.system.data_adapter", adapter):
        for include in ("true", "false"):
            result = api.get("/system/brains-list?include_pats=" + include, headers=AUTH)
            assert result.status_code == 200
            assert [brain["name_key"] for brain in result.json()] == [original.name_key, similar.name_key]
            assert temporary.pat not in result.text
    # Retain exact lookup for the engine to merge its staged sources.
    adapter.data.get_brain = lambda name_key: temporary
    assert adapter.get_brain(KEY) == temporary


def test_abandoned_upload_and_expired_receipt(monkeypatch):
    with patch.object(backups, "require_backup_support"):
        transfers.open_upload(ID, 32)
    part = jobs.backups_dir() / "uploads" / (KEY + ".part")
    assert part.exists()
    transfers.release(ID, "import")
    assert not part.exists()
    jobs.create_job("import", KEY, merge_transfer=ID)
    with jobs.run_job(ID) as job:
        job.update(merge_brain_id="temporary-id")
    monkeypatch.setenv("BACKUP_RETENTION_HOURS", "0")
    with patch.object(transfers, "_remove_brain", side_effect=[RuntimeError(), None]) as remove:
        jobs.remove_expired_jobs()
        assert jobs.read_job(ID)["merge_brain_id"] == "temporary-id"
        jobs.remove_expired_jobs()
        assert remove.call_count == 2
        assert not jobs.job_folder(ID).exists()
