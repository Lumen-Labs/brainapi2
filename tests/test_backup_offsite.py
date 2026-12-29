from __future__ import annotations

import base64
import hashlib
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from brain_archive import Repository
from fastapi.testclient import TestClient

from src.core.backups import jobs, offsite
from src.core.backups.errors import BackupError
from src.services.api.controllers import backups as controller
from backup_test_helpers import execute, new_brain_name, requires_postgres, seed_brain

LINKS = "https://dashboard.test/links"
TOKEN = "token-for-one-backup"


class FakeStorage:
    def __init__(self):
        self.objects, self.uploads, self.asked = {}, [], 0
        self.fail = lambda path: None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "dashboard.test":
            self.asked += 1
            if request.headers["authorization"] != f"Bearer {TOKEN}":
                return httpx.Response(401)
            payload = json.loads(request.content)
            paths = payload["paths"]
            assert len(paths) <= offsite.LINKS_PER_REQUEST
            if payload.get("download"):
                return httpx.Response(
                    200, json={"links": [self.link(p) for p in paths if p in self.objects]}
                )
            return httpx.Response(200, json={"links": [self.link(p) for p in paths if p not in self.objects]})
        path = request.url.path.lstrip("/")
        failure = self.fail(path)
        if isinstance(failure, Exception):
            raise failure
        if failure:
            return httpx.Response(failure)
        if request.method == "GET":
            body = self.objects.get(path)
            return httpx.Response(404) if body is None else httpx.Response(200, content=body)
        body = request.read()
        assert int(request.headers["content-length"]) == len(body)
        assert "transfer-encoding" not in request.headers
        assert "authorization" not in request.headers
        if base64.b64encode(hashlib.sha256(body).digest()).decode() != request.headers["x-checksum"]:
            return httpx.Response(400)
        if path in self.objects:
            return httpx.Response(412)
        self.objects[path] = body
        self.uploads.append(path)
        return httpx.Response(200)

    @staticmethod
    def link(path):
        digest = path.split("/")[-1].removesuffix(".json")
        return {
            "path": path,
            "url": f"https://storage.test/{path}",
            "headers": {"x-checksum": base64.b64encode(bytes.fromhex(digest)).decode()},
        }

    def open(self, folder) -> Repository:
        for path, body in self.objects.items():
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        return Repository(folder)


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKUPS_DIR", str(tmp_path / "backups"))
    monkeypatch.setattr(offsite.time, "sleep", lambda seconds: None)
    return tmp_path


@pytest.fixture
def storage(monkeypatch):
    fake = FakeStorage()
    monkeypatch.setattr(
        offsite, "open_client", lambda: httpx.Client(transport=httpx.MockTransport(fake))
    )
    return fake


def destination(storage):
    return offsite.Destination(offsite.open_client(), LINKS, TOKEN)


def source(storage):
    return offsite.Source(offsite.open_client(), LINKS, TOKEN)


def put(folder, *bodies):
    repository = Repository(folder / "files")
    return repository.root, [
        f"objects/{digest[:2]}/{digest}" for digest in map(repository.put_object, bodies)
    ]


def back_up(*brains):
    job = jobs.create_job("backup", None, links_url=LINKS, token=TOKEN, brains=list(brains) or None)
    offsite.run_backup(job["id"])
    return jobs.read_job(job["id"])


def test_only_missing_objects_are_sent(folder, storage):
    root, paths = put(folder, b"one", b"two")
    assert destination(storage).upload(root, paths) == 6
    assert destination(storage).upload(root, paths) == 0
    assert sorted(storage.uploads) == sorted(paths)


@pytest.mark.parametrize("failure", [httpx.ConnectError("down"), httpx.WriteTimeout("slow"), 503, 403])
def test_an_interrupted_upload_is_retried(folder, storage, failure):
    root, paths = put(folder, b"one", b"two", b"three")
    failures = {paths[1]: 3}

    def fail(path):
        if failures.get(path):
            failures[path] -= 1
            return failure

    storage.fail = fail
    assert destination(storage).upload(root, paths) == 11
    assert sorted(storage.uploads) == sorted(paths)


def test_uploading_gives_up_with_a_clear_error(folder, storage):
    root, paths = put(folder, b"one")
    storage.fail = lambda path: httpx.ConnectError("down")
    with pytest.raises(BackupError) as caught:
        destination(storage).upload(root, paths)
    assert caught.value.code == "BACKUP_UPLOAD_FAILED"


def test_a_damaged_file_is_never_accepted(folder, storage):
    root, paths = put(folder, b"one")
    (root / paths[0]).write_bytes(b"two")
    with pytest.raises(BackupError):
        destination(storage).upload(root, paths)
    assert storage.objects == {}


def test_a_refused_token_stops_at_once(folder, storage):
    root, paths = put(folder, b"one")
    with pytest.raises(BackupError) as caught:
        offsite.Destination(offsite.open_client(), LINKS, "another-token-entirely").upload(root, paths)
    assert (caught.value.code, storage.asked) == ("BACKUP_REFUSED", 1)


def test_signed_links_stay_out_of_the_logs(caplog):
    with caplog.at_level("INFO", logger="httpx"), offsite.open_client() as client:
        client._transport = httpx.MockTransport(lambda request: httpx.Response(200))
        client._mounts = {}
        client.put("https://storage.test/objects/a?X-Amz-Signature=secret")
    assert "storage.test/objects/a" in caplog.text and "secret" not in caplog.text


@pytest.mark.parametrize("url", ["http://dashboard.test/links", "file:///etc/passwd", "https://", ""])
def test_only_https_addresses_are_used(url):
    with pytest.raises(BackupError) as caught:
        offsite.require_https(url)
    assert caught.value.code == "BACKUP_ADDRESS_INVALID"


@pytest.fixture
def client():
    from src.services.api.app import app

    with (
        patch.dict(os.environ, {"BRAINPAT_TOKEN": "system-token"}),
        patch.object(controller, "require_backup_support"),
        patch.object(controller, "worker_cannot_see", return_value=False),
        patch.object(controller, "dispatch"),
    ):
        yield TestClient(app)


def test_the_api_starts_one_backup_and_never_shows_the_token(client):
    headers = {"BrainPAT": "system-token"}
    body = {"links_url": LINKS, "token": TOKEN}
    assert client.post("/system/backups", json=body).status_code == 401
    first = client.post("/system/backups", json=body, headers=headers)
    assert first.status_code == 202 and TOKEN not in first.text
    again = client.post("/system/backups", json=body, headers=headers)
    assert again.json()["id"] == first.json()["id"]
    other = client.post("/system/backups", json={**body, "links_url": LINKS + "/2"}, headers=headers)
    assert (other.status_code, other.json()["error"]["code"]) == (409, "BACKUP_ALREADY_RUNNING")
    followed = client.get(f"/system/backups/{first.json()['id']}", headers=headers)
    assert followed.json()["kind"] == "backup" and TOKEN not in followed.text
    assert client.get(f"/system/exports/{first.json()['id']}", headers=headers).status_code == 404


@pytest.mark.parametrize("change", [{"links_url": "http://x.test"}, {"token": "short"}, {"brains": []}, {"brains": ["../x"]}])
def test_the_api_rejects_bad_requests(client, change):
    response = client.post(
        "/system/backups", json={"links_url": LINKS, "token": TOKEN, **change}, headers={"BrainPAT": "system-token"}
    )
    assert response.status_code in (400, 422)


@requires_postgres
def test_a_backup_can_be_read_from_storage_alone(folder, storage):
    first, second = new_brain_name(), new_brain_name()
    seed_brain(first), seed_brain(second)
    job = back_up(first, second, "gonebrain")
    assert job["status"] == "completed", job["error"]
    result = job["result"]
    assert result["skipped"] == ["gonebrain"]
    assert TOKEN not in (jobs.job_folder(job["id"]) / "job.json").read_text()
    assert storage.uploads[-1] == f"snapshots/{result['snapshot']}.json"
    copy = storage.open(folder / "copy")
    assert set(copy.verify(result["snapshot"])["members"]) == {first, second}
    assert result["sent_bytes"] == sum(map(len, storage.objects.values()))


@requires_postgres
def test_the_next_backup_sends_only_changes(folder, storage):
    brain = new_brain_name()
    seed_brain(brain)
    first = back_up(brain)["result"]
    sent = set(storage.uploads)
    same = back_up(brain)["result"]
    unchanged = set(storage.uploads) - sent
    assert all(path.startswith("snapshots/") for path in unchanged)
    execute(brain, "DELETE FROM data_text_chunks WHERE id = (SELECT min(id) FROM data_text_chunks)")
    third = back_up(brain)
    assert third["status"] == "completed", third["error"]
    changed = {p for p in storage.uploads if p.startswith("objects/")} - sent
    assert 1 <= len(changed) <= 2
    copy = storage.open(folder / "copy")
    for backup in (first, same, third["result"]):
        copy.verify(backup["snapshot"])
    local = offsite.open_repository()
    assert set(offsite.latest_snapshots(local)) == {brain}
    assert len(local.snapshots()) == 1


@requires_postgres
def test_backing_up_one_brain_keeps_the_others_last_copy(folder, storage, monkeypatch):
    from src.core.instances import data_adapter

    first, second = new_brain_name("aaa"), new_brain_name("bbb")
    seed_brain(first), seed_brain(second)
    assert back_up(first)["status"] == "completed"
    assert back_up(second)["status"] == "completed"
    local = offsite.open_repository()
    assert set(offsite.latest_snapshots(local)) == {first, second}
    sent = set(storage.uploads)
    again = back_up(first)
    assert again["status"] == "completed", again["error"]
    assert all(path.startswith("snapshots/") for path in set(storage.uploads) - sent)
    storage.open(folder / "copy").verify(again["result"]["snapshot"])
    listed = [brain for brain in data_adapter.get_brains_list() if brain.name_key != second]
    monkeypatch.setattr(type(data_adapter), "get_brains_list", lambda self: listed)
    last = back_up(first)
    assert last["status"] == "completed", last["error"]
    assert set(offsite.latest_snapshots(offsite.open_repository())) == {first}


def test_download_fetches_only_the_requested_objects(folder, storage):
    root, paths = put(folder, b"one", b"two")
    destination(storage).upload(root, paths)
    empty = folder / "download"
    source(storage).download(empty, paths)
    assert [(empty / path).read_bytes() for path in paths] == [b"one", b"two"]


def test_a_damaged_download_is_never_accepted(folder, storage):
    root, paths = put(folder, b"one")
    destination(storage).upload(root, paths)
    storage.objects[paths[0]] = b"two"
    with pytest.raises(BackupError) as caught:
        source(storage).download(folder / "download", paths)
    assert caught.value.code == "BACKUP_INCOMPLETE"


def test_a_missing_download_path_stops_the_restore(folder, storage):
    root, paths = put(folder, b"one")
    with pytest.raises(BackupError) as caught:
        source(storage).download(folder / "download", paths)
    assert caught.value.code == "BACKUP_INCOMPLETE"


def test_a_refused_restore_token_stops_at_once(folder, storage):
    root, paths = put(folder, b"one")
    destination(storage).upload(root, paths)
    asked = storage.asked
    with pytest.raises(BackupError) as caught:
        offsite.Source(offsite.open_client(), LINKS, "another-token-entirely").download(
            folder / "download", paths
        )
    assert (caught.value.code, storage.asked) == ("BACKUP_REFUSED", asked + 1)


def test_the_api_starts_a_restore_and_never_shows_the_token(client, monkeypatch):
    monkeypatch.setattr("src.core.backups.importer.require_free_name", lambda brain_id: None)
    headers = {"BrainPAT": "system-token"}
    snapshot = "a" * 64
    body = {
        "links_url": LINKS,
        "token": TOKEN,
        "snapshot": snapshot,
        "brain_id": "restoredbrain",
        "brain_key": "sourcebrain",
    }
    assert client.post("/system/backups/restore", json=body).status_code == 401
    started = client.post("/system/backups/restore", json=body, headers=headers)
    assert started.status_code == 202 and TOKEN not in started.text
    assert started.json()["kind"] == "restore"
    followed = client.get(f"/system/backups/restore/{started.json()['id']}", headers=headers)
    assert followed.json()["kind"] == "restore" and TOKEN not in followed.text
    assert client.get(f"/system/backups/{started.json()['id']}", headers=headers).status_code == 404


@pytest.mark.parametrize(
    "change",
    [
        {"links_url": "http://x.test"},
        {"token": "short"},
        {"snapshot": "abc"},
        {"snapshot": "g" * 64},
        {"brain_id": "../x"},
        {"brain_key": "../x"},
    ],
)
def test_the_restore_api_rejects_bad_requests(client, monkeypatch, change):
    monkeypatch.setattr("src.core.backups.importer.require_free_name", lambda brain_id: None)
    body = {
        "links_url": LINKS,
        "token": TOKEN,
        "snapshot": "a" * 64,
        "brain_id": "restoredbrain",
        "brain_key": "sourcebrain",
        **change,
    }
    response = client.post("/system/backups/restore", json=body, headers={"BrainPAT": "system-token"})
    assert response.status_code in (400, 404, 422)


def test_a_backup_waits_for_free_disk_space(client, monkeypatch):
    def full():
        raise BackupError("BACKUP_DISK_FULL", "The disk is nearly full.", "Free some space.", status_code=507)

    monkeypatch.setattr(jobs, "require_disk_headroom", full)
    response = client.post("/system/backups", json={"links_url": LINKS, "token": TOKEN}, headers={"BrainPAT": "system-token"})
    assert (response.status_code, response.json()["error"]["code"]) == (507, "BACKUP_DISK_FULL")


@requires_postgres
def test_a_failed_backup_continues_where_it_stopped(folder, storage):
    brain = new_brain_name()
    seed_brain(brain)
    storage.fail = lambda path: httpx.ConnectError("down") if len(storage.uploads) >= 2 else None
    failed = back_up(brain)
    assert (failed["status"], failed["error"]["code"]) == ("failed", "BACKUP_UPLOAD_FAILED")
    kept = list(storage.uploads)
    storage.fail = lambda path: None
    done = back_up(brain)
    assert done["status"] == "completed", done["error"]
    assert len(storage.uploads) == len(set(storage.uploads)) and storage.uploads[:2] == kept
    storage.open(folder / "copy").verify(done["result"]["snapshot"])


@requires_postgres
def test_a_damaged_local_copy_is_replaced(folder, storage):
    first, second = new_brain_name("aaa"), new_brain_name("bbb")
    seed_brain(first), seed_brain(second)
    assert back_up(first, second)["status"] == "completed"
    repository = offsite.open_repository()
    snapshot = offsite.latest_snapshots(repository)[second]
    for stream in repository.manifest(snapshot)["streams"]:
        for segment in stream["segments"]:
            digest = segment["object"]
            (repository.root / "objects" / digest[:2] / digest).write_bytes(b"damaged")
    job = back_up(first, second)
    assert job["status"] == "completed", job["error"]
    storage.open(folder / "copy").verify(job["result"]["snapshot"])


@requires_postgres
def test_a_brain_deleted_during_the_backup_is_skipped(folder, storage, monkeypatch):
    from src.core.instances import data_adapter

    brain = new_brain_name()
    seed_brain(brain)
    listed = [*data_adapter.get_brains_list(), SimpleNamespace(name_key="deletedbrain")]
    monkeypatch.setattr(type(data_adapter), "get_brains_list", lambda self: listed)
    job = back_up(brain, "deletedbrain")
    assert job["status"] == "completed", job["error"]
    assert job["result"]["skipped"] == ["deletedbrain"]


@requires_postgres
def test_an_offsite_backup_can_be_restored_into_a_new_brain(folder, storage):
    from backup_test_helpers import dump_tables
    from src.core.backups.importer import _lifecycle

    source_brain, target = new_brain_name(), new_brain_name()
    seed_brain(source_brain)
    expected = dump_tables(source_brain)
    backup = back_up(source_brain)
    assert backup["status"] == "completed", backup["error"]
    job = jobs.create_job(
        "restore",
        target,
        links_url=LINKS,
        token=TOKEN,
        snapshot=backup["result"]["snapshot"],
        brain_key=source_brain,
    )
    offsite.run_restore(job["id"])
    done = jobs.read_job(job["id"])
    assert done["status"] == "completed", done["error"]
    assert done["result"]["brain_id"] == target
    assert TOKEN not in (jobs.job_folder(job["id"]) / "job.json").read_text()
    assert dump_tables(target) == expected
    _lifecycle().delete(source_brain)
    _lifecycle().delete(target)


@requires_postgres
def test_restore_refuses_a_brain_missing_from_the_backup(folder, storage):
    source_brain, target = new_brain_name(), new_brain_name()
    seed_brain(source_brain)
    backup = back_up(source_brain)
    job = jobs.create_job(
        "restore",
        target,
        links_url=LINKS,
        token=TOKEN,
        snapshot=backup["result"]["snapshot"],
        brain_key="missingbrain",
    )
    offsite.run_restore(job["id"])
    done = jobs.read_job(job["id"])
    assert (done["status"], done["error"]["code"]) == ("failed", "BACKUP_HAS_NO_BRAINS")
    from src.core.backups.importer import _lifecycle

    _lifecycle().delete(source_brain)
