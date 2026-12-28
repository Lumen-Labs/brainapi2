from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from brain_archive import Repository
from fastapi.testclient import TestClient

from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.core.backups import embeddings, importer, jobs
from src.core.backups.backup_creator import ARCHIVE_NAME, run_export
from src.core.backups.importer import UPLOAD_NAME, run_import
from src.lib.postgresql.backup_database import database_exists, pending_imports
from src.services.api.controllers import backups as controller
from backup_test_helpers import (
    clients,
    dump_tables,
    execute,
    new_brain_name,
    requires_postgres,
    seed_brain,
)

pytestmark = requires_postgres
ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PAT = "system-token"
HEADERS = {"BrainPAT": SYSTEM_PAT}


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKUPS_DIR", str(tmp_path))
    return tmp_path


class FakeEmbeddings:
    def __init__(self, seed="fake", size=None):
        self.seed, self.size, self.texts = seed, size, []

    def __call__(self, texts):
        self.texts.extend(texts)
        return [Vector(id="x", embeddings=self.vector(text), metadata={}) for text in texts]

    def vector(self, text, store="nodes"):
        number = int.from_bytes(hashlib.sha256(f"{self.seed}{text}".encode()).digest()[:8], "big")
        size = self.size or EMBEDDING_STORES_SIZES[store]
        return np.random.default_rng(number).normal(size=size).astype("<f4").tolist()


@pytest.fixture
def provider():
    from src.core import instances

    fake = FakeEmbeddings()
    with patch.object(instances.embeddings_adapter, "embed_texts", fake):
        yield fake


def brains():
    from src.core.instances import data_adapter

    return {brain.name_key: brain for brain in data_adapter.get_brains_list()}


def delete(brain):
    importer._lifecycle().delete(brain)


def unregister(brain):
    from src.lib.postgresql._provisioning import borrow, get_system_pool

    with borrow(get_system_pool(write=True)) as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM data_brains WHERE name_key = %s", (brain,))
            assert cursor.rowcount == 1
        connection.commit()


def export(brain):
    job = jobs.create_job("export", brain)
    run_export(job["id"])
    job = jobs.read_job(job["id"])
    assert job["status"] == "completed", job["error"]
    return job, jobs.job_folder(job["id"]) / ARCHIVE_NAME


def new_import(archive, brain, **options):
    job = jobs.create_job("import", brain, reembed=False, **options)
    work = jobs.job_folder(job["id"]) / "work"
    work.mkdir()
    shutil.copy(archive, work / UPLOAD_NAME)
    return job["id"]


def run(archive, brain, **options):
    job_id = new_import(archive, brain, **options)
    run_import(job_id)
    return jobs.read_job(job_id)


def assert_nothing_left(brain):
    assert brain not in brains()
    assert not database_exists(brain)
    assert not [item for item in pending_imports() if item.brain_id == brain]


def test_a_round_trip_keeps_every_record_and_the_same_search_results():
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source, passages=40)
    first, archive = export(source)
    job = run(archive, target)
    assert job["status"] == "completed", job["error"]
    assert dump_tables(target) == dump_tables(source)
    second, _ = export(target)
    assert second["result"]["records"] == first["result"]["records"] == job["result"]["records"]

    registered = brains()
    assert registered[target].conflict_detect == registered[source].conflict_detect == "scan"
    assert job["result"]["records"]["conflicts"] == 1
    assert registered[target].pat != registered[source].pat
    assert registered[target].pat not in json.dumps(job)

    data, graph, vectors = clients()
    query = np.random.default_rng(9).normal(size=EMBEDDING_STORES_SIZES["data"]).tolist()
    for store in ("data", "nodes"):
        left, right = (
            [(hit.id, hit.distance) for hit in vectors.search_vectors(query, brain, store, 10)]
            for brain in (source, target)
        )
        assert left == right and left
    assert graph.search_nodes_bm25("Ada", target) == graph.search_nodes_bm25("Ada", source) != []

    index = "SELECT indexname FROM pg_indexes WHERE schemaname = 'public' ORDER BY 1"
    assert execute(target, index) == execute(source, index)


def test_a_deleted_brain_can_be_restored_under_its_own_name():
    brain = new_brain_name()
    seed_brain(brain)
    before = dump_tables(brain)
    _, archive = export(brain)
    delete(brain)
    assert run(archive, brain)["status"] == "completed"
    assert dump_tables(brain) == before
    assert brain in brains()


def test_an_imported_brain_accepts_new_data():
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    _, archive = export(source)
    assert run(archive, target)["status"] == "completed"
    _, graph, vectors = clients()
    size = EMBEDDING_STORES_SIZES["nodes"]
    vectors.add_vectors([Vector(id="new", embeddings=[0.5] * size, metadata={})], "nodes", target)
    graph.merge_node(target, ["PERSON"], {"uuid": "bob", "name": "Bob"}, {"uuid": "bob"})
    assert execute(target, "SELECT count(*) FROM kg_nodes") == [(3,)]


@pytest.mark.parametrize("change", [str, str.upper])
def test_an_existing_name_is_refused_and_untouched(change):
    brain = new_brain_name()
    seed_brain(brain)
    before = dump_tables(brain)
    _, archive = export(brain)
    job = run(archive, change(brain))
    assert job["error"]["code"] == "BRAIN_ALREADY_EXISTS"
    assert dump_tables(brain) == before


def test_an_empty_registered_brain_with_the_same_storage_is_refused():
    source, empty = new_brain_name(), new_brain_name()
    seed_brain(source)
    clients()[0].create_brain(empty)
    _, archive = export(source)
    assert run(archive, empty.upper())["error"]["code"] == "BRAIN_ALREADY_EXISTS"
    assert empty in brains()


def test_unregistered_leftover_data_is_not_overwritten():
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    seed_brain(target)
    _, archive = export(source)
    unregister(target)
    before = dump_tables(target)
    assert run(archive, target)["error"]["code"] == "BRAIN_ALREADY_EXISTS"
    assert dump_tables(target) == before


def test_a_damaged_archive_is_refused_before_anything_is_written(folder):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    _, archive = export(source)
    content = archive.read_bytes()
    middle = len(content) // 2
    for index, damaged in enumerate(
        (
            content[:middle],
            content[:middle] + bytes([content[middle] ^ 1]) + content[middle + 1 :],
            b"not an archive",
        )
    ):
        path = folder / f"damaged-{index}"
        path.write_bytes(damaged)
        with patch("src.lib.postgresql.backup_database.begin_import") as begin:
            job = run(path, target)
        assert job["error"]["code"] == "ARCHIVE_INVALID", index
        begin.assert_not_called()
    assert_nothing_left(target)


@pytest.mark.parametrize("step", ["_load", "_compare"])
def test_any_failure_removes_the_new_brain_and_a_retry_works(step):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    _, archive = export(source)
    original = getattr(importer, step)

    def fail(*arguments):
        original(*arguments)
        raise RuntimeError("stopped")

    with patch.object(importer, step, fail):
        assert run(archive, target)["error"]["code"] == "BACKUP_FAILED"
    assert_nothing_left(target)
    assert run(archive, target)["status"] == "completed"


def test_a_failed_restore_leaves_the_deleted_brain_deleted():
    brain = new_brain_name()
    seed_brain(brain)
    _, archive = export(brain)
    delete(brain)
    with patch.object(importer, "_compare", side_effect=RuntimeError):
        assert run(archive, brain)["status"] == "failed"
    assert_nothing_left(brain)
    assert not pending_imports()
    assert run(archive, brain)["status"] == "completed"


def test_writes_during_an_import_are_detected():
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    _, archive = export(source)
    original = importer._load

    def interfere(repository, snapshot, brain, job, check):
        original(repository, snapshot, brain, job, check)
        assert brain not in brains()
        execute(brain, "INSERT INTO kg_nodes (uuid, data) VALUES ('intruder', '{}')")

    with patch.object(importer, "_load", interfere):
        job = run(archive, target)
    assert job["error"]["code"] == "IMPORT_VERIFICATION_FAILED"
    assert job["error"]["details"]["streams"] == ["nodes"]
    assert_nothing_left(target)


def test_a_killed_import_stays_hidden_and_is_removed(folder):
    from src.core.instances import cache_adapter

    source, target = new_brain_name(), new_brain_name()
    seed_brain(source, passages=30)
    _, archive = export(source)
    job_id = new_import(archive, target)
    marker = folder / "loaded"
    script = (
        "import sys, time, pathlib\n"
        "sys.path.insert(0, 'tests')\n"
        "import conftest\n"
        "from src.core.backups import importer\n"
        "def stop(*_):\n"
        "    pathlib.Path(sys.argv[2]).touch()\n"
        "    time.sleep(60)\n"
        "importer._compare = stop\n"
        "importer.run_import(sys.argv[1])\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, job_id, str(marker)], cwd=ROOT, env=dict(os.environ)
    )
    try:
        deadline = time.monotonic() + 60
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert marker.exists()
    finally:
        process.send_signal(signal.SIGKILL)
        process.wait()

    assert execute(target, "SELECT count(*) FROM data_text_chunks") == [(30,)]
    assert target not in brains()
    importer.remove_abandoned_imports()
    assert database_exists(target)

    path = jobs.job_folder(job_id) / "job.json"
    stale = datetime.now(timezone.utc) - timedelta(seconds=jobs.STALE_SECONDS + 1)
    path.write_text(json.dumps({**json.loads(path.read_text()), "updated_at": stale.isoformat()}))
    cache_adapter.cache.client.delete(f"system:brain-lifecycle:{target}")
    assert controller.get_job(job_id, "import")["status"] == "interrupted"
    assert_nothing_left(target)
    assert run(archive, target)["status"] == "completed"


def test_the_same_model_copies_vectors_without_calling_the_provider(provider):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    _, archive = export(source)
    assert run(archive, target)["result"]["embeddings"]["action"] == "copied"
    assert provider.texts == []


def test_another_model_needs_permission_before_anything_is_embedded(provider):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    _, archive = export(source)
    with patch.object(embeddings, "current_embedding_model", return_value="other"):
        job = run(archive, target)
        assert job["error"]["code"] == "EMBEDDING_MODEL_MISMATCH"
        assert job["error"]["details"]["vectors_to_embed"] == 7
        assert len(provider.texts) <= embeddings.PROBE_SAMPLE
        assert_nothing_left(target)

        job_id = new_import(archive, target)
        path = jobs.job_folder(job_id) / "job.json"
        stored = json.loads(path.read_text())
        path.write_text(json.dumps({**stored, "options": {"reembed": True}}))
        run_import(job_id)
        job = jobs.read_job(job_id)
    assert job["status"] == "completed", job["error"]
    assert job["result"]["embeddings"]["action"] == "reembedded"
    assert job["result"]["embeddings"]["skipped_without_text"] == 0
    before, after = dump_tables(source), dump_tables(target)
    for table in before:
        if not table.startswith("vectors_"):
            assert after[table] == before[table]
    hit = clients()[2].search_vectors(provider.vector("Ada"), target, "nodes", 1)[0]
    assert (hit.metadata["uuid"], round(hit.distance, 5)) == ("ada", 0)
    chunk = clients()[2].search_vectors(
        provider.vector("Ada visited town number 1 — café ☕"), target, "data", 1
    )[0]
    assert (chunk.metadata["resource_id"], round(chunk.distance, 5)) == ("chunk-1-1", 0)


def test_a_renamed_but_equal_model_is_recognised(provider):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    for uuid, name in (("vector-ada", "Ada"), ("vector-town", "Town")):
        execute(
            source,
            "UPDATE vectors_nodes SET embeddings = %s::vector WHERE uuid = %s",
            (str(provider.vector(name)), uuid),
        )
    execute(source, "TRUNCATE vectors_data")
    _, archive = export(source)
    with patch.object(embeddings, "current_embedding_model", return_value="renamed"):
        job = run(archive, target)
    assert job["status"] == "completed", job["error"]
    assert job["result"]["embeddings"]["action"] == "copied"
    assert job["result"]["embeddings"]["similarity"] > 0.99


def test_vectors_of_another_size_are_replaced_when_allowed(provider):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    execute(source, "DROP TABLE vectors_nodes")
    execute(
        source,
        "CREATE TABLE vectors_nodes (id BIGINT PRIMARY KEY, uuid TEXT NOT NULL, "
        "embeddings vector(5), metadata JSONB NOT NULL DEFAULT '{}'::jsonb)",
    )
    execute(source, "INSERT INTO vectors_nodes VALUES (5, 'odd', '[1,2,3,4,5]', '{\"uuid\": \"ada\"}')")
    execute(source, "INSERT INTO vectors_nodes VALUES (6, 'none', '[1,2,3,4,5]', '{}')")
    _, archive = export(source)
    assert run(archive, target)["error"]["code"] == "EMBEDDING_MODEL_MISMATCH"
    assert provider.texts == []
    job_id = new_import(archive, target)
    path = jobs.job_folder(job_id) / "job.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "options": {"reembed": True}}))
    run_import(job_id)
    job = jobs.read_job(job_id)
    assert job["status"] == "completed", job["error"]
    assert job["result"]["embeddings"]["skipped_without_text"] == 1
    assert execute(target, "SELECT id, vector_dims(embeddings) FROM vectors_nodes") == [
        (5, EMBEDDING_STORES_SIZES["nodes"])
    ]


def test_every_store_is_embedded_with_its_own_settings():
    from src.core import instances

    class PerStore:
        def embed_texts(self, texts, store=None):
            return [[float(EMBEDDING_STORES_SIZES[store])] for _ in texts]

    with patch.object(instances.embeddings_adapter, "embeddings", PerStore()):
        for store, size in EMBEDDING_STORES_SIZES.items():
            assert embeddings.embed_for_store(["a"], store)[0].embeddings == [size]


def test_wrong_provider_output_stops_the_import(provider):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    _, archive = export(source)
    provider.size = 5
    job_id = new_import(archive, target)
    path = jobs.job_folder(job_id) / "job.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "options": {"reembed": True}}))
    with patch.object(embeddings, "current_embedding_model", return_value="other"):
        run_import(job_id)
    assert jobs.read_job(job_id)["error"]["code"] == "EMBEDDING_FAILED"
    assert_nothing_left(target)


@pytest.fixture
def client():
    from src.services.api.app import app

    def dispatch(kind, job_id):
        {"export": run_export, "import": run_import}[kind](job_id)

    with (
        patch.dict(os.environ, {"BRAINPAT_TOKEN": SYSTEM_PAT}),
        patch.object(controller, "dispatch", dispatch),
    ):
        yield TestClient(app)


def test_the_api_exports_deletes_and_imports_a_brain(client, folder):
    brain = new_brain_name()
    seed_brain(brain)
    before = dump_tables(brain)
    job_id = client.post(f"/system/brains/{brain}/exports", headers=HEADERS).json()["id"]
    job = client.get(f"/system/exports/{job_id}", headers=HEADERS).json()
    content = client.get(job["download_path"], headers=HEADERS).content
    assert hashlib.sha256(content).hexdigest() == job["result"]["sha256"]

    url = f"/system/imports?brain_id={brain}"
    refused = client.post(url, headers=HEADERS, content=content)
    assert (refused.status_code, refused.json()["error"]["code"]) == (409, "BRAIN_ALREADY_EXISTS")
    delete(brain)
    started = client.post(url, headers=HEADERS, content=(content[i : i + 65536] for i in range(0, len(content), 65536)))
    assert started.status_code == 202
    done = client.get(f"/system/imports/{started.json()['id']}", headers=HEADERS).json()
    assert done["status"] == "completed", done["error"]
    assert dump_tables(brain) == before
    assert not list((folder / "uploads").iterdir())


def upload_in_parts(client, content, part=5000):
    upload = client.post(f"/system/imports/uploads?size={len(content)}", headers=HEADERS)
    assert upload.status_code == 201
    url = f"/system/imports/uploads/{upload.json()['id']}"
    for start in range(0, len(content), part):
        sent = client.put(
            f"{url}?offset={start}", headers=HEADERS, content=content[start : start + part]
        )
        assert sent.status_code == 200
        assert sent.json()["received"] == min(start + part, len(content))
    return upload.json()["id"], url


def test_the_api_imports_an_archive_sent_in_parts(client, folder):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    content = export(source)[1].read_bytes()
    upload_id, url = upload_in_parts(client, content)
    again = client.put(f"{url}?offset=0", headers=HEADERS, content=content[:10])
    assert (again.status_code, again.json()["error"]["code"]) == (409, "UPLOAD_OFFSET_MISMATCH")
    assert again.json()["received"] == len(content)

    start = f"/system/imports?brain_id={target}&upload_id={upload_id}"
    started = client.post(start, headers=HEADERS)
    assert started.status_code == 202
    done = client.get(f"/system/imports/{started.json()['id']}", headers=HEADERS).json()
    assert done["status"] == "completed", done["error"]
    assert dump_tables(target) == dump_tables(source)
    assert not list((folder / "uploads").iterdir())
    used = client.post(start.replace(target, new_brain_name()), headers=HEADERS)
    assert (used.status_code, used.json()["error"]["code"]) == (404, "UPLOAD_NOT_FOUND")


def test_a_part_that_breaks_off_leaves_the_upload_where_it_was(client, folder):
    upload_id, url = upload_in_parts(client, b"x" * 100)

    async def broken():
        yield b"y" * 50
        raise ConnectionError

    with pytest.raises(ConnectionError):
        asyncio.run(controller.append_upload(upload_id, 100, broken()))
    resumed = client.put(f"{url}?offset=100", headers=HEADERS, content=b"z" * 10)
    assert resumed.json()["received"] == 110
    assert (folder / "uploads" / f"{upload_id}.part").read_bytes() == b"x" * 100 + b"z" * 10


def test_two_parts_cannot_be_written_at_once(client):
    upload_id, url = upload_in_parts(client, b"x" * 100)

    async def slow():
        yield b"y"
        during = client.put(f"{url}?offset=100", headers=HEADERS, content=b"z")
        assert (during.status_code, during.json()["error"]["code"]) == (409, "UPLOAD_BUSY")

    asyncio.run(controller.append_upload(upload_id, 100, slow()))


def test_the_api_checks_uploads_in_parts(client, folder, monkeypatch):
    assert client.post("/system/imports/uploads?size=5").status_code == 401
    assert client.post("/system/imports/uploads?size=0", headers=HEADERS).status_code == 422
    upload_id, url = upload_in_parts(client, b"x" * 8)
    assert client.put(f"{url}?offset=8", content=b"x").status_code == 401
    monkeypatch.setenv("BACKUP_MAX_UPLOAD_BYTES", "10")
    assert client.post("/system/imports/uploads?size=11", headers=HEADERS).status_code == 413
    assert client.put(f"{url}?offset=8", headers=HEADERS, content=b"xxx").status_code == 413
    assert (folder / "uploads" / f"{upload_id}.part").stat().st_size == 8
    unknown = client.put(f"/system/imports/uploads/{'0' * 32}?offset=0", headers=HEADERS)
    assert unknown.status_code == 404
    with pytest.raises(controller.BackupError):
        controller.upload_path("../jobs")


def oversized_archive(folder, rows, size):
    repository = Repository(folder / "hostile")

    def nodes():
        for number in range(rows):
            yield {"id": f"n{number}", "name": "a" * size, "labels": ["X"], "props": {}}

    snapshot = repository.write_brain(
        {"nodes": ("nodes", nodes)},
        source={"system": "brainapi", "version": "2"},
        brain={"name": "b", "settings": {}},
        consistency={"level": "snapshot", "started_at": "a", "finished_at": "b"},
        segment_bytes=2**30,
    )
    repository.pack(snapshot, folder / "hostile.brain")
    return folder / "hostile.brain"


@pytest.mark.parametrize("content", ["valid", "damaged"])
def test_a_crash_while_the_check_shuts_down_does_not_change_its_answer(folder, content):
    brain = new_brain_name()
    seed_brain(brain)
    _, archive = export(brain)
    if content == "damaged":
        archive.write_bytes(archive.read_bytes()[:5000])
    code = "import atexit, os, sys; atexit.register(os.abort); from src.core.backups import archive_check; archive_check.run()"
    limits = [str(768 * 2**20), str(2**30), "0"]
    done = subprocess.run(
        [sys.executable, "-c", code, str(folder / "checked"), str(archive), *limits],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stderr
    assert ("snapshot" if content == "valid" else "error") in json.loads(done.stdout)


def linux_only(*values):
    reason = "the memory limit needs Linux"
    return pytest.param(
        *values, marks=pytest.mark.skipif(not sys.platform.startswith("linux"), reason=reason)
    )


@pytest.mark.parametrize(
    ("rows", "size", "settings"),
    [
        (30, 1_000_000, {"BACKUP_MAX_IMPORT_BYTES": "10000000"}),
        (250, 1_400_000, {}),
        linux_only(600, 1_000_000, {"BACKUP_IMPORT_MEMORY_BYTES": str(512 * 1024**2)}),
    ],
    ids=["total", "batch", "memory"],
)
def test_a_small_file_that_unpacks_to_too_much_is_refused(
    tmp_path, monkeypatch, rows, size, settings
):
    archive = oversized_archive(tmp_path, rows, size)
    assert archive.stat().st_size < 1_000_000
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    target = new_brain_name()
    job = run(archive, target)
    assert (job["status"], job["error"]["code"]) == ("failed", "ARCHIVE_TOO_LARGE")
    assert_nothing_left(target)


@pytest.mark.parametrize("stage", ["check", "load"])
def test_an_import_stops_before_the_disk_is_full(monkeypatch, stage):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    _, archive = export(source)
    job_id = new_import(archive, target)
    if stage == "check":
        monkeypatch.setattr(importer, "require_disk_headroom", lambda: None)
        monkeypatch.setattr(importer, "reserved_disk_bytes", lambda: 2**60)
        run_import(job_id)
        assert jobs.read_job(job_id)["error"]["code"] == "ARCHIVE_TOO_LARGE"
    else:
        original = importer._load

        def filling(*args):
            monkeypatch.setattr(jobs, "reserved_disk_bytes", lambda: 2**60)
            original(*args)

        monkeypatch.setattr(importer, "_load", filling)
        run_import(job_id)
        assert jobs.read_job(job_id)["error"]["code"] == "BACKUP_DISK_FULL"
    assert_nothing_left(target)


def test_the_api_passes_the_import_options_on(client):
    url = f"/system/imports?brain_id={new_brain_name()}&skip_spreadsheets=true"
    task = client.post(url, headers=HEADERS, content=b"x").json()
    assert jobs.read_job(task["id"])["options"] == {"reembed": False, "skip_spreadsheets": True}


def test_the_api_limits_and_checks_uploads(client, folder, monkeypatch):
    brain = new_brain_name()
    url = f"/system/imports?brain_id={brain}"
    assert client.post(url, content=b"x").status_code == 401
    assert client.post(url, headers={"BrainPAT": "brain-key"}, content=b"x").status_code == 401
    assert client.post(url, headers=HEADERS).status_code == 422
    assert client.post("/system/imports", headers=HEADERS, content=b"x").status_code == 422
    monkeypatch.setenv("BACKUP_MAX_UPLOAD_BYTES", "10")
    assert client.post(url, headers=HEADERS, content=b"x" * 11).status_code == 413
    streamed = client.post(url, headers=HEADERS, content=(b"xxxx" for _ in range(3)))
    assert streamed.status_code == 413
    assert not list((folder / "uploads").iterdir())
    assert jobs.list_jobs() == []
