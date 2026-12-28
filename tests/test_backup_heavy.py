from __future__ import annotations

import json
import os
import shutil
from contextlib import contextmanager
from datetime import datetime
from unittest.mock import patch

import pytest

from src.config import config
from src.constants.data import Observation, StructuredData, TextChunk
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.constants.kg import Node, Predicate
from src.core.backups import importer, jobs
from src.core.backups.backup_creator import ARCHIVE_NAME, run_export
from src.core.backups.importer import UPLOAD_NAME, run_import
from backup_test_helpers import (
    clients,
    dump_tables,
    execute,
    new_brain_name,
    postgres_available,
    seed_brain,
)

pytestmark = pytest.mark.skipif(
    os.getenv("BACKUP_TEST_HEAVY") != "1" or not postgres_available(),
    reason="set BACKUP_TEST_HEAVY=1 and point MONGO_*, NEO4J_* and MILVUS_* at disposable servers",
)
HEAVY = os.getenv("BACKUP_TEST_HEAVY_BRAIN") or "neo4j"


@contextmanager
def heavy_profile():
    from src.core import instances
    from src.lib.milvus.client import _milvus_client
    from src.lib.mongo.client import _mongo_client
    from src.lib.neo4j.client import _neo4j_client

    with (
        patch.object(config, "data_db", "mongo"),
        patch.object(config, "graph_db", "neo4j"),
        patch.object(config, "vector_db", "milvus"),
        patch.object(instances.data_adapter, "data", _mongo_client),
        patch.object(instances.graph_adapter, "graph", _neo4j_client),
        patch.object(instances.vector_store_adapter, "vector_store", _milvus_client),
    ):
        yield _mongo_client, _neo4j_client, _milvus_client


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKUPS_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def heavy():
    with heavy_profile() as stores:
        importer._lifecycle().delete(HEAVY)
        stores[0].get_collection("brain_imports", config.mongo.system_database).delete_many({})
    yield stores
    with heavy_profile():
        importer._lifecycle().delete(HEAVY)


def export(brain):
    job = jobs.create_job("export", brain)
    run_export(job["id"])
    job = jobs.read_job(job["id"])
    assert job["status"] == "completed", job["error"]
    return job["result"], jobs.job_folder(job["id"]) / ARCHIVE_NAME


def run(archive, brain, **options):
    job = jobs.create_job("import", brain, **options)
    work = jobs.job_folder(job["id"]) / "work"
    work.mkdir()
    shutil.copy(archive, work / UPLOAD_NAME)
    run_import(job["id"])
    return jobs.read_job(job["id"])


def digests(folder, archive):
    from brain_archive import Repository

    repository = Repository(folder / f"check-{len(list(folder.iterdir()))}")
    manifest = repository.manifest(repository.unpack(archive))
    return manifest, {s["name"]: s["digest"] for s in manifest["streams"] if s["count"]}


def seed_odd_records(brain):
    execute(
        brain,
        """
        INSERT INTO data_text_chunks (id, text, metadata, inserted_at, document) VALUES
            ('odd-1', NULL, NULL, '2026-03-04T05:06:07.891011+09', '{}'),
            ('odd-2', 'column', 'null', now(), '{"id": "other", "_id": 3, "$ref": "a", "$id": 1, "a.b": 100000000000000000000}'),
            ('odd-3', '', '{"a": 1.0, "$type": "x"}', now(), '{"id": "odd-3", "metadata": {"a": 1}}');
        INSERT INTO data_structured_data (id, data, types, metadata, document) VALUES
            ('odd-1', NULL, NULL, NULL, '{"types": ["a"]}');
        INSERT INTO data_kg_changes (id, type, change, document) VALUES ('odd-1', 'x', '{"a": 1}', '{"type": "x"}');
        INSERT INTO kg_nodes (uuid, data) VALUES
            ('odd-1', '{"labels": ["Z", "a b"], "v_id": 42, "deep": {"a": [1, null]}}'),
            ('odd-2', '{"name": "No labels", "labels": []}');
        INSERT INTO kg_relationships VALUES
            ('odd-1', 'X', 'missing', 'ada', '{"v_id": 42}'),
            ('odd-2', 'works at', 'ada', 'odd-2', '{"properties": {"blank": "", "deep": {"a": 1.0}}}');
        INSERT INTO vectors_nodes VALUES (12, 'mismatch', '[1e-30,2,3.4028235e38]',
            '{"uuid": 3, "id": 7, "embeddings": 1, "$x": 100000000000000000000}');
        """,
    )


def test_a_brain_moves_to_the_heavy_profile_and_back_without_a_difference(heavy, folder):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source, passages=40)
    seed_odd_records(source)
    _, first = export(source)
    with heavy_profile():
        job = run(first, HEAVY)
        assert job["status"] == "completed", job["error"]
        result, second = export(HEAVY)
    job = run(second, target)
    assert job["status"] == "completed", job["error"]
    assert dump_tables(target) == dump_tables(source)
    manifest, moved = digests(folder, second)
    assert moved == digests(folder, first)[1]
    assert manifest["consistency"]["level"] == "fenced"
    assert manifest["source"]["profile"] == "heavy"
    assert [item["name"] for item in result["excluded"]] == ["access key"]


def seed_heavy(stores, brain=HEAVY):
    data, graph, vectors = stores
    data.create_brain(brain)
    moment = datetime(2026, 1, 2, 3, 4, 5, 678901)
    data.save_text_chunk(
        TextChunk(id="c1", text="café ☕", metadata={"ratio": 1.0, "n": None}, inserted_at=moment), brain
    )
    data.save_observations(
        [Observation(id="o1", text="Ada travels", resource_id="c1", metadata={}, inserted_at=moment)], brain
    )
    data.save_structured_data(
        StructuredData(id="d1", data={"rows": [1, 2.5]}, types=["table"], metadata={}, inserted_at=moment), brain
    )
    ids = {}
    for store, identity, metadata in (
        ("nodes", "node:ada", {"uuid": "ada", "name": "Ada", "labels": ["PERSON"]}),
        ("nodes", "node:town", {"uuid": "town", "name": "Town", "labels": ["PLACE"]}),
        ("relationships", "rel:visit", {"uuid": "visit", "node_ids": ["ada", "town"], "predicate": "VISITED"}),
        ("data", "chunk-vector", {"resource_id": "c1"}),
    ):
        embedding = [0.1, 0.2, 0.3][: EMBEDDING_STORES_SIZES[store]]
        ids[identity] = vectors.add_vectors(
            [Vector(id=identity, embeddings=embedding, metadata=metadata)], store, brain
        )[0]
    ada = Node(
        uuid="ada", name="Ada", labels=["PERSON"], description="A mathematician",
        properties={"v_id": ids["node:ada"], "aliases": ["A. L."]}, metadata={"k": {"deep": [1, 2]}},
        happened_at="2026-01-02T03:04:05Z", polarity="positive",
    )
    town = Node(uuid="town", name="Town", labels=["PLACE"], properties={"v_id": ids["node:town"]})
    visit = Predicate(
        uuid="visit", name="VISITED", description="Ada visited Town", amount=2.5,
        properties={"v_id": ids["rel:visit"], "valid_from": "2026-01-02"},
    )
    graph.add_nodes([ada, town], brain)
    graph.add_relationship(ada, visit, town, brain)


def test_a_heavy_brain_moves_to_the_light_profile_and_works_there(heavy, folder):
    target = new_brain_name()
    with heavy_profile():
        seed_heavy(heavy)
        heavy[0].get_collection("conflict_scan_state", HEAVY).insert_one({"id": "x"})
        heavy[0].get_collection("plugin_notes", HEAVY).insert_one({"id": "x"})
        heavy[0].get_collection("text_chunks", HEAVY).insert_one(
            {**heavy[0].get_collection("text_chunks", HEAVY).find_one({}, {"_id": 0}), "text": "newer"}
        )
        result, archive = export(HEAVY)
    assert {(e["name"], e["reason"], e.get("count")) for e in result["excluded"]} == {
        ("access key", "secret", None),
        ("conflict_scan_state", "operational", 1),
        ("plugin_notes", "unsupported", 1),
        ("text_chunks older copies", "unsupported", 1),
    }
    assert result["orphan_vectors"] == dict.fromkeys(result["orphan_vectors"], 0)
    job = run(archive, target)
    assert job["status"] == "completed", job["error"]
    data, graph, vectors = clients()
    chunk = data.get_text_chunks_by_ids(["c1"], brain_id=target)[0][0]
    assert (chunk.text, chunk.metadata) == ("newer", {"ratio": 1.0, "n": None})
    hits = vectors.search_vectors([0.1, 0.2, 0.3], target, "nodes", 5)
    assert {hit.metadata["uuid"] for hit in hits} == {"ada", "town"}
    stored = dict(execute(target, "SELECT uuid, data FROM kg_nodes"))
    assert vectors.get_by_ids([str(stored["ada"]["v_id"])], "nodes", target)[0].metadata["name"] == "Ada"
    assert stored["ada"]["metadata"] == {"k": {"deep": [1, 2]}}
    _, again = export(target)
    assert digests(folder, again)[1] == digests(folder, archive)[1]


def test_a_restored_heavy_brain_equals_the_original_and_shows_nothing_extra(heavy, folder):
    source = new_brain_name()
    seed_brain(source)
    seed_odd_records(source)
    _, archive = export(source)
    data, graph, vectors = heavy
    with heavy_profile():
        assert run(archive, HEAVY)["status"] == "completed"
        assert [brain.name_key for brain in data.get_brains_list()].count(HEAVY) == 1
        labels = {
            label
            for row in graph.driver.execute_query("MATCH (n) UNWIND labels(n) AS l RETURN l", database_=HEAVY).records
            for label in row
        }
        indexes = {
            row["name"] for row in graph.driver.execute_query("SHOW INDEXES YIELD name", database_=HEAVY).records
        }
        assert "BRAINAPI_IMPORT" not in labels and "brainapi_import_uuid" not in indexes
        assert any(name.endswith("_uuid") for name in indexes)
        everything = json.dumps(
            [
                [hit.metadata for hit in vectors.search_vectors([0.1, 0.2, 0.3], HEAVY, "nodes", 50)],
                [
                    row["p"]
                    for row in graph.driver.execute_query("MATCH (n) RETURN properties(n) AS p", database_=HEAVY).records
                ],
            ],
            default=str,
        )
        assert "ada" in everything and '"stored"' not in everything
        _, first = export(HEAVY)
        importer._lifecycle().delete(HEAVY)
        assert run(first, HEAVY)["status"] == "completed"
        _, second = export(HEAVY)
    assert digests(folder, first)[1] == digests(folder, second)[1] == digests(folder, archive)[1]


def test_edits_after_an_import_are_exported(heavy, folder):
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source)
    seed_odd_records(source)
    _, archive = export(source)
    with heavy_profile():
        assert run(archive, HEAVY)["status"] == "completed"
        heavy[0].mark_text_chunks_superseded(["chunk-1-0", "odd-1"], "2026-05-05", HEAVY)
        heavy[1].driver.execute_query(
            "MATCH (n {uuid: 'odd-1'}) SET n.description = 'edited'", database_=HEAVY
        )
        heavy[1].driver.execute_query("MATCH ()-[r {uuid: 'odd-2'}]->() DELETE r", database_=HEAVY)
        _, edited = export(HEAVY)
    assert run(edited, target)["status"] == "completed"
    chunks = dict(execute(target, "SELECT id, document FROM data_text_chunks"))
    assert chunks["odd-1"]["metadata"]["superseded_at"] == "2026-05-05"
    assert chunks["chunk-1-0"]["metadata"]["superseded_at"] == "2026-05-05"
    nodes = dict(execute(target, "SELECT uuid, data FROM kg_nodes"))
    assert nodes["odd-1"]["description"] == "edited"
    assert {row[0] for row in execute(target, "SELECT uuid FROM kg_relationships")} == {"visit", "odd-1"}


def test_spreadsheets_are_only_left_out_on_request(heavy):
    from src.services.api.routes.spreadsheets import SCHEMA

    source = new_brain_name()
    seed_brain(source)
    execute(source, SCHEMA)
    _, empty = export(source)
    execute(source, "INSERT INTO spreadsheets (id, filename, sheets) VALUES (gen_random_uuid(), 'a.xlsx', '[]')")
    _, archive = export(source)
    with heavy_profile():
        job = run(archive, HEAVY)
        assert job["error"]["code"] == "SPREADSHEETS_UNSUPPORTED"
        assert job["error"]["details"] == {"spreadsheets": 1}
        job = run(archive, HEAVY, skip_spreadsheets=True)
        assert job["status"] == "completed", job["error"]
        assert job["result"]["left_out"] == [{"name": "spreadsheets", "count": 1}]
        importer._lifecycle().delete(HEAVY)
        job = run(empty, HEAVY)
        assert job["status"] == "completed", job["error"]
        assert job["result"]["left_out"] == []


@pytest.mark.parametrize("step", ["_load", "_compare"])
def test_a_failed_heavy_import_leaves_nothing_behind(heavy, step):
    from src.core.backups import heavy_storage

    source = new_brain_name()
    seed_brain(source)
    _, archive = export(source)
    original = getattr(importer, step)

    def fail(*arguments):
        original(*arguments)
        assert HEAVY not in [brain.name_key for brain in heavy[0].get_brains_list()]
        assert heavy_storage.name_in_use(HEAVY)
        raise RuntimeError("stopped")

    with heavy_profile():
        with patch.object(importer, step, fail):
            assert run(archive, HEAVY)["error"]["code"] == "BACKUP_FAILED"
        assert not heavy_storage.name_in_use(HEAVY)
        assert not heavy_storage.pending_imports()
        assert run(archive, HEAVY)["status"] == "completed"
        assert run(archive, HEAVY)["error"]["code"] == "BRAIN_ALREADY_EXISTS"
        assert run(archive, HEAVY.upper())["error"]["code"] == "BRAIN_ALREADY_EXISTS"


def test_an_abandoned_heavy_import_is_removed(heavy):
    from src.core.backups import heavy_storage

    with heavy_profile():
        heavy_storage.begin_import(HEAVY, "0" * 32)
        seed_heavy(heavy)
        importer.remove_abandoned_imports()
        assert not heavy_storage.pending_imports()
        assert not heavy_storage.name_in_use(HEAVY)


def test_a_process_that_knew_the_deleted_brain_can_write_to_a_new_one(heavy):
    from src.lib.milvus.client import MilvusClient

    def write(client):
        client.add_vectors([Vector(id="a", embeddings=[0.1, 0.2, 0.3], metadata={})], "nodes", HEAVY)

    other = MilvusClient()
    write(other)
    heavy[2].clear_brain_data(HEAVY)
    write(other)
    heavy[2].clear_brain_data(HEAVY)
    write(heavy[2])
    rows = heavy[2]._get_client(HEAVY).query(
        "nodes", filter="", output_fields=["count(*)"], consistency_level="Strong"
    )
    assert rows[0]["count(*)"] == 1


def test_every_pipeline_collection_is_classified():
    from src.core.backups.heavy_storage import OPERATIONAL_COLLECTIONS
    from src.core.saving.pipeline_store import NAMES

    assert NAMES <= OPERATIONAL_COLLECTIONS


def test_an_offsite_backup_of_a_heavy_brain_sends_only_changes_and_restores(heavy, folder, monkeypatch):
    import httpx

    from src.core.backups import offsite
    from test_backup_offsite import FakeStorage, back_up

    storage = FakeStorage()
    monkeypatch.setattr(
        offsite, "open_client", lambda: httpx.Client(transport=httpx.MockTransport(storage))
    )
    source, target = new_brain_name(), new_brain_name()
    seed_brain(source, passages=40)
    _, archive = export(source)
    with heavy_profile() as (data, _, _):
        assert run(archive, HEAVY)["status"] == "completed"
        first = back_up(HEAVY)
        assert first["status"] == "completed", first["error"]
        sent = {path for path in storage.uploads if path.startswith("objects/")}
        same = back_up(HEAVY)
        assert same["status"] == "completed", same["error"]
        assert {path for path in storage.uploads if path.startswith("objects/")} == sent
        data.save_text_chunk(
            TextChunk(id="added", text="new", metadata={}, inserted_at=datetime(2026, 1, 2)), HEAVY
        )
        changed = back_up(HEAVY)
        assert changed["status"] == "completed", changed["error"]
        assert len({p for p in storage.uploads if p.startswith("objects/")} - sent) == 1
        _, expected = export(HEAVY)
    copy = storage.open(folder / "copy")
    copy.verify(changed["result"]["snapshot"])
    packed = folder / "restored.brain"
    copy.pack(changed["result"]["members"][0]["snapshot"], packed)
    assert digests(folder, packed)[1] == digests(folder, expected)[1]
    job = run(packed, target)
    assert job["status"] == "completed", job["error"]
