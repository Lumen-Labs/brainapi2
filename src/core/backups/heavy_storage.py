from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from itertools import islice
from typing import Any, Iterable, Iterator

from pymongo import InsertOne

from src.config import config
from src.core.backups.originals import read_unattached, unattached
from src.core.backups.storage import BrainExistsError, PendingImport
from src.lib.milvus.backup_codec import vector_from_milvus, vector_to_milvus
from src.lib.milvus.client import _milvus_client
from src.lib.mongo.backup_codec import COLLECTIONS, document_from_mongo, document_to_mongo
from src.lib.mongo.client import IMPORTS_COLLECTION, _mongo_client
from src.lib.neo4j.backup_codec import (
    edge_from_neo4j,
    edge_to_neo4j,
    node_from_neo4j,
    node_to_neo4j,
)
from src.lib.neo4j.client import _neo4j_client
from src.lib.postgresql.backup_codec import VECTOR_OWNERS, reference_values, vector_record_id

NAME = "heavy"
CONSISTENCY = "fenced"
UNSUPPORTED_STREAMS = frozenset({"spreadsheets", "spreadsheet_rows"})
LOAD_ORDER = (
    *(item.stream for item in COLLECTIONS.values()),
    *(f"vectors.{store}" for store in VECTOR_OWNERS),
    "nodes",
    "edges",
)
ORIGINALS = "archive_originals"
OPERATIONAL_COLLECTIONS = {
    "conflict_scan_state",
    "ingest_group_credits",
    "ingest_group_meters",
    "ingest_manifests",
    "ingest_sections",
    "ingest_runs",
    "ingest_access_gates",
    "ingest_staged_inputs",
    "ingest_staged_outputs",
    "ingest_graph_touches",
    "pipeline_usage_events",
    "ingest_effects",
    "source_pages",
    "source_changes",
}
LOADING_LABEL = "BRAINAPI_IMPORT"
BATCH = 1000
VECTOR_BATCH = 200


def _batches(rows: Iterable, size: int = BATCH) -> Iterator[list]:
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


def _imports() -> Any:
    return _mongo_client.get_collection(IMPORTS_COLLECTION, config.mongo.system_database)


def _brains() -> Any:
    return _mongo_client.get_collection("brains", config.mongo.system_database)


def _database(brain_id: str) -> Any:
    return _mongo_client.get_database(brain_id)


def _cypher(brain_id: str, query: str, **parameters: Any) -> list:
    return _neo4j_client.driver.execute_query(
        query, parameters_=parameters, database_=brain_id
    ).records


def _milvus_databases() -> set[str]:
    return set(_milvus_client._get_default_client().list_databases())


def _vector_count(client: Any, collection: str) -> int:
    client.load_collection(collection)
    rows = client.query(
        collection, filter="", output_fields=["count(*)"], consistency_level="Strong"
    )
    return int(rows[0]["count(*)"])


def name_in_use(brain_id: str) -> bool:
    from src.core.instances import data_adapter

    if data_adapter.get_brain(name_key=brain_id) or any(
        brain.name_key.lower() == brain_id.lower() for brain in data_adapter.get_brains_list()
    ):
        return True
    for name in _mongo_client.client.list_database_names():
        if name.lower() == brain_id.lower() and any(
            _database(name)[collection].find_one({}, {"_id": 1})
            for collection in _database(name).list_collection_names()
        ):
            return True
    if _neo4j_client._verify_database_accessible(brain_id) and _cypher(
        brain_id, "MATCH (n) RETURN 1 LIMIT 1"
    ):
        return True
    if brain_id not in _milvus_databases():
        return False
    client = _milvus_client._get_client(brain_id)
    return any(_vector_count(client, name) for name in client.list_collections())


def begin_import(brain_id: str, job_id: str) -> PendingImport:
    _imports().replace_one({"_id": brain_id}, {"job_id": job_id}, upsert=True)
    return PendingImport(brain_id, job_id)


def finish_import(brain_id: str) -> None:
    _imports().delete_one({"_id": brain_id})


def forget_import(brain_id: str) -> None:
    finish_import(brain_id)


def pending_imports() -> list[PendingImport]:
    return [PendingImport(row["_id"], row["job_id"]) for row in _imports().find()]


def create_brain(brain_id: str, settings: dict) -> None:
    from bson import ObjectId

    brain = _mongo_client.create_brain(brain_id)
    same_name = {"name_key": {"$regex": f"^{brain_id}$", "$options": "i"}}
    if _brains().count_documents(same_name) > 1:
        _brains().delete_one({"_id": ObjectId(brain.id)})
        raise BrainExistsError(brain_id)
    _mongo_client.update_brain_settings(brain_id, conflict_detect=settings["conflict_detect"])


class HeavySnapshot:
    def __init__(self, brain_id: str) -> None:
        self.brain_id = brain_id
        self.database = _database(brain_id)
        self.has_graph = _neo4j_client._verify_database_accessible(brain_id)
        self.vectors = (
            _milvus_client._get_client(brain_id) if brain_id in _milvus_databases() else None
        )
        self.excluded: list[dict[str, Any]] = []
        self.dimensions: dict[str, int] = {}
        self.vector_counts: dict[str, int] = {}
        self.graph_records = 0
        self._inspect_documents()
        if self.has_graph:
            self._inspect_graph()
        if self.vectors:
            self._inspect_vectors()

    def _exclude(self, name: str, reason: str, count: int) -> None:
        if count:
            self.excluded.append({"name": name, "reason": reason, "count": count})

    def _inspect_documents(self) -> None:
        for name in sorted(self.database.list_collection_names()):
            if name == ORIGINALS or name.startswith("system."):
                continue
            collection = self.database[name]
            if name not in COLLECTIONS:
                reason = "operational" if name in OPERATIONAL_COLLECTIONS else "unsupported"
                self._exclude(name, reason, collection.count_documents({}))
                continue
            unnamed = {"id": {"$not": {"$type": "string"}}}
            self._exclude(
                f"{name} without an ID", "unsupported", collection.count_documents(unnamed)
            )
            repeated = collection.aggregate(
                [
                    {"$match": {"id": {"$type": "string"}}},
                    {"$group": {"_id": "$id", "copies": {"$sum": 1}}},
                    {"$match": {"copies": {"$gt": 1}}},
                    {"$group": {"_id": None, "extra": {"$sum": {"$subtract": ["$copies", 1]}}}},
                ],
                allowDiskUse=True,
            )
            self._exclude(
                f"{name} older copies", "unsupported", sum(row["extra"] for row in repeated)
            )

    def _inspect_graph(self) -> None:
        nodes = _cypher(
            self.brain_id,
            "MATCH (n) RETURN count(n) AS total, count(n.uuid) AS named, "
            "count(DISTINCT n.uuid) AS distinct_ids",
        )[0]
        edges = _cypher(
            self.brain_id,
            "MATCH (a)-[r]->(b) WHERE type(r) <> 'HUB_BRIDGE' "
            "WITH r.uuid AS uuid, a.uuid IS NOT NULL AND b.uuid IS NOT NULL AS usable "
            "RETURN count(*) AS total, "
            "count(CASE WHEN usable THEN uuid END) AS named, "
            "count(DISTINCT CASE WHEN usable THEN uuid END) AS distinct_ids",
        )[0]
        bridges = _cypher(
            self.brain_id,
            "MATCH ()-[r]->() WHERE type(r) = 'HUB_BRIDGE' RETURN count(r) AS total",
        )[0]
        self.graph_records = nodes["total"] + edges["total"]
        self._exclude("hub bridges", "derived", bridges["total"])
        for name, found in (("nodes", nodes), ("relationships", edges)):
            self._exclude(f"{name} without an ID", "unsupported", found["total"] - found["named"])
            self._exclude(
                f"{name} with a repeated ID",
                "unsupported",
                found["named"] - found["distinct_ids"],
            )

    def _inspect_vectors(self) -> None:
        for name in sorted(self.vectors.list_collections()):
            count = _vector_count(self.vectors, name)
            if name not in VECTOR_OWNERS:
                self._exclude(f"vectors.{name}", "unsupported", count)
                continue
            self.vector_counts[name] = count
            self.dimensions[name] = _milvus_client.vector_dimension(name, self.brain_id)

    def database_bytes(self) -> int:
        documents = int(self.database.command("dbStats")["dataSize"])
        vectors = sum(
            count * (4 * self.dimensions[store] + 1024)
            for store, count in self.vector_counts.items()
        )
        return documents + vectors + 2048 * self.graph_records

    def _originals(self, stream: str, identities: Iterable[str]) -> dict[str, dict]:
        keys = [f"{stream}:{identity}" for identity in identities]
        rows = self.database[ORIGINALS].find({"_id": {"$in": keys}})
        return {row["_id"].removeprefix(f"{stream}:"): row for row in rows}

    def _documents(self, name: str) -> Iterator[dict]:
        table = COLLECTIONS[name]
        collection = self.database[name]
        repeated = {
            row["_id"]: row["latest"]
            for row in collection.aggregate(
                [
                    {"$match": {"id": {"$type": "string"}}},
                    {"$group": {"_id": "$id", "copies": {"$sum": 1}, "latest": {"$max": "$_id"}}},
                    {"$match": {"copies": {"$gt": 1}}},
                ],
                allowDiskUse=True,
            )
        }
        rows = collection.find({"id": {"$type": "string"}}).batch_size(BATCH)
        for batch in _batches(rows):
            originals = self._originals(table.stream, (row["id"] for row in batch))
            for row in batch:
                if repeated.get(row["id"], row["_id"]) == row["_id"]:
                    yield document_from_mongo(table, row, originals.get(row["id"]))

    def _resolve(self, properties: Iterable[dict], stores: tuple[str, ...]) -> dict:
        numbers = sorted(
            {number for data in properties for _, number, _ in reference_values(data)}
        )
        resolved: dict[int, tuple[str, str]] = {}
        for store in stores:
            if not numbers or store not in self.dimensions:
                continue
            for row in self.vectors.query(
                store, ids=numbers, output_fields=["uuid"], consistency_level="Strong"
            ):
                identity = vector_record_id(int(row["id"]), str(row.get("uuid") or ""))
                resolved.setdefault(int(row["id"]), (f"vectors.{store}", identity))
        return resolved

    def _graph(self, query: str) -> Iterator[list]:
        with _neo4j_client.driver.session(
            database=self.brain_id, default_access_mode="READ", fetch_size=BATCH
        ) as session:
            yield from _batches(session.run(query))

    def _nodes(self) -> Iterator[dict]:
        seen: set[str] = set()
        for batch in self._graph(
            "MATCH (n) WHERE n.uuid IS NOT NULL "
            "RETURN n.uuid AS uuid, labels(n) AS labels, properties(n) AS stored"
        ):
            resolved = self._resolve((row["stored"] for row in batch), ("nodes",))
            originals = self._originals("nodes", (row["uuid"] for row in batch))
            for row in batch:
                if row["uuid"] in seen:
                    continue
                seen.add(row["uuid"])
                yield node_from_neo4j(
                    row["labels"], row["stored"], resolved, originals.get(row["uuid"])
                )

    def _edges(self) -> Iterator[dict]:
        seen: set[str] = set()
        for batch in self._graph(
            "MATCH (a)-[r]->(b) WHERE type(r) <> 'HUB_BRIDGE' AND r.uuid IS NOT NULL "
            "AND a.uuid IS NOT NULL AND b.uuid IS NOT NULL "
            "RETURN r.uuid AS uuid, type(r) AS type, a.uuid AS source, b.uuid AS target, "
            "properties(r) AS stored"
        ):
            resolved = self._resolve(
                (row["stored"] for row in batch), ("relationships", "nodes")
            )
            originals = self._originals("edges", (row["uuid"] for row in batch))
            for row in batch:
                if row["uuid"] in seen:
                    continue
                seen.add(row["uuid"])
                yield edge_from_neo4j(
                    row["type"],
                    row["source"],
                    row["target"],
                    row["stored"],
                    resolved,
                    originals.get(row["uuid"]),
                )
        for row in self.database[ORIGINALS].find({"unattached": True}):
            record = read_unattached(row)
            if record["id"] not in seen:
                yield record

    def _vectors(self, store: str) -> Iterator[dict]:
        iterator = self.vectors.query_iterator(
            collection_name=store,
            batch_size=VECTOR_BATCH,
            filter="id >= 0",
            output_fields=["embeddings", "$meta"],
            consistency_level="Strong",
        )
        try:
            while batch := iterator.next():
                originals = self._originals(
                    f"vectors.{store}", (str(row["id"]) for row in batch)
                )
                for row in batch:
                    yield vector_from_milvus(store, row, originals.get(str(row["id"])))
        finally:
            iterator.close()

    def streams(self) -> dict[str, tuple[str, Any]]:
        found = {
            item.stream: (item.kind, partial(self._documents, name))
            for name, item in COLLECTIONS.items()
        }
        if self.has_graph:
            found["nodes"] = ("nodes", self._nodes)
            found["edges"] = ("edges", self._edges)
        for store in self.dimensions:
            found[f"vectors.{store}"] = ("vectors", partial(self._vectors, store))
        return found


@contextmanager
def open_snapshot(brain_id: str) -> Iterator[HeavySnapshot]:
    yield HeavySnapshot(brain_id)


class HeavyLoader:
    def __init__(self, brain_id: str) -> None:
        self.brain_id = brain_id
        self.database = _database(brain_id)

    def _keep(self, stream: str, originals: list[tuple[str, dict | None]]) -> None:
        rows = [
            InsertOne({**original, "_id": f"{stream}:{identity}"})
            for identity, original in originals
            if original
        ]
        if rows:
            self.database[ORIGINALS].bulk_write(rows, ordered=False)

    def load(self, stream: str, records: Iterable[dict]) -> None:
        for name, table in COLLECTIONS.items():
            if table.stream == stream:
                return self._load_documents(name, records)
        if stream == "nodes":
            return self._load_nodes(records)
        if stream == "edges":
            return self._load_edges(records)
        return self._load_vectors(stream.removeprefix("vectors."), records)

    def _load_documents(self, name: str, records: Iterable[dict]) -> None:
        table = COLLECTIONS[name]
        for batch in _batches(records):
            converted = [document_to_mongo(table, record) for record in batch]
            self.database[name].insert_many([document for document, _ in converted])
            self._keep(
                table.stream,
                [(document["id"], original) for document, original in converted],
            )

    def _load_vectors(self, store: str, records: Iterable[dict]) -> None:
        _milvus_client._ensure_store(store, self.brain_id)
        client = _milvus_client._get_client(self.brain_id)
        for batch in _batches(records, VECTOR_BATCH):
            converted = [vector_to_milvus(store, record) for record in batch]
            client.upsert(store, [row for row, _ in converted])
            self._keep(
                f"vectors.{store}", [(str(row["id"]), original) for row, original in converted]
            )

    def _load_nodes(self, records: Iterable[dict]) -> None:
        for batch in _batches(records):
            groups: dict[tuple[str, ...], list[dict]] = {}
            originals = []
            for record in batch:
                labels, stored, original = node_to_neo4j(record)
                groups.setdefault(tuple(labels), []).append(stored)
                originals.append((record["id"], original))
            for labels, rows in groups.items():
                names = _neo4j_client._quoted_labels([*labels, LOADING_LABEL])
                _cypher(
                    self.brain_id,
                    "UNWIND $rows AS row CREATE (n:" + names + ") SET n = row",
                    rows=rows,
                )
            self._keep("nodes", originals)

    def _load_edges(self, records: Iterable[dict]) -> None:
        for batch in _batches(records):
            groups: dict[str, list[dict]] = {}
            converted = {}
            for record in batch:
                name, stored, original = edge_to_neo4j(record)
                converted[record["id"]] = (record, original)
                groups.setdefault(name, []).append(
                    {"source": record["source"], "target": record["target"], "stored": stored}
                )
            created: set[str] = set()
            for name, rows in groups.items():
                found = _cypher(
                    self.brain_id,
                    "UNWIND $rows AS row "
                    "MATCH (a:BRAINAPI_IMPORT {uuid: row.source}) "
                    "MATCH (b:BRAINAPI_IMPORT {uuid: row.target}) "
                    "CREATE (a)-[r:" + _neo4j_client._quoted_rel_type(name) + "]->(b) "
                    "SET r = row.stored RETURN r.uuid AS uuid",
                    rows=rows,
                )
                created |= {row["uuid"] for row in found}
            self._keep(
                "edges",
                [
                    (identity, original if identity in created else unattached(record))
                    for identity, (record, original) in converted.items()
                ],
            )


@contextmanager
def open_loader(brain_id: str, streams: set[str]) -> Iterator[HeavyLoader]:
    _neo4j_client.ensure_database(brain_id)
    if "conflicts" in streams:
        _mongo_client._conflicts_ready.discard(brain_id)
        _mongo_client._ensure_conflict_indexes(brain_id)
    _milvus_client._forget_stores(brain_id)
    _cypher(
        brain_id,
        "CREATE RANGE INDEX brainapi_import_uuid IF NOT EXISTS "
        "FOR (n:BRAINAPI_IMPORT) ON (n.uuid)",
    )
    _cypher(brain_id, "CALL db.awaitIndexes(300)")
    try:
        yield HeavyLoader(brain_id)
    finally:
        _remove_loading_label(brain_id)


def _remove_loading_label(brain_id: str) -> None:
    while _cypher(
        brain_id,
        "MATCH (n:BRAINAPI_IMPORT) WITH n LIMIT 10000 REMOVE n:BRAINAPI_IMPORT "
        "RETURN count(n) AS changed",
    )[0]["changed"]:
        pass
    _cypher(brain_id, "DROP INDEX brainapi_import_uuid IF EXISTS")


def build_indexes(brain_id: str) -> None:
    from src.lib.neo4j import client as neo4j

    with neo4j._uuid_constraint_lock:
        neo4j._UUID_CONSTRAINT_READY.discard(brain_id)
    _neo4j_client._mark_validity_indexes_stale(brain_id)
    _neo4j_client._ensure_graph_indexes(brain_id)
    _neo4j_client.rebuild_hub_bridge_index(brain_id)
