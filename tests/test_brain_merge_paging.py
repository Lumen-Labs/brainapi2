from __future__ import annotations

import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("BRAINPAT_TOKEN", "test-token")
os.environ.setdefault("EMBEDDING_NODES_DIMENSION", "3")
os.environ.setdefault("EMBEDDING_TRIPLETS_DIMENSION", "3")
os.environ.setdefault("EMBEDDING_OBSERVATIONS_DIMENSION", "3")
os.environ.setdefault("EMBEDDING_DATA_DIMENSION", "3")
os.environ.setdefault("EMBEDDING_RELATIONSHIPS_DIMENSION", "3")

from src.adapters.data import DataAdapter
from src.adapters.embeddings import VectorStoreAdapter
from src.adapters.graph import GraphAdapter
from src.constants.embeddings import Vector
from src.lib.milvus.client import MilvusClient, string_to_int64
from src.lib.neo4j.client import Neo4jClient
from src.lib.postgresql.data import PostgreSQLDataClient
from src.lib.postgresql.graph_store import PostgreSQLGraphStore
from src.lib.postgresql.networkx_client import NetworkXGraphClient
from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient
from src.services.brain_merge.paging import collect_pages


def test_collect_pages_reads_every_row_in_order():
    def fetch(*, limit, offset):
        return list(range(10))[offset : offset + limit]

    assert collect_pages(fetch, 3) == list(range(10))
    assert collect_pages(lambda **kwargs: [], 4) == []


class _Cursor:
    def __init__(self, statements: list, rows):
        self.statements = statements
        self.rows = rows
        self.sql = ""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self.sql = " ".join(sql.split())
        self.statements.append((self.sql, params))

    def fetchall(self):
        if "kg_relationships" in self.sql:
            return []
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _Connection:
    def __init__(self, statements: list, rows):
        self.statements = statements
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self, cursor_factory=None):
        return _Cursor(self.statements, self.rows)


def test_postgres_graph_pages_are_ordered_by_uuid():
    statements = []
    store = PostgreSQLGraphStore.__new__(PostgreSQLGraphStore)
    store._ensure_brain_schema = lambda brain_id: None

    @contextmanager
    def connection(brain_id):
        yield _Connection(
            statements,
            [
                {
                    "uuid": "n1",
                    "data": {
                        "name": "Ada",
                        "labels": ["person"],
                        "description": "scientist",
                    },
                }
            ],
        )

    store._connection = connection
    nodes = store.page_nodes("alpha", limit=2, offset=4)
    relationships = store.page_relationships("alpha", limit=2, offset=4)

    assert nodes[0].name == "Ada"
    assert relationships == []
    assert all("ORDER BY uuid" in sql for sql, _ in statements)
    assert statements[0][1] == (2, 4)


def test_networkx_and_graph_adapter_delegate_paging():
    seen = []

    class Store:
        def page_nodes(self, brain_id, *, limit, offset):
            seen.append(("nodes", brain_id, limit, offset))
            return ["node"]

        def page_relationships(self, brain_id, *, limit, offset):
            seen.append(("relationships", brain_id, limit, offset))
            return ["edge"]

    client = NetworkXGraphClient.__new__(NetworkXGraphClient)
    client._store = Store()
    adapter = GraphAdapter.__new__(GraphAdapter)
    adapter.graph = client

    assert adapter.page_nodes("alpha", limit=5, offset=10) == ["node"]
    assert adapter.page_relationships("alpha", limit=5, offset=10) == ["edge"]
    assert seen == [
        ("nodes", "alpha", 5, 10),
        ("relationships", "alpha", 5, 10),
    ]


def test_neo4j_pages_are_ordered_by_uuid_in_the_brain_database():
    calls = []
    client = Neo4jClient.__new__(Neo4jClient)
    client.ensure_database = lambda brain_id: None

    class Driver:
        def execute_query(self, query, parameters_=None, database_=None):
            calls.append((query, parameters_, database_))
            return SimpleNamespace(records=[])

    client.driver = Driver()
    client.page_nodes("alpha", limit=7, offset=3)
    client.page_relationships("alpha", limit=7, offset=3)

    node_query, node_params, node_db = calls[0]
    edge_query, edge_params, edge_db = calls[1]
    assert "ORDER BY n.uuid" in node_query
    assert node_params == {"offset": 3, "limit": 7}
    assert node_db == "alpha"
    assert "ORDER BY r.uuid" in edge_query
    assert edge_params == {"offset": 3, "limit": 7}
    assert edge_db == "alpha"


def test_postgres_documents_are_ordered_by_id():
    statements = []
    client = PostgreSQLDataClient.__new__(PostgreSQLDataClient)

    @contextmanager
    def connection(brain_id):
        yield _Connection(statements, [])

    client._brain_connection = connection
    assert client.page_text_chunks("alpha", limit=8, offset=2) == []
    sql, params = statements[0]
    assert "FROM data_text_chunks" in sql
    assert "ORDER BY id" in sql
    assert params == (8, 2)


def test_postgres_vectors_are_ordered_by_uuid():
    statements = []
    client = PostgreSQLVectorStoreClient.__new__(PostgreSQLVectorStoreClient)

    class Cursor(_Cursor):
        def __init__(self, statements):
            super().__init__(statements, [])
            self.calls = 0

        def execute(self, sql, params=None):
            super().execute(sql, params)
            self.calls += 1

        def fetchone(self):
            return {"rel": "vectors_nodes"}

    class Connection(_Connection):
        def cursor(self, cursor_factory=None):
            return Cursor(self.statements)

    @contextmanager
    def connection(brain_id):
        yield Connection(statements, [])

    client._connection = connection
    assert client.page_vectors("nodes", "alpha", limit=6, offset=1) == []
    sql, params = statements[-1]
    assert "ORDER BY uuid" in sql
    assert params == (6, 1)


class _FakeIterator:
    def __init__(self, batches):
        self.batches = list(batches)
        self.closed = False

    def next(self):
        return self.batches.pop(0) if self.batches else []

    def close(self):
        self.closed = True


def test_milvus_reads_every_batch_of_the_iterator_and_orders_by_uuid():
    iterator = _FakeIterator([
        [{"id": 1, "uuid": "c", "embeddings": [1.0, 0.0, 0.0], "name": "third"}],
        [
            {"id": 2, "uuid": "b", "embeddings": [1.0, 0.0, 0.0], "name": "second"},
            {"id": 3, "uuid": "a", "embeddings": [0.0, 1.0, 0.0], "name": "first"},
        ],
    ])
    calls = []

    class FakeMilvus:
        def has_collection(self, name):
            return True

        def load_collection(self, name):
            return None

        def query_iterator(self, **kwargs):
            calls.append(kwargs)
            return iterator

    client = MilvusClient.__new__(MilvusClient)
    client._get_client = lambda brain_id: FakeMilvus()
    rows = client.all_vectors("nodes", "alpha", 9)

    assert [(row.id, row.metadata) for row in rows] == [
        ("a", {"name": "first", "uuid": "a"}),
        ("b", {"name": "second", "uuid": "b"}),
        ("c", {"name": "third", "uuid": "c"}),
    ]
    assert rows[0].embeddings == [0.0, 1.0, 0.0]
    assert calls[0]["collection_name"] == "nodes"
    assert calls[0]["batch_size"] == 9
    assert calls[0]["output_fields"] == ["embeddings", "$meta"]
    assert iterator.closed


def test_milvus_lists_vectors_with_their_stored_fields():
    class FakeMilvus:
        def load_collection(self, name):
            return None

        def get_collection_stats(self, name):
            return {"row_count": 1}

        def query(self, *, output_fields, **kwargs):
            stored = {"uuid": "a", "name": "first"}
            named = [field for field in output_fields if field in stored]
            return [{"id": 1, **({key: stored[key] for key in named} if named else stored)}]

    client = MilvusClient.__new__(MilvusClient)
    client._get_client = lambda brain_id: FakeMilvus()
    client._ensure_store = lambda store, brain_id: None

    (row,), total = client.list_vectors("nodes", "alpha")

    assert (row.id, row.metadata, total) == ("a", {"name": "first"}, 1)


def test_milvus_writes_many_vectors_in_several_messages():
    sizes = []

    class FakeMilvus:
        def upsert(self, store, rows):
            sizes.append(len(rows))

    client = MilvusClient.__new__(MilvusClient)
    client._get_client = lambda brain_id: FakeMilvus()
    client._ensure_store = lambda store, brain_id: None
    vectors = [Vector(id=f"n{index}", embeddings=[0.1], metadata={}) for index in range(2500)]

    ids = client.add_vectors(vectors, "nodes", "alpha")

    assert sizes == [1000, 1000, 500]
    assert ids == [string_to_int64(vector.id) for vector in vectors]


def test_vector_adapter_pages_until_the_last_row_when_the_store_has_no_iterator():
    stored = [f"v{index}" for index in range(5)]
    seen = []

    class Vectors:
        def page_vectors(self, store, brain_id, *, limit, offset):
            seen.append((store, brain_id, limit, offset))
            return stored[offset : offset + limit]

    adapter = VectorStoreAdapter.__new__(VectorStoreAdapter)
    adapter.vector_store = Vectors()

    assert adapter.all_vectors("nodes", "alpha", 2) == stored
    assert seen == [("nodes", "alpha", 2, 0), ("nodes", "alpha", 2, 2), ("nodes", "alpha", 2, 4)]


def test_data_and_vector_adapters_delegate_paging():
    seen = []

    class Data:
        def page_text_chunks(self, brain_id, *, limit, offset):
            seen.append((brain_id, limit, offset))
            return ["chunk"]

    class Vectors:
        def all_vectors(self, store, brain_id, page_size):
            seen.append((store, brain_id, page_size))
            return ["vector"]

    data = DataAdapter.__new__(DataAdapter)
    data.data = Data()
    vectors = VectorStoreAdapter.__new__(VectorStoreAdapter)
    vectors.vector_store = Vectors()

    assert data.page_text_chunks("alpha", limit=2, offset=1) == ["chunk"]
    assert vectors.all_vectors("nodes", "alpha", 2) == ["vector"]
    assert seen == [("alpha", 2, 1), ("nodes", "alpha", 2)]
