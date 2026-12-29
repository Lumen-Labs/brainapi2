import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock


ENV_DEFAULTS = {
    "BRAINPAT_TOKEN": "test-token",
    "MODELS_MODE": "local",
    "EMBEDDINGS_LOCAL_MODEL": "local-model",
    "EMBEDDINGS_SMALL_MODEL": "small-model",
    "EMBEDDING_NODES_DIMENSION": "3",
    "EMBEDDING_TRIPLETS_DIMENSION": "3",
    "EMBEDDING_OBSERVATIONS_DIMENSION": "3",
    "EMBEDDING_DATA_DIMENSION": "3",
    "EMBEDDING_RELATIONSHIPS_DIMENSION": "3",
    "REDIS_HOST": "localhost",
    "REDIS_PORT": "6379",
    "NEO4J_HOST": "localhost",
    "NEO4J_PORT": "7687",
    "NEO4J_USERNAME": "neo4j",
    "NEO4J_PASSWORD": "password",
    "MILVUS_HOST": "localhost",
    "MILVUS_PORT": "19530",
    "MONGO_CONNECTION_STRING": "mongodb://localhost:27017",
    "CELERY_WORKER_CONCURRENCY": "1",
    "OLLAMA_HOST": "localhost",
    "OLLAMA_PORT": "11434",
    "OLLAMA_LLM_SMALL_MODEL": "small",
    "OLLAMA_LLM_LARGE_MODEL": "large",
    "PIPELINE_MODE": "accurate",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)


class VectorSimilarityContractTests(unittest.TestCase):
    def test_adapter_sorts_nearest_first_by_cosine_distance(self):
        from src.adapters.embeddings import VectorStoreAdapter
        from src.constants.embeddings import Vector

        store = MagicMock()
        store.search_vectors.return_value = [
            Vector(id="far", metadata={}, distance=0.8),
            Vector(id="near", metadata={}, distance=0.05),
            Vector(id="mid", metadata={}, distance=0.3),
        ]
        adapter = VectorStoreAdapter()
        adapter.add_client(store)

        results = adapter.search_vectors([1.0, 0.0, 0.0], brain_id="b", store="nodes", k=3)
        self.assertEqual([v.id for v in results], ["near", "mid", "far"])

    def test_adapter_equal_distance_tiebreaks_by_uuid(self):
        from src.adapters.embeddings import VectorStoreAdapter
        from src.constants.embeddings import Vector

        store = MagicMock()
        store.search_vectors.return_value = [
            Vector(id="2", metadata={"uuid": "z"}, distance=0.1),
            Vector(id="1", metadata={"uuid": "a"}, distance=0.1),
        ]
        adapter = VectorStoreAdapter()
        adapter.add_client(store)
        results = adapter.search_vectors([1.0], brain_id="b", store="nodes", k=2)
        self.assertEqual([v.metadata["uuid"] for v in results], ["a", "z"])

    def test_pgvector_neighbor_search_binds_read_embeddings_as_python_floats(self):
        import numpy as np
        from psycopg2.extensions import adapt

        from src.lib.postgresql.vectors import PostgreSQLVectorStoreClient

        client = PostgreSQLVectorStoreClient.__new__(PostgreSQLVectorStoreClient)
        client._ensure_store = MagicMock()
        client._connection = MagicMock()
        connection = client._connection.return_value.__enter__.return_value
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchall.side_effect = [
            [{"id": 1, "embeddings": np.array([1, 0, 0], dtype=np.float32)}],
            [],
        ]

        self.assertEqual(client.search_similar_by_ids(["1"], "brain", "nodes", 0.5), {"1": []})
        _, params = cursor.execute.call_args.args
        self.assertEqual(adapt(params[0]).getquoted(), b"ARRAY[1.0,0.0,0.0]")

    def test_milvus_converts_similarity_score_to_cosine_distance(self):
        from src.constants.embeddings import Vector
        from src.lib.milvus.client import MilvusClient

        client = MilvusClient.__new__(MilvusClient)
        milvus = MagicMock()
        milvus.search.return_value = [
            [
                {
                    "id": 1,
                    "distance": 0.95,
                    "entity": {"uuid": "near"},
                },
                {
                    "id": 2,
                    "distance": 0.2,
                    "entity": {"uuid": "far"},
                },
            ]
        ]
        client._get_client = MagicMock(return_value=milvus)
        client._ensure_store = MagicMock()

        results = MilvusClient.search_vectors(
            client, [1.0, 0.0, 0.0], "brain-a", "nodes", k=2
        )
        self.assertEqual(milvus.search.call_args.kwargs.get("timeout"), 10.0)
        milvus.load_collection.assert_not_called()
        self.assertEqual(results[0].id, "1")
        self.assertAlmostEqual(results[0].distance, 0.05)
        self.assertEqual(results[1].id, "2")
        self.assertAlmostEqual(results[1].distance, 0.8)
        self.assertTrue(isinstance(results[0], Vector))

    def test_ensure_store_skips_load_when_collection_is_loaded(self):
        from src.lib.milvus.client import MilvusClient

        client = MilvusClient.__new__(MilvusClient)
        milvus = MagicMock()
        milvus.has_collection.return_value = True
        milvus.get_load_state.return_value = {"state": "Loaded"}
        client._get_client = MagicMock(return_value=milvus)
        client._ensure_store("nodes", "brain-a", timeout=10.0)
        milvus.load_collection.assert_not_called()
        milvus.create_index.assert_not_called()
        milvus.list_indexes.assert_not_called()
        self.assertEqual(milvus.get_load_state.call_args.kwargs.get("timeout"), 10.0)
        self.assertEqual(milvus.has_collection.call_args.kwargs.get("timeout"), 10.0)

    def test_ensure_store_load_uses_timeout_when_not_loaded(self):
        from src.lib.milvus.client import MilvusClient

        client = MilvusClient.__new__(MilvusClient)
        milvus = MagicMock()
        milvus.has_collection.return_value = True
        milvus.get_load_state.return_value = {"state": "NotLoad"}
        milvus.list_indexes.return_value = ["embeddings"]
        client._get_client = MagicMock(return_value=milvus)
        client._ensure_store("nodes", "brain-a", timeout=10.0)
        milvus.create_index.assert_not_called()
        self.assertEqual(milvus.load_collection.call_args.kwargs.get("timeout"), 10.0)

    def test_ensure_store_creates_index_when_existing_collection_has_none(self):
        from src.lib.milvus.client import MilvusClient

        client = MilvusClient.__new__(MilvusClient)
        milvus = MagicMock()
        milvus.has_collection.return_value = True
        milvus.get_load_state.return_value = {"state": "NotLoad"}
        milvus.list_indexes.return_value = []
        client._get_client = MagicMock(return_value=milvus)
        client._ensure_store("nodes", "brain-a", timeout=10.0)
        self.assertEqual(milvus.create_index.call_args.kwargs.get("timeout"), 10.0)
        self.assertEqual(milvus.load_collection.call_args.kwargs.get("timeout"), 10.0)

    def test_ensure_store_indexes_after_create_collection_timeout(self):
        from src.lib.milvus.client import MilvusClient

        client = MilvusClient.__new__(MilvusClient)
        milvus = MagicMock()
        milvus.has_collection.side_effect = [False, True]
        milvus.create_collection.side_effect = TimeoutError("deadline")
        milvus.get_load_state.return_value = {"state": "NotLoad"}
        milvus.list_indexes.return_value = []
        client._get_client = MagicMock(return_value=milvus)
        with self.assertRaises(TimeoutError):
            client._ensure_store("nodes", "brain-a", timeout=10.0)
        milvus.create_index.assert_not_called()
        client._ensure_store("nodes", "brain-a", timeout=10.0)
        milvus.create_index.assert_called()
        self.assertEqual(milvus.create_index.call_args.kwargs.get("timeout"), 10.0)

    def test_relationship_dedup_skips_self_and_uses_distance_threshold(self):
        from src.workers.tasks.ingestion import (
            nearest_existing_vector,
            should_dedup_relationship,
        )

        self_hit = SimpleNamespace(id="v-self", distance=0.0, metadata={"uuid": "self"})
        near = SimpleNamespace(id="v-near", distance=0.05, metadata={"uuid": "near"})
        far = SimpleNamespace(id="v-far", distance=0.5, metadata={"uuid": "far"})

        nearest = nearest_existing_vector([self_hit, near, far], "v-self")
        self.assertEqual(nearest.id, "v-near")
        self.assertTrue(should_dedup_relationship(nearest))
        self.assertFalse(should_dedup_relationship(far))
        self.assertIsNone(nearest_existing_vector([self_hit], "v-self"))

    def test_milvus_add_vectors_uses_stable_int_id_and_upsert(self):
        from src.constants.embeddings import Vector
        from src.lib.milvus.client import MilvusClient, string_to_int64

        client = MilvusClient.__new__(MilvusClient)
        milvus = MagicMock()
        client._get_client = MagicMock(return_value=milvus)
        client._ensure_store = MagicMock()
        vector = Vector(id="rel:stable-1", embeddings=[0.1, 0.2], metadata={"uuid": "stable-1"})

        ids = client.add_vectors([vector], "relationships", "brain-a")

        expected = string_to_int64("rel:stable-1")
        self.assertEqual(ids, [expected])
        milvus.insert.assert_not_called()
        milvus.upsert.assert_called_once()
        payload = milvus.upsert.call_args.args[1]
        self.assertEqual(payload[0]["id"], expected)
        self.assertEqual(payload[0]["uuid"], "rel:stable-1")

    def test_milvus_get_by_ids_queries_derived_int_key(self):
        from src.lib.milvus.client import MilvusClient, string_to_int64

        client = MilvusClient.__new__(MilvusClient)
        milvus = MagicMock()
        milvus.query.return_value = [
            {"id": string_to_int64("rel:stable-1"), "uuid": "rel:stable-1", "embeddings": [0.1]}
        ]
        client._get_client = MagicMock(return_value=milvus)
        client._ensure_store = MagicMock()

        found = client.get_by_ids(["rel:stable-1"], "relationships", "brain-a")

        milvus.query.assert_called_once()
        self.assertEqual(
            milvus.query.call_args.kwargs["ids"],
            [string_to_int64("rel:stable-1")],
        )
        self.assertNotIn("consistency_level", milvus.query.call_args.kwargs)
        self.assertEqual(found[0].id, "rel:stable-1")

        client.get_by_ids(
            ["rel:stable-1"], "relationships", "brain-a", consistency_level="Strong",
        )
        self.assertEqual(milvus.query.call_args.kwargs["consistency_level"], "Strong")

    def test_milvus_to_int_id_hashes_numeric_strings(self):
        from src.lib.milvus.client import _to_int_id, string_to_int64

        self.assertEqual(_to_int_id(42), 42)
        self.assertEqual(_to_int_id("rel:stable-1"), string_to_int64("rel:stable-1"))
        self.assertEqual(_to_int_id("12345"), string_to_int64("12345"))
        self.assertNotEqual(_to_int_id("12345"), 12345)

    def test_milvus_search_similar_by_ids_filters_derived_int_key(self):
        from src.lib.milvus.client import MilvusClient, string_to_int64

        client = MilvusClient.__new__(MilvusClient)
        milvus = MagicMock()
        milvus.query.return_value = []
        client._get_client = MagicMock(return_value=milvus)
        client._ensure_store = MagicMock()

        result = client.search_similar_by_ids(
            ["rel:stable-1"], "brain-a", "relationships", 0.5
        )

        expected = string_to_int64("rel:stable-1")
        milvus.query.assert_called_once()
        self.assertEqual(
            milvus.query.call_args.kwargs["filter"],
            f"id in [{expected}]",
        )
        self.assertEqual(result, {"rel:stable-1": []})


if __name__ == "__main__":
    unittest.main()
