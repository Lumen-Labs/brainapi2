import os
import unittest
from unittest.mock import MagicMock, patch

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
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USERNAME": "postgres",
    "POSTGRES_PASSWORD": "postgres",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

from src.config import config
from src.constants.embeddings import Vector
from src.lib.milvus.client import MilvusClient


class MilvusSharedDatabaseTests(unittest.TestCase):
    def _client(self, milvus):
        client = MilvusClient.__new__(MilvusClient)
        client._clients = {}
        client._lock = None
        client._pid = os.getpid()
        client._default_client = None
        client._get_client = MagicMock(return_value=milvus)
        client._ensure_store = MagicMock()
        return client

    def test_add_vectors_stamps_brain_id_when_shared(self):
        milvus = MagicMock()
        captured = {}

        def _insert(store, rows):
            captured["store"] = store
            captured["rows"] = rows

        milvus.insert.side_effect = _insert
        client = self._client(milvus)
        with patch.object(config.milvus, "single_database", "default"):
            client.add_vectors(
                [Vector(id="chunk-a", embeddings=[0.1], metadata={"session_id": "s1"})],
                "data",
                "brain-a",
            )
        self.assertEqual(captured["rows"][0]["brain_id"], "brain-a")
        self.assertEqual(captured["rows"][0]["uuid"], "chunk-a")
        self.assertEqual(captured["rows"][0]["session_id"], "s1")

    def test_search_filters_brain_id_when_shared(self):
        milvus = MagicMock()
        milvus.search.return_value = [[]]
        client = self._client(milvus)
        with patch.object(config.milvus, "single_database", "default"):
            client.search_vectors([0.1], "brain-a", "data", k=4)
        kwargs = milvus.search.call_args.kwargs
        self.assertEqual(kwargs["filter"], 'brain_id == "brain-a"')

    def test_search_does_not_filter_when_unset(self):
        milvus = MagicMock()
        milvus.search.return_value = [[]]
        client = self._client(milvus)
        with patch.object(config.milvus, "single_database", None):
            client.search_vectors([0.1], "brain-a", "data", k=4)
        kwargs = milvus.search.call_args.kwargs
        self.assertNotIn("filter", kwargs)

    def test_clear_brain_deletes_only_that_brain(self):
        milvus = MagicMock()
        milvus.list_collections.return_value = ["data", "nodes"]
        client = self._client(milvus)
        with patch.object(config.milvus, "single_database", "default"):
            with patch("src.lib.milvus.client.connections") as connections:
                connections.connect = MagicMock()
                with patch.object(config.milvus, "uri", None):
                    with patch.object(config.milvus, "host", "localhost"):
                        with patch.object(config.milvus, "port", 19530):
                            with patch.object(config.milvus, "token", None):
                                client.clear_brain_data("brain-a")
        self.assertEqual(milvus.delete.call_count, 2)
        milvus.drop_collection.assert_not_called()
        for call in milvus.delete.call_args_list:
            self.assertEqual(call.kwargs["filter"], 'brain_id == "brain-a"')

    def test_physical_database_is_shared_name(self):
        client = MilvusClient.__new__(MilvusClient)
        with patch.object(config.milvus, "single_database", "default"):
            self.assertEqual(client._physical_database("lme66fcomp"), "default")
            self.assertEqual(client._physical_database("brain-b"), "default")
        with patch.object(config.milvus, "single_database", "brainapi_shared"):
            self.assertEqual(client._physical_database("lme66fcomp"), "brainapi_shared")
        with patch.object(config.milvus, "single_database", None):
            self.assertEqual(client._physical_database("lme66fcomp"), "lme66fcomp")

    def test_get_by_ids_does_not_combine_ids_and_filter(self):
        milvus = MagicMock()
        milvus.query.return_value = []
        client = self._client(milvus)
        with patch.object(config.milvus, "single_database", "brainapi_shared"):
            client.get_by_ids(["123"], "relationships", "brain-a")
        kwargs = milvus.query.call_args.kwargs
        self.assertEqual(kwargs["ids"], [123])
        self.assertNotIn("filter", kwargs)

    def test_ensure_store_rejects_dimension_mismatch(self):
        milvus = MagicMock()
        milvus.has_collection.return_value = True
        milvus.describe_collection.return_value = {
            "fields": [{"name": "embeddings", "params": {"dim": 3072}}]
        }
        client = MilvusClient.__new__(MilvusClient)
        client._get_client = MagicMock(return_value=milvus)
        with patch.object(config.milvus, "single_database", "default"):
            with self.assertRaisesRegex(ValueError, "has dim 3072"):
                client._ensure_store("data", "brain-a")
        milvus.create_collection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
