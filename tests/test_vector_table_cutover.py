import json
import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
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
    "VECTOR_TABLE_SUFFIX": "",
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
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

from botocore.exceptions import ClientError

from src.lib.embeddings.client import EmbeddingClientError
from src.lib.embeddings import client_bedrock as bedrock_mod
from src.lib.postgresql import vectors as vectors_mod
from src.scripts.reembed import (
    metadata_source_text,
    plan_reembed_rows,
    reembed_brain,
    reembed_pending,
    reembed_store,
)


class VectorTableSuffixTests(unittest.TestCase):
    def test_empty_suffix_keeps_current_names(self):
        with patch.object(vectors_mod.config, "vector_table_suffix", ""):
            self.assertEqual(vectors_mod.vector_table_name("nodes"), "vectors_nodes")
            self.assertEqual(vectors_mod.vector_table_name("data"), "vectors_data")
            self.assertEqual(
                vectors_mod.vector_table_name("relationships"),
                "vectors_relationships",
            )

    def test_configured_suffix_is_appended(self):
        with patch.object(vectors_mod.config, "vector_table_suffix", "_t1024"):
            self.assertEqual(
                vectors_mod.vector_table_name("nodes"), "vectors_nodes_t1024"
            )
            self.assertEqual(
                vectors_mod.vector_table_name("observations"),
                "vectors_observations_t1024",
            )

    def test_explicit_suffix_overrides_config(self):
        with patch.object(vectors_mod.config, "vector_table_suffix", "_prod"):
            self.assertEqual(vectors_mod.vector_table_name("data", ""), "vectors_data")
            self.assertEqual(
                vectors_mod.vector_table_name("data", "_t1024"),
                "vectors_data_t1024",
            )

    def test_invalid_suffix_is_rejected(self):
        with self.assertRaises(ValueError):
            vectors_mod.vector_table_name("nodes", "bad-suffix;drop")


class VectorDimensionMismatchTests(unittest.TestCase):
    def test_mismatch_raises_and_does_not_drop(self):
        executed: list[str] = []
        client = vectors_mod.PostgreSQLVectorStoreClient()

        class Cursor:
            def execute(self, sql, params=None):
                executed.append(str(sql))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        conn = MagicMock()
        conn.cursor.return_value = Cursor()

        @contextmanager
        def fake_connection(_brain_id):
            yield conn

        with (
            patch.object(client, "_connection", fake_connection),
            patch.object(vectors_mod, "_table_vector_dimension", return_value=3072),
            patch.object(vectors_mod, "EMBEDDING_STORES_SIZES", {"data": 1024}),
        ):
            with self.assertRaises(vectors_mod.VectorDimensionMismatchError) as raised:
                client._ensure_store("data", "brain")

        self.assertIn("dimension 3072", str(raised.exception))
        self.assertIn("1024", str(raised.exception))
        self.assertFalse(any("DROP TABLE" in sql for sql in executed))
        conn.rollback.assert_called()
        self.assertNotIn(client._store_init_key("data", "brain"), client._initialized_stores)

    def test_upsert_embedded_rows_keeps_source_ids(self):
        executed: list[str] = []
        values: list = []
        client = vectors_mod.PostgreSQLVectorStoreClient(table_suffix="_t1024")

        class Cursor:
            def execute(self, sql, params=None):
                executed.append(str(sql))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        conn = MagicMock()
        conn.cursor.return_value = Cursor()

        @contextmanager
        def fake_connection(_brain_id):
            yield conn

        with (
            patch.object(client, "_connection", fake_connection),
            patch.object(client, "_ensure_store"),
            patch("psycopg2.extras.execute_values") as execute_values,
        ):
            execute_values.side_effect = lambda cur, sql, rows, template=None: (
                executed.append(str(sql)),
                values.extend(rows),
            )
            ids = client.upsert_embedded_rows(
                [
                    {
                        "id": 99,
                        "uuid": "node-a",
                        "embeddings": [0.1, 0.2],
                        "metadata": {"name": "Alice"},
                    }
                ],
                "nodes",
                "brain",
            )

        self.assertEqual(ids, [99])
        self.assertEqual(values[0][0], 99)
        self.assertEqual(values[0][1], "node-a")
        self.assertIn("ON CONFLICT (id) DO UPDATE", executed[0])
        self.assertFalse(any("DROP TABLE" in sql for sql in executed))
        self.assertEqual(client._store_table("nodes"), "vectors_nodes_t1024")


class ReembedTests(unittest.TestCase):
    def test_metadata_source_text_prefers_explicit_text(self):
        self.assertEqual(
            metadata_source_text({"text": "chunk", "name": "ignored"}),
            "chunk",
        )
        self.assertEqual(metadata_source_text({"name": "Alice"}), "Alice")
        self.assertIsNone(metadata_source_text({"uuid": "x"}))

    def test_plan_skips_existing_ids(self):
        rows = [
            {"id": 1, "uuid": "a", "metadata": {"name": "Alice"}},
            {"id": 2, "uuid": "b", "metadata": {"name": "Bob"}},
        ]
        pending, counts = plan_reembed_rows(rows, {1})
        self.assertEqual(counts.source, 2)
        self.assertEqual(counts.skipped, 1)
        self.assertEqual([row["uuid"] for row in pending], ["b"])

    def test_reembed_is_idempotent_and_skips_existing(self):
        rows = [
            {"id": 1, "uuid": "a", "metadata": {"name": "Alice"}},
            {"id": 2, "uuid": "b", "metadata": {"name": "Bob"}},
        ]
        written: list[int] = []
        calls = {"embed": 0}

        def embed_texts(texts):
            calls["embed"] += 1
            return [[0.1, 0.2, 0.3] for _ in texts]

        def write_rows(payload):
            written.extend(int(row["id"]) for row in payload)
            return [int(row["id"]) for row in payload]

        pending, _ = plan_reembed_rows(rows, set())
        embedded, dry = reembed_pending(
            pending, embed_texts, write_rows, dry_run=False
        )
        self.assertEqual(embedded, 2)
        self.assertEqual(dry, 0)
        self.assertEqual(written, [1, 2])

        pending_again, counts = plan_reembed_rows(rows, {1, 2})
        embedded_again, dry_again = reembed_pending(
            pending_again, embed_texts, write_rows, dry_run=False
        )
        self.assertEqual(counts.skipped, 2)
        self.assertEqual(pending_again, [])
        self.assertEqual(embedded_again, 0)
        self.assertEqual(dry_again, 0)
        self.assertEqual(written, [1, 2])
        self.assertEqual(calls["embed"], 1)

    def test_reembed_store_skips_target_ids(self):
        source = MagicMock()
        source.store_table_exists.return_value = True
        source.fetch_vector_rows.side_effect = [
            [
                {"id": 1, "uuid": "a", "metadata": {"name": "Alice"}},
                {"id": 2, "uuid": "b", "metadata": {"name": "Bob"}},
            ],
            [],
        ]
        target = MagicMock()
        target.existing_vector_ids.return_value = {1}
        written: list[int] = []

        def embed_texts(texts):
            return [[0.4, 0.5, 0.6] for _ in texts]

        def upsert_embedded_rows(payload, store, brain_id):
            written.extend(int(row["id"]) for row in payload)
            return [int(row["id"]) for row in payload]

        target.upsert_embedded_rows.side_effect = upsert_embedded_rows
        counts = reembed_store(
            source=source,
            target=target,
            brain_id="brain",
            store="nodes",
            batch_size=10,
            dry_run=False,
            embed_texts=embed_texts,
        )
        self.assertEqual(counts.source, 2)
        self.assertEqual(counts.skipped, 1)
        self.assertEqual(counts.embedded, 1)
        self.assertEqual(written, [2])
        target.upsert_embedded_rows.assert_called_once()
        payload = target.upsert_embedded_rows.call_args.args[0]
        self.assertEqual(payload[0]["id"], 2)
        self.assertEqual(payload[0]["uuid"], "b")
        source.fetch_vector_rows.assert_called()
        source.add_vectors.assert_not_called()

    def test_reembed_brain_does_not_write_source(self):
        source = MagicMock()
        target = MagicMock()
        source.store_table_exists.return_value = False
        summary = reembed_brain(
            "brain",
            source_suffix="",
            target_suffix="_t1024",
            batch_size=8,
            dry_run=False,
            stores=("nodes",),
            source_client=source,
            target_client=target,
        )
        self.assertEqual(summary.source, 0)
        source.add_vectors.assert_not_called()
        source.upsert_embedded_rows.assert_not_called()
        target.add_vectors.assert_not_called()
        target.upsert_embedded_rows.assert_not_called()


class BedrockEmbeddingsTests(unittest.TestCase):
    @contextmanager
    def _client(self, *, max_chars=16000, dimension=1024, keys=True):
        invoke = MagicMock()
        invoke.return_value = {
            "body": MagicMock(
                read=MagicMock(return_value=json.dumps({"embedding": [0.1, 0.2]}).encode())
            )
        }
        session = MagicMock()
        session.client.return_value.invoke_model = invoke
        bedrock = SimpleNamespace(
            region="us-east-1",
            access_key_id="AKIAEXAMPLE" if keys else None,
            secret_access_key="secret" if keys else None,
            session_token=None,
            embedding_model="placeholder-embed-model",
            embedding_max_chars=max_chars,
            embedding_normalize=True,
        )
        embeddings = SimpleNamespace(embedding_data_dimension=dimension)
        with (
            patch.object(bedrock_mod, "boto3") as boto3_mod,
            patch.object(bedrock_mod, "config") as cfg,
        ):
            boto3_mod.Session.return_value = session
            cfg.bedrock = bedrock
            cfg.embeddings = embeddings
            client = bedrock_mod.BedrockEmbeddingsClient()
            yield client, invoke, boto3_mod.Session

    def test_request_body_includes_dimensions_and_truncates(self):
        with self._client(max_chars=8, dimension=1024) as (client, invoke, _session):
            result = client.embed_text("abcdefghijklmnop")
            self.assertEqual(result, [0.1, 0.2])
            body = json.loads(invoke.call_args.kwargs["body"])
            self.assertEqual(body["inputText"], "abcdefgh")
            self.assertEqual(body["dimensions"], 1024)
            self.assertTrue(body["normalize"])
            self.assertEqual(
                invoke.call_args.kwargs["modelId"], "placeholder-embed-model"
            )

    def test_static_keys_and_default_credential_chain(self):
        with self._client(keys=True) as (client, _invoke, session_cls):
            client.client
            self.assertEqual(
                session_cls.call_args.kwargs["aws_access_key_id"], "AKIAEXAMPLE"
            )
        with self._client(keys=False) as (client, _invoke, session_cls):
            client.client
            self.assertNotIn("aws_access_key_id", session_cls.call_args.kwargs)
            self.assertEqual(session_cls.call_args.kwargs["region_name"], "us-east-1")

    def test_errors_map_to_embedding_unavailable(self):
        with self._client() as (client, invoke, _session):
            invoke.side_effect = ClientError(
                {"Error": {"Code": "ValidationException", "Message": "secret"}},
                "InvokeModel",
            )
            with self.assertRaises(EmbeddingClientError) as raised:
                client.embed_text("hello")
            self.assertEqual(str(raised.exception), "Embedding request failed")
            self.assertNotIn("secret", str(raised.exception))

    def test_throttling_is_retried(self):
        with self._client() as (client, invoke, _session):
            throttle = ClientError(
                {"Error": {"Code": "ThrottlingException", "Message": "slow"}},
                "InvokeModel",
            )
            invoke.side_effect = [
                throttle,
                {
                    "body": MagicMock(
                        read=MagicMock(
                            return_value=json.dumps({"embedding": [1.0]}).encode()
                        )
                    )
                },
            ]
            with patch("time.sleep"):
                self.assertEqual(client.embed_text("hello"), [1.0])
            self.assertEqual(invoke.call_count, 2)


if __name__ == "__main__":
    unittest.main()
