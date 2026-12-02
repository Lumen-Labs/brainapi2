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
from src.core.search.catalog_graph import node_embed_text
from src.scripts.reembed import (
    attach_ingestion_texts,
    ingestion_text_for_row,
    plan_reembed_rows,
    reconcile_store,
    reembed_brain,
    reembed_pending,
    reembed_store,
    source_fingerprint,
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


class IngestionEmbedTextTests(unittest.TestCase):
    def test_node_metadata_prefers_kg_search_text(self):
        row = {
            "id": 1,
            "uuid": "vec-1",
            "metadata": {"labels": ["PERSON"], "name": "Ada", "uuid": "node-1"},
        }
        sidecar = {
            "nodes": {
                "node-1": {
                    "search_text": "Ada Lovelace mathematician",
                    "name": "Ada",
                }
            }
        }
        text = ingestion_text_for_row("nodes", row, sidecar)
        expected, _ = node_embed_text(
            SimpleNamespace(
                name="Ada",
                uuid="node-1",
                properties={"search_text": "Ada Lovelace mathematician"},
            )
        )
        self.assertEqual(text, expected)
        self.assertEqual(text, "Ada Lovelace mathematician")
        self.assertNotEqual(text, row["metadata"]["name"])

    def test_node_without_search_text_uses_name(self):
        row = {
            "id": 1,
            "uuid": "vec-1",
            "metadata": {"labels": ["PERSON"], "name": "Ada", "uuid": "node-1"},
        }
        sidecar = {"nodes": {"node-1": {"search_text": "", "name": "Ada"}}}
        text = ingestion_text_for_row("nodes", row, sidecar)
        expected, _ = node_embed_text(
            SimpleNamespace(name="Ada", uuid="node-1", properties={"search_text": ""})
        )
        self.assertEqual(text, expected)
        self.assertEqual(text, "Ada")

    def test_relationship_predicate_metadata_uses_description(self):
        row = {
            "id": 7,
            "uuid": "vec-rel",
            "metadata": {"predicate": "WORKS_AT", "uuid": "rel-1"},
        }
        sidecar = {
            "relationships": {
                "rel-1": {
                    "description": "employed by Acme",
                    "rel_type": "WORKS_AT",
                }
            }
        }
        text = ingestion_text_for_row("relationships", row, sidecar)
        self.assertEqual(text, "employed by Acme")
        self.assertNotEqual(text, "WORKS_AT")

    def test_triplet_falls_back_to_predicate_when_no_description(self):
        row = {
            "id": 8,
            "uuid": "vec-trip",
            "metadata": {
                "predicate": "WORKS_AT",
                "node_ids": ["n1", "n2"],
            },
        }
        sidecar = {
            "rel_endpoints": {
                ("n1", "n2", "WORKS_AT"): {
                    "description": "",
                    "rel_type": "WORKS_AT",
                }
            }
        }
        self.assertEqual(ingestion_text_for_row("triplets", row, sidecar), "WORKS_AT")

    def test_data_and_observations_use_ingestion_source_text(self):
        data_row = {
            "id": 3,
            "uuid": "vec-data",
            "metadata": {"resource_id": "chunk-1", "source": "upload"},
        }
        obs_row = {
            "id": 4,
            "uuid": "obs-1",
            "metadata": {"uuid": "obs-1"},
        }
        sidecar = {
            "data": {"chunk-1": "chunk body as ingested"},
            "observations": {"obs-1": "observed fact text"},
        }
        self.assertEqual(
            ingestion_text_for_row("data", data_row, sidecar),
            "chunk body as ingested",
        )
        self.assertEqual(
            ingestion_text_for_row("observations", obs_row, sidecar),
            "observed fact text",
        )

    def test_sidecar_is_used_even_when_name_metadata_exists(self):
        rows = [
            {
                "id": 1,
                "uuid": "vec-1",
                "metadata": {"labels": ["PERSON"], "name": "Ada", "uuid": "node-1"},
            }
        ]
        sidecar = {
            "nodes": {
                "node-1": {
                    "search_text": "catalog blob for ada",
                    "name": "Ada",
                }
            }
        }
        attach_ingestion_texts("nodes", rows, sidecar)
        self.assertEqual(rows[0]["text"], "catalog blob for ada")


class ReembedTests(unittest.TestCase):
    def test_plan_skips_existing_ids(self):
        rows = [
            {"id": 1, "uuid": "a", "metadata": {"name": "Alice"}, "text": "Alice"},
            {"id": 2, "uuid": "b", "metadata": {"name": "Bob"}, "text": "Bob"},
        ]
        pending, counts = plan_reembed_rows(rows, {1})
        self.assertEqual(counts.source, 2)
        self.assertEqual(counts.skipped, 1)
        self.assertEqual([row["uuid"] for row in pending], ["b"])

    def test_reembed_is_idempotent_and_skips_existing(self):
        rows = [
            {"id": 1, "uuid": "a", "metadata": {"name": "Alice"}, "text": "Alice"},
            {"id": 2, "uuid": "b", "metadata": {"name": "Bob"}, "text": "Bob"},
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

        fps = {
            1: source_fingerprint(rows[0], "Alice"),
            2: source_fingerprint(rows[1], "Bob"),
        }
        pending_again, counts = plan_reembed_rows(
            rows, {1, 2}, existing_fps=fps
        )
        embedded_again, dry_again = reembed_pending(
            pending_again, embed_texts, write_rows, dry_run=False
        )
        self.assertEqual(counts.skipped, 2)
        self.assertEqual(pending_again, [])
        self.assertEqual(embedded_again, 0)
        self.assertEqual(dry_again, 0)
        self.assertEqual(written, [1, 2])
        self.assertEqual(calls["embed"], 1)

    def test_refresh_and_changed_fingerprint_reembed(self):
        rows = [
            {"id": 1, "uuid": "a", "metadata": {"name": "Alice"}, "text": "Alice v2"}
        ]
        pending, counts = plan_reembed_rows(
            rows,
            {1},
            existing_fps={1: "stale-hash"},
        )
        self.assertEqual(counts.refreshed, 1)
        self.assertEqual([row["id"] for row in pending], [1])

        pending_force, counts_force = plan_reembed_rows(
            rows,
            {1},
            existing_fps={1: source_fingerprint(rows[0], "Alice v2")},
            force_ids={1},
        )
        self.assertEqual(counts_force.refreshed, 1)
        self.assertEqual([row["id"] for row in pending_force], [1])

        pending_refresh, counts_refresh = plan_reembed_rows(
            rows,
            {1},
            existing_fps={1: source_fingerprint(rows[0], "Alice v2")},
            refresh=True,
        )
        self.assertEqual(counts_refresh.refreshed, 1)
        self.assertEqual(len(pending_refresh), 1)

    def test_reembed_store_skips_target_ids(self):
        source = MagicMock()
        source.store_table_exists.return_value = True
        source.fetch_vector_rows.side_effect = [
            [
                {
                    "id": 1,
                    "uuid": "a",
                    "metadata": {"labels": ["PERSON"], "name": "Alice", "uuid": "n1"},
                },
                {
                    "id": 2,
                    "uuid": "b",
                    "metadata": {"labels": ["PERSON"], "name": "Bob", "uuid": "n2"},
                },
            ],
            [],
        ]
        target = MagicMock()
        target.existing_vector_ids.return_value = {1}
        target.fetch_reembed_fingerprints.return_value = {}
        written: list[int] = []

        def embed_texts(texts):
            return [[0.4, 0.5, 0.6] for _ in texts]

        def upsert_embedded_rows(payload, store, brain_id):
            written.extend(int(row["id"]) for row in payload)
            return [int(row["id"]) for row in payload]

        def sidecar_loader(_brain_id, _store, rows):
            return {
                "nodes": {
                    "n1": {"search_text": "", "name": "Alice"},
                    "n2": {"search_text": "", "name": "Bob"},
                }
            }

        target.upsert_embedded_rows.side_effect = upsert_embedded_rows
        counts = reembed_store(
            source=source,
            target=target,
            brain_id="brain",
            store="nodes",
            batch_size=10,
            dry_run=False,
            embed_texts=embed_texts,
            sidecar_loader=sidecar_loader,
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


class ReconcileTests(unittest.TestCase):
    def test_reconcile_deletes_target_ids_missing_from_source(self):
        source = MagicMock()
        target = MagicMock()
        source.store_table_exists.return_value = True
        target.store_table_exists.return_value = True
        source.list_vector_ids.return_value = {1, 2}
        target.list_vector_ids.return_value = {1, 2, 99}
        target.delete_vector_ids.return_value = 1
        deleted = reconcile_store(
            source=source,
            target=target,
            brain_id="brain",
            store="nodes",
            dry_run=False,
        )
        self.assertEqual(deleted, 1)
        target.delete_vector_ids.assert_called_once_with([99], "nodes", "brain")

    def test_reconcile_dry_run_does_not_delete(self):
        source = MagicMock()
        target = MagicMock()
        source.store_table_exists.return_value = True
        target.store_table_exists.return_value = True
        source.list_vector_ids.return_value = {1}
        target.list_vector_ids.return_value = {1, 2, 3}
        deleted = reconcile_store(
            source=source,
            target=target,
            brain_id="brain",
            store="data",
            dry_run=True,
        )
        self.assertEqual(deleted, 2)
        target.delete_vector_ids.assert_not_called()

    def test_reembed_store_reconcile_counts_deletes(self):
        source = MagicMock()
        target = MagicMock()
        source.store_table_exists.return_value = True
        source.fetch_vector_rows.return_value = []
        source.list_vector_ids.return_value = {1}
        target.store_table_exists.return_value = True
        target.list_vector_ids.return_value = {1, 7}
        target.delete_vector_ids.return_value = 1
        counts = reembed_store(
            source=source,
            target=target,
            brain_id="brain",
            store="nodes",
            batch_size=10,
            dry_run=False,
            sidecar_loader=lambda *_args: {"nodes": {}},
            reconcile=True,
        )
        self.assertEqual(counts.deleted, 1)
        target.delete_vector_ids.assert_called_once()


class GraphStoreSuffixTests(unittest.TestCase):
    def test_relationship_hydrate_uses_suffixed_table(self):
        from src.lib.postgresql.graph_store import PostgreSQLGraphStore

        executed: list[tuple] = []

        class Cursor:
            def execute(self, sql, params=None):
                executed.append((str(sql), params))

            def fetchone(self):
                return None

            def fetchall(self):
                return []

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        conn = MagicMock()
        conn.cursor.return_value = Cursor()

        @contextmanager
        def fake_connection(_brain_id):
            yield conn

        store = PostgreSQLGraphStore.__new__(PostgreSQLGraphStore)
        with (
            patch.object(store, "_connection", fake_connection),
            patch(
                "src.lib.postgresql.vectors.vector_table_name",
                return_value="vectors_relationships_t1024",
            ),
        ):
            store._hydrate_relationships_from_vectors("brain", SimpleNamespace())

        table_lookups = [item for item in executed if item[1] == ("vectors_relationships_t1024",)]
        self.assertTrue(table_lookups)
        self.assertFalse(any("FROM vectors_relationships\n" in sql for sql, _ in executed))
        self.assertTrue(
            any("vectors_relationships_t1024" in sql or (params or ()) == ("vectors_relationships_t1024",)
                for sql, params in executed)
        )


class BedrockEmbeddingsTests(unittest.TestCase):
    @contextmanager
    def _client(self, *, max_chars=16000, dimensions=None, keys=True):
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
        dims = dimensions or {
            "embedding_nodes_dimension": 1024,
            "embedding_triplets_dimension": 1024,
            "embedding_observations_dimension": 1024,
            "embedding_data_dimension": 1024,
            "embedding_relationships_dimension": 1024,
        }
        embeddings = SimpleNamespace(**dims)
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
        with self._client(max_chars=8) as (client, invoke, _session):
            result = client.embed_text("abcdefghijklmnop", store="data")
            self.assertEqual(result, [0.1, 0.2])
            body = json.loads(invoke.call_args.kwargs["body"])
            self.assertEqual(body["inputText"], "abcdefgh")
            self.assertEqual(body["dimensions"], 1024)
            self.assertTrue(body["normalize"])
            self.assertEqual(
                invoke.call_args.kwargs["modelId"], "placeholder-embed-model"
            )

    def test_per_store_dimension_not_data_for_all_stores(self):
        dims = {
            "embedding_nodes_dimension": 1024,
            "embedding_triplets_dimension": 512,
            "embedding_observations_dimension": 768,
            "embedding_data_dimension": 3072,
            "embedding_relationships_dimension": 256,
        }
        with self._client(dimensions=dims) as (client, invoke, _session):
            client.embed_text("hello", store="nodes")
            self.assertEqual(json.loads(invoke.call_args.kwargs["body"])["dimensions"], 1024)
            client.embed_text("hello", store="data")
            self.assertEqual(json.loads(invoke.call_args.kwargs["body"])["dimensions"], 3072)
            client.embed_text("hello", store="relationships")
            self.assertEqual(json.loads(invoke.call_args.kwargs["body"])["dimensions"], 256)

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

