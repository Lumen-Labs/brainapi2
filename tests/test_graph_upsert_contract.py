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
    "PIPELINE_MODE": "accurate",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)


class NetworkXUpsertContractTests(unittest.TestCase):
    def test_same_uuid_upsert_keeps_one_node_and_preserves_uuid(self):
        from src.lib.postgresql.graph_store import _BrainGraph

        brain = _BrainGraph("brain-a")
        first = brain.upsert_node(
            ["PERSON"],
            {"uuid": "alice-1", "name": "Alice"},
            {"uuid": "alice-1", "name": "Alice", "description": "v1"},
        )
        second = brain.upsert_node(
            ["PERSON"],
            {"uuid": "alice-1", "name": "Alice"},
            {"uuid": "alice-1", "name": "Alice", "description": "v2"},
        )
        self.assertEqual(first, "alice-1")
        self.assertEqual(second, "alice-1")
        self.assertEqual(len(list(brain.graph.nodes)), 1)
        self.assertEqual(brain.node_data("alice-1")["uuid"], "alice-1")
        self.assertEqual(brain.node_data("alice-1")["description"], "v1 | v2")

    def test_same_name_different_uuid_does_not_overwrite_existing_uuid(self):
        from src.lib.postgresql.graph_store import _BrainGraph

        brain = _BrainGraph("brain-a")
        brain.upsert_node(
            ["PERSON"],
            {"uuid": "alice-1", "name": "Alice"},
            {"uuid": "alice-1", "name": "Alice"},
        )
        brain.upsert_node(
            ["PERSON"],
            {"uuid": "alice-2", "name": "Alice"},
            {"uuid": "alice-2", "name": "Alice"},
        )
        self.assertEqual(len(list(brain.graph.nodes)), 2)
        self.assertEqual(brain.node_data("alice-1")["uuid"], "alice-1")
        self.assertEqual(brain.node_data("alice-2")["uuid"], "alice-2")

    def test_relationship_upsert_by_uuid_is_idempotent(self):
        from src.lib.postgresql.graph_store import PostgreSQLGraphStore

        store = PostgreSQLGraphStore.__new__(PostgreSQLGraphStore)
        from src.lib.postgresql.graph_store import _BrainGraph

        brain = _BrainGraph("brain-a")
        brain.upsert_node(["PERSON"], {"uuid": "a"}, {"uuid": "a", "name": "Alice"})
        brain.upsert_node(["PRODUCT"], {"uuid": "b"}, {"uuid": "b", "name": "Widget"})
        store._brains = {"brain-a": brain}
        store._brains_lock = __import__("threading").RLock()
        store._persist_relationship = MagicMock()
        store._persist_node = MagicMock()

        first = store.merge_relationship(
            "brain-a",
            ["PERSON"],
            "Alice",
            ["PRODUCT"],
            "Widget",
            "OWNS",
            {"uuid": "rel-1", "description": "v1"},
            subject_uuid="a",
            object_uuid="b",
        )
        second = store.merge_relationship(
            "brain-a",
            ["PERSON"],
            "Alice",
            ["PRODUCT"],
            "Widget",
            "OWNS",
            {"uuid": "rel-1", "description": "v2"},
            subject_uuid="a",
            object_uuid="b",
        )
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        edges = list(brain.graph.edges(keys=True, data=True))
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0][2], "rel-1")
        self.assertEqual(edges[0][3]["description"], "v2")

    def test_relationship_upsert_creates_missing_endpoint_nodes(self):
        from src.lib.postgresql.graph_store import PostgreSQLGraphStore
        from src.lib.postgresql.graph_store import _BrainGraph

        store = PostgreSQLGraphStore.__new__(PostgreSQLGraphStore)
        brain = _BrainGraph("brain-a")
        store._brains = {"brain-a": brain}
        store._brains_lock = __import__("threading").RLock()
        store._persist_node = MagicMock()
        store._persist_relationship = MagicMock()

        result = store.merge_relationship(
            "brain-a",
            ["PERSON"],
            "Alice",
            ["PRODUCT"],
            "Widget",
            "OWNS",
            {"uuid": "rel-1", "description": "created"},
            subject_uuid="a",
            object_uuid="b",
        )
        self.assertIsNotNone(result)
        self.assertEqual(set(brain.graph.nodes), {"a", "b"})
        self.assertEqual(len(list(brain.graph.edges(keys=True))), 1)
        store._persist_node.assert_called()
        store._persist_relationship.assert_called_once()

    def test_batch_writes_commits_once(self):
        from contextlib import contextmanager

        from src.lib.postgresql.graph_store import PostgreSQLGraphStore

        store = PostgreSQLGraphStore.__new__(PostgreSQLGraphStore)
        conn = MagicMock()

        @contextmanager
        def fake_connection(_brain_id):
            yield conn

        store._connection = fake_connection
        with store.batch_writes("brain-a"):
            store._run_write("brain-a", lambda c: c.cursor())
            store._run_write("brain-a", lambda c: c.cursor())
        self.assertEqual(conn.commit.call_count, 1)
        self.assertEqual(conn.cursor.call_count, 2)

    def test_normalize_read_sql_rewrites_jsonb_ilike(self):
        from src.lib.postgresql.graph_store import normalize_read_sql

        sql = (
            "SELECT uuid, data FROM kg_nodes WHERE data->>'name' ILIKE '%Reminding%' "
            "OR data->'description' ILIKE '%remind%' LIMIT 50"
        )
        fixed = normalize_read_sql(sql)
        self.assertIn("data->>'description' ILIKE", fixed)
        self.assertNotIn("data->'description' ILIKE", fixed)

    def test_stale_cache_reloads_when_db_counts_diverge(self):
        from src.lib.postgresql.graph_store import PostgreSQLGraphStore
        from src.lib.postgresql.graph_store import _BrainGraph

        store = PostgreSQLGraphStore.__new__(PostgreSQLGraphStore)
        stale = _BrainGraph("brain-a")
        store._brains = {"brain-a": stale}
        store._brains_lock = __import__("threading").RLock()
        store._db_graph_counts = MagicMock(return_value=(2, 1))

        fresh = _BrainGraph("brain-a")
        fresh.graph.add_node("a", name="Alice", labels=["PERSON"])
        fresh.graph.add_node("b", name="Bob", labels=["PERSON"])
        fresh.graph.add_edge("a", "b", key="r1", rel_type="KNOWS")
        store._reload_brain_locked = MagicMock(return_value=fresh)

        loaded = store._load_brain("brain-a")
        self.assertIs(loaded, fresh)
        store._reload_brain_locked.assert_called_once_with("brain-a")


class Neo4jUpsertContractTests(unittest.TestCase):
    def test_add_nodes_merges_by_uuid_not_name(self):
        from src.constants.kg import Node
        from src.lib.neo4j.client import Neo4jClient

        client = Neo4jClient.__new__(Neo4jClient)
        client.ensure_database = MagicMock()
        queries = []

        def _capture(query, brain_id, parameters=None):
            queries.append((query, parameters))
            return "ok"

        client._execute_query_with_retry = _capture

        node = Node(
            uuid="alice-1",
            name="Alice",
            labels=["PERSON"],
            description="v1",
            properties={},
        )
        client.add_nodes([node], "brain-a")
        self.assertEqual(len(queries), 1)
        query, parameters = queries[0]
        self.assertIn("MERGE (n:`PERSON` {uuid: $uuid})", query)
        self.assertNotIn("{name:", query)
        self.assertEqual(parameters["uuid"], "alice-1")
        self.assertEqual(parameters["props"]["name"], "Alice")

    def test_add_nodes_keeps_source_chunk_ids_as_list(self):
        from src.constants.kg import Node
        from src.lib.neo4j.client import Neo4jClient

        client = Neo4jClient.__new__(Neo4jClient)
        client.ensure_database = MagicMock()
        queries = []

        def _capture(query, brain_id, parameters=None):
            queries.append((query, parameters))
            return "ok"

        client._execute_query_with_retry = _capture

        node = Node(
            uuid="alice-1",
            name="Alice",
            labels=["PERSON"],
            properties={"source_chunk_ids": ["chunk-1", "chunk-2"]},
        )
        client.add_nodes([node], "brain-a")
        query, parameters = queries[0]
        self.assertEqual(parameters["source_chunk_ids"], ["chunk-1", "chunk-2"])
        self.assertIn("coalesce(n.source_chunk_ids, [])", query)
        self.assertNotIn("CASE WHEN n.source_chunk_ids IS NULL", query)

    def test_shared_database_stamps_and_filters_brain_id(self):
        from src.constants.kg import IdentificationParams, Node
        from src.lib.neo4j.client import Neo4jClient

        client = Neo4jClient.__new__(Neo4jClient)
        client.ensure_database = MagicMock()
        queries = []

        def _capture(query, brain_id, parameters=None):
            queries.append((query, parameters))
            return "ok"

        client._execute_query_with_retry = _capture
        client._shared_database = lambda: True

        node = Node(
            uuid="alice-1",
            name="Alice",
            labels=["PERSON"],
            properties={},
        )
        client.add_nodes([node], "kimi3s5")
        _, parameters = queries[0]
        self.assertEqual(parameters["props"]["brain_id"], "kimi3s5")

        captured = {}

        def _query(query, parameters_=None, database_=None):
            captured["query"] = query
            captured["parameters"] = parameters_
            class _Result:
                records = []
            return _Result()

        client.driver = MagicMock()
        client.driver.execute_query = _query
        client.get_by_identification_params(
            IdentificationParams(name="Alice", entity_types=["PERSON"]),
            "kimi3s5",
            entity_types=["PERSON"],
        )
        self.assertIn("n.brain_id = $brain_id", captured["query"])
        self.assertEqual(captured["parameters"]["brain_id"], "kimi3s5")
        merge_query, merge_params = queries[0]
        self.assertIn("MERGE (n:`PERSON` {uuid: $uuid, brain_id: $brain_id})", merge_query)
        self.assertEqual(merge_params["brain_id"], "kimi3s5")

    def test_add_relationship_merges_by_endpoint_and_relationship_uuid(self):
        from src.constants.kg import Node, Predicate
        from src.lib.neo4j.client import Neo4jClient

        client = Neo4jClient.__new__(Neo4jClient)
        client.ensure_database = MagicMock()
        client.driver = MagicMock()

        subject = Node(uuid="a", name="Alice", labels=["PERSON"], properties={})
        obj = Node(uuid="b", name="Widget", labels=["PRODUCT"], properties={})
        predicate = Predicate(
            uuid="rel-1",
            name="OWNS",
            description="owns",
            properties={"v_id": "v1"},
            flow_key="flow-1",
        )
        client.add_relationship(subject, predicate, obj, "brain-a")
        call = client.driver.execute_query.call_args
        query = call.args[0]
        parameters = call.kwargs["parameters_"]
        self.assertIn("MATCH (a:`PERSON` {uuid: $subject_uuid})", query)
        self.assertIn("MATCH (b:`PRODUCT` {uuid: $object_uuid})", query)
        self.assertIn("MERGE (a)-[r:`OWNS` {uuid: $predicate_uuid}]->(b)", query)
        self.assertEqual(parameters["subject_uuid"], "a")
        self.assertEqual(parameters["object_uuid"], "b")
        self.assertEqual(parameters["predicate_uuid"], "rel-1")

    def _shared_client(self):
        from src.lib.neo4j.client import Neo4jClient

        client = Neo4jClient.__new__(Neo4jClient)
        client.ensure_database = MagicMock()
        client._shared_database = lambda: True
        captured = []

        def _query(query, parameters_=None, database_=None):
            captured.append((query, parameters_, database_))

            class _Result:
                records = []

            return _Result()

        client.driver = MagicMock()
        client.driver.execute_query = _query
        return client, captured

    def test_hub_bridges_filter_brain_id_when_shared(self):
        client, captured = self._shared_client()
        client.get_hub_bridges(["event-a"], "locomobeatconv26")
        query, parameters, _ = captured[0]
        self.assertIn("a.brain_id = $brain_id", query)
        self.assertIn("b.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "locomobeatconv26")
        self.assertEqual(parameters["uuids"], ["event-a"])

    def test_event_hub_facts_filter_brain_id_when_shared(self):
        client, captured = self._shared_client()
        client.get_event_hub_facts(["event-a"], "locomobeatconv26")
        query, parameters, _ = captured[0]
        self.assertIn("n.brain_id = $brain_id", query)
        self.assertIn("m.brain_id = $brain_id", query)
        self.assertIn("b.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "locomobeatconv26")

    def test_get_triples_by_uuid_filter_brain_id_when_shared(self):
        client, captured = self._shared_client()
        client.get_triples_by_uuid(["rel-a"], "beambeat1m15")
        query, parameters, _ = captured[0]
        self.assertIn("n.brain_id = $brain_id", query)
        self.assertIn("m.brain_id = $brain_id", query)
        self.assertIn("`TARGETED`", query)
        self.assertIn("`OCCURRED_WITHIN`", query)
        self.assertEqual(parameters["brain_id"], "beambeat1m15")
        self.assertEqual(parameters["uuids"], ["rel-a"])
        self.assertGreaterEqual(len(captured), 2)
        fallback, fallback_params, _ = captured[1]
        self.assertIn("MATCH (n)-[r]-(m) WHERE r['uuid'] IN $uuids", fallback)
        self.assertEqual(fallback_params["uuids"], ["rel-a"])

    def test_get_neighbors_typed_labels_and_brain_id_when_shared(self):
        client, captured = self._shared_client()
        client.get_neighbors(["node-a"], "beambeat1m18")
        self.assertGreaterEqual(len(captured), 1)
        query, parameters, _ = captured[0]
        self.assertIn("`PERSON`", query)
        self.assertIn("`CONCEPT`", query)
        self.assertIn("`RESOURCE`", query)
        self.assertIn("`SKILL`", query)
        self.assertIn("n.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "beambeat1m18")
        self.assertEqual(parameters["uuids"], ["node-a"])
        self.assertGreaterEqual(len(captured), 2)
        fallback, fallback_params, _ = captured[1]
        self.assertIn("MATCH (n)-[r]-(c)", fallback)
        self.assertEqual(fallback_params["uuids"], ["node-a"])

    def test_get_triples_by_uuid_includes_caller_rel_type(self):
        client, captured = self._shared_client()
        client.get_triples_by_uuid(
            ["rel-a"], "beambeat1m18", rel_types=["CUSTOM_EDGE"]
        )
        query, _, _ = captured[0]
        self.assertIn("`CUSTOM_EDGE`", query)
        self.assertIn("`TARGETED`", query)

    def test_update_properties_relationship_filter_brain_id_when_shared(self):
        client, captured = self._shared_client()
        client.update_properties(
            "rel-a",
            "relationship",
            "beambeat1m18",
            {"deprecated": True},
            [],
        )
        query, parameters, _ = captured[0]
        self.assertIn("MATCH (n)-[t]->(m) WHERE t['uuid'] = $uuid", query)
        self.assertIn("n.brain_id = $brain_id", query)
        self.assertIn("m.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "beambeat1m18")
        self.assertEqual(parameters["uuid"], "rel-a")

    def test_merge_hub_bridges_unwinds_rows_when_shared(self):
        from src.core.saving.hub_bridges import HubBridge

        client, captured = self._shared_client()
        n = client._merge_hub_bridges(
            "beambeat1m2",
            [
                HubBridge("e1", "e2", "ent-a", "Alpha", 1.0),
                HubBridge("e1", "e3", "ent-a", "Alpha", 2.0),
            ],
        )
        self.assertEqual(n, 2)
        query, parameters, database = captured[0]
        self.assertIn("UNWIND $rows AS row", query)
        self.assertIn("MATCH (a:EVENT {uuid: row.event_a})", query)
        self.assertIn("MATCH (b:EVENT {uuid: row.event_b})", query)
        self.assertIn("a.brain_id = $brain_id", query)
        self.assertIn("b.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "beambeat1m2")
        self.assertEqual(len(parameters["rows"]), 2)
        self.assertEqual(database, "beambeat1m2")
        self.assertEqual(client._merge_hub_bridges("beambeat1m2", []), 0)

    def test_hub_bridge_lock_is_per_brain_rlock(self):
        client, _ = self._shared_client()
        a = client._hub_bridge_lock("beambeat1m2")
        b = client._hub_bridge_lock("beambeat1m2")
        c = client._hub_bridge_lock("beambeat1m3")
        self.assertIs(a, b)
        self.assertIsNot(a, c)
        self.assertTrue(a.acquire(blocking=False))
        self.assertTrue(a.acquire(blocking=False))
        a.release()
        a.release()

    def test_rebuild_hub_bridges_scopes_delete_to_brain_when_shared(self):
        client, captured = self._shared_client()
        client.rebuild_hub_bridge_index("locomobeatconv26")
        row_query, row_params, _ = captured[0]
        self.assertIn("event.brain_id = $brain_id", row_query)
        self.assertIn("entity.brain_id = $brain_id", row_query)
        self.assertEqual(row_params["brain_id"], "locomobeatconv26")
        delete_query, delete_params, _ = captured[1]
        self.assertIn("a.brain_id = $brain_id", delete_query)
        self.assertIn("b.brain_id = $brain_id", delete_query)
        self.assertNotIn("MATCH ()-[r:HUB_BRIDGE]->() DELETE r", delete_query)
        self.assertEqual(delete_params["brain_id"], "locomobeatconv26")

    def test_get_by_uuid_filters_brain_id_when_shared(self):
        client, captured = self._shared_client()
        client.get_by_uuid("caroline", "locomobeatconv26")
        query, parameters, _ = captured[0]
        self.assertIn("`PERSON`", query)
        self.assertIn("`RESOURCE`", query)
        self.assertIn("`SKILL`", query)
        self.assertIn("n.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "locomobeatconv26")
        self.assertEqual(parameters["uuid"], "caroline")
        self.assertGreaterEqual(len(captured), 2)
        fallback, fallback_params, _ = captured[1]
        self.assertIn("MATCH (n) WHERE n['uuid'] = $uuid", fallback)
        self.assertEqual(fallback_params["uuid"], "caroline")

    def test_get_by_uuids_typed_labels_and_brain_id_when_shared(self):
        client, captured = self._shared_client()
        client.get_by_uuids(["caroline", "widget"], "beambeat1m3")
        query, parameters, _ = captured[0]
        self.assertIn("`PERSON`", query)
        self.assertIn("`RESOURCE`", query)
        self.assertIn("n.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "beambeat1m3")
        self.assertEqual(parameters["uuids"], ["caroline", "widget"])
        self.assertGreaterEqual(len(captured), 2)
        fallback, fallback_params, _ = captured[1]
        self.assertIn("MATCH (n) WHERE n['uuid'] IN $uuids", fallback)
        self.assertEqual(fallback_params["uuids"], ["caroline", "widget"])

    def test_update_node_typed_uuid_and_brain_id_when_shared(self):
        client, captured = self._shared_client()
        client.update_node("caroline", "beambeat1m3", new_name="Caroline")
        query, parameters, _ = captured[0]
        self.assertIn("`PERSON`", query)
        self.assertIn("`RESOURCE`", query)
        self.assertIn("n.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "beambeat1m3")
        self.assertEqual(parameters["uuid"], "caroline")
        self.assertGreaterEqual(len(captured), 2)
        fallback, fallback_params, _ = captured[1]
        self.assertIn("MATCH (n)", fallback)
        self.assertIn("WHERE n['uuid'] = $uuid", fallback)
        self.assertEqual(fallback_params["uuid"], "caroline")

    def test_clear_brain_data_scopes_to_brain_when_shared(self):
        client, captured = self._shared_client()
        client._verify_database_accessible = MagicMock(return_value=True)
        client.clear_brain_data("locomobeatconv26")
        query, parameters, _ = captured[0]
        self.assertIn("MATCH (node {brain_id: $brain_id}) DETACH DELETE node", query)
        self.assertNotEqual(query.strip(), "MATCH (node) DETACH DELETE node")
        self.assertEqual(parameters["brain_id"], "locomobeatconv26")

    def test_add_relationship_matches_brain_id_when_shared(self):
        from src.constants.kg import Node, Predicate

        client, captured = self._shared_client()
        subject = Node(uuid="a", name="Alice", labels=["PERSON"], properties={})
        obj = Node(uuid="b", name="Widget", labels=["PRODUCT"], properties={})
        predicate = Predicate(
            uuid="rel-1",
            name="OWNS",
            description="owns",
            properties={"v_id": "v1"},
            flow_key="flow-1",
        )
        client.add_relationship(subject, predicate, obj, "locomobeatconv26")
        query, parameters, _ = captured[0]
        self.assertIn("MATCH (a:`PERSON` {uuid: $subject_uuid})", query)
        self.assertIn("MATCH (b:`PRODUCT` {uuid: $object_uuid})", query)
        self.assertIn("a.brain_id = $brain_id", query)
        self.assertIn("b.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "locomobeatconv26")

    def test_batch_writes_unwinds_add_relationship(self):
        from src.constants.kg import Node, Predicate

        client, captured = self._shared_client()
        subject = Node(uuid="a", name="Alice", labels=["PERSON"], properties={})
        obj = Node(uuid="b", name="Widget", labels=["PRODUCT"], properties={})
        first = Predicate(
            uuid="rel-1",
            name="OWNS",
            description="owns",
            properties={"v_id": "v1"},
            flow_key="flow-1",
        )
        second = Predicate(
            uuid="rel-2",
            name="OWNS",
            description="owns too",
            properties={"v_id": "v2"},
            flow_key="flow-2",
        )
        with client.batch_writes("locomobeatconv26"):
            client.add_relationship(subject, first, obj, "locomobeatconv26")
            client.add_relationship(subject, second, obj, "locomobeatconv26")
            self.assertEqual(captured, [])
        self.assertEqual(len(captured), 1)
        query, parameters, database = captured[0]
        self.assertIn("UNWIND $rows AS row", query)
        self.assertIn("MATCH (a:`PERSON` {uuid: row.subject_uuid})", query)
        self.assertIn("MATCH (b:`PRODUCT` {uuid: row.object_uuid})", query)
        self.assertIn("MERGE (a)-[r:`OWNS` {uuid: row.predicate_uuid}]->(b)", query)
        self.assertIn("a.brain_id = $brain_id", query)
        self.assertEqual(parameters["brain_id"], "locomobeatconv26")
        self.assertEqual(database, "locomobeatconv26")
        self.assertEqual(len(parameters["rows"]), 2)
        self.assertEqual(parameters["rows"][0]["predicate_uuid"], "rel-1")
        self.assertEqual(parameters["rows"][1]["predicate_uuid"], "rel-2")


if __name__ == "__main__":
    unittest.main()
