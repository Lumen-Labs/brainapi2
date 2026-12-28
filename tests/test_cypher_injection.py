import os
import sys
import unittest
from unittest.mock import MagicMock, Mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.constants.kg import IdentificationParams, Node, Predicate
from src.lib.neo4j.client import Neo4jClient

try:
    from src.lib.postgresql.data import PostgreSQLDataClient
    from src.lib.postgresql.graph_store import _BrainGraph
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    POSTGRES_DEPS_AVAILABLE = True
except ImportError:
    POSTGRES_DEPS_AVAILABLE = False


QUOTE_BREAKOUT = "x') DETACH DELETE n //"
BACKSLASH_BREAKOUT = "x\\' OR true WITH n DETACH DELETE n //"
DOUBLE_QUOTE_BREAKOUT = 'x"] DETACH DELETE n //'
LABEL_BREAKOUT = "PERSON`) DETACH DELETE n //"
PAYLOADS = [QUOTE_BREAKOUT, BACKSLASH_BREAKOUT, DOUBLE_QUOTE_BREAKOUT, LABEL_BREAKOUT]


class _RecordingDriver:
    def __init__(self):
        self.calls = []

    def execute_query(self, query, parameters_=None, database_=None, **kwargs):
        self.calls.append((query, dict(parameters_ or {})))
        return Mock(records=[])


def _client():
    client = object.__new__(Neo4jClient)
    client.driver = _RecordingDriver()
    client.ensure_database = Mock()
    return client


class Neo4jInjectionTestCase(unittest.TestCase):
    def assert_queries_are_clean(self, client):
        self.assertTrue(client.driver.calls, "expected at least one query")
        for query, _ in client.driver.calls:
            self.assertNotIn("DETACH DELETE", query)
            for payload in PAYLOADS:
                self.assertNotIn(payload, query)
            self.assertNotIn("\\", query)

    def all_parameter_values(self, client):
        values = []

        def _walk(value):
            if isinstance(value, dict):
                for item in value.values():
                    _walk(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    _walk(item)
            else:
                values.append(value)

        for _, parameters in client.driver.calls:
            _walk(parameters)
        return values


class SearchRelationshipsInjectionTests(Neo4jInjectionTestCase):
    def test_every_search_target_parameterizes_query_text(self):
        for target in [
            "all",
            "node_name",
            "to_node_name",
            "relationship_description",
            "relationship_name",
        ]:
            for payload in PAYLOADS:
                client = _client()
                client.search_relationships(
                    "brain-a",
                    query_text=payload,
                    query_search_target=target,
                )
                self.assert_queries_are_clean(client)
                for _, parameters in client.driver.calls:
                    self.assertEqual(parameters["query_text"], payload)

    def test_filters_are_parameters(self):
        client = _client()
        client.search_relationships(
            "brain-a",
            limit=5,
            skip=10,
            relationship_types=[QUOTE_BREAKOUT],
            from_node_labels=[LABEL_BREAKOUT],
            to_node_labels=[DOUBLE_QUOTE_BREAKOUT],
            relationship_uuids=[BACKSLASH_BREAKOUT],
            query_text=QUOTE_BREAKOUT,
        )
        self.assert_queries_are_clean(client)
        _, parameters = client.driver.calls[0]
        self.assertEqual(parameters["relationship_types"], [QUOTE_BREAKOUT])
        self.assertEqual(parameters["relationship_uuids"], [BACKSLASH_BREAKOUT])
        self.assertEqual(parameters["skip"], 10)
        self.assertEqual(parameters["limit"], 5)
        self.assertNotIn("`", parameters["from_node_labels"][0])

    def test_skip_and_limit_must_be_integers(self):
        client = _client()
        with self.assertRaises(ValueError):
            client.search_relationships("brain-a", skip="0 MATCH (n) DETACH DELETE n")
        with self.assertRaises(ValueError):
            client.search_relationships("brain-a", limit="1 MATCH (n) DETACH DELETE n")
        self.assertEqual(client.driver.calls, [])

    def test_total_counts_each_relationship_once(self):
        client = _client()
        client.search_relationships("brain-a", query_text="alice")
        list_query, _ = client.driver.calls[0]
        count_query, _ = client.driver.calls[1]
        self.assertIn("MATCH (n)-[r]->(m)", list_query)
        self.assertIn("MATCH (n)-[r]->(m)", count_query)
        self.assertNotIn("(n)-[r]-(m)", count_query)

    def test_search_targets_hit_the_intended_fields(self):
        expectations = {
            "node_name": "toLower(n['name']) CONTAINS toLower($query_text)",
            "to_node_name": "toLower(m['name']) CONTAINS toLower($query_text)",
            "relationship_description": "toLower(r['description']) CONTAINS toLower($query_text)",
            "relationship_name": "toLower(type(r)) CONTAINS toLower($query_text)",
        }
        for target, fragment in expectations.items():
            client = _client()
            client.search_relationships(
                "brain-a", query_text="x", query_search_target=target
            )
            self.assertIn(fragment, client.driver.calls[0][0])


class Neo4jReadPathInjectionTests(Neo4jInjectionTestCase):
    def test_search_entities(self):
        client = _client()
        client.search_entities(
            "brain-a",
            node_labels=[LABEL_BREAKOUT],
            node_uuids=[QUOTE_BREAKOUT],
            query_text=BACKSLASH_BREAKOUT,
        )
        self.assert_queries_are_clean(client)
        values = self.all_parameter_values(client)
        self.assertIn(QUOTE_BREAKOUT, values)
        self.assertIn(BACKSLASH_BREAKOUT, values)

    def test_node_text_search(self):
        client = _client()
        client.node_text_search(BACKSLASH_BREAKOUT, "brain-a")
        self.assert_queries_are_clean(client)
        self.assertIn(BACKSLASH_BREAKOUT, self.all_parameter_values(client))

    def test_get_nodes_by_uuid_with_relationship_filters(self):
        client = _client()
        client.get_nodes_by_uuid(
            [QUOTE_BREAKOUT, DOUBLE_QUOTE_BREAKOUT],
            "brain-a",
            with_relationships=True,
            relationships_depth=2,
            relationships_type=[LABEL_BREAKOUT],
            preferred_labels=[LABEL_BREAKOUT],
        )
        self.assert_queries_are_clean(client)
        query, parameters = client.driver.calls[0]
        self.assertIn("[r*1..2]", query)
        self.assertEqual(parameters["relationship_types"], [LABEL_BREAKOUT])

    def test_get_nodes_by_uuid_rejects_non_integer_depth(self):
        client = _client()
        with self.assertRaises(ValueError):
            client.get_nodes_by_uuid(
                ["a"],
                "brain-a",
                with_relationships=True,
                relationships_depth="1]-(m) DETACH DELETE m //",
            )
        self.assertEqual(client.driver.calls, [])

    def test_uuid_list_reads(self):
        client = _client()
        client.get_by_uuids([QUOTE_BREAKOUT, DOUBLE_QUOTE_BREAKOUT], "brain-a")
        client.get_neighbors(
            [QUOTE_BREAKOUT], "brain-a", limit=3, of_types=[LABEL_BREAKOUT]
        )
        client.get_neighbor_node_tuples(
            QUOTE_BREAKOUT, [DOUBLE_QUOTE_BREAKOUT], "brain-a"
        )
        client.get_connected_nodes(
            "brain-a", uuids=[QUOTE_BREAKOUT], with_labels=[LABEL_BREAKOUT]
        )
        client.get_connected_nodes(
            "brain-a",
            node=Node(uuid=BACKSLASH_BREAKOUT, name="n", labels=["PERSON"]),
        )
        client.get_event_centric_neighbors([QUOTE_BREAKOUT], "brain-a")
        client.get_triples_by_uuid([DOUBLE_QUOTE_BREAKOUT], "brain-a")
        client.list_relationships(QUOTE_BREAKOUT, BACKSLASH_BREAKOUT, "brain-a")
        client.get_event_hub_facts([QUOTE_BREAKOUT], "brain-a")
        self.assert_queries_are_clean(client)
        values = self.all_parameter_values(client)
        for payload in PAYLOADS:
            self.assertIn(payload, values)

    def test_get_connected_nodes_labels_without_identification_is_valid(self):
        client = _client()
        client.get_connected_nodes("brain-a", with_labels=["PERSON"])
        query, _ = client.driver.calls[0]
        self.assertIn("WHERE ANY(l IN labels(m) WHERE l IN $with_labels)", query)

    def test_identification_params_keys_and_values(self):
        client = _client()
        params = IdentificationParams(name=QUOTE_BREAKOUT, **{"x = 1 OR true //": "v"})
        client.get_by_identification_params(
            params, "brain-a", entity_types=[LABEL_BREAKOUT]
        )
        self.assert_queries_are_clean(client)
        query, parameters = client.driver.calls[0]
        self.assertNotIn("OR true", query)
        self.assertIn(QUOTE_BREAKOUT, parameters.values())

    def test_search_graph_and_check_node_existence(self):
        client = _client()
        client.search_graph(
            [
                Node(uuid="1", name=QUOTE_BREAKOUT, labels=[LABEL_BREAKOUT]),
                Node(uuid="2", name=BACKSLASH_BREAKOUT, labels=["ORG"]),
            ],
            "brain-a",
        )
        client.check_node_existence(
            QUOTE_BREAKOUT, BACKSLASH_BREAKOUT, [LABEL_BREAKOUT], "brain-a"
        )
        self.assert_queries_are_clean(client)
        values = self.all_parameter_values(client)
        self.assertIn(QUOTE_BREAKOUT, values)
        self.assertIn(BACKSLASH_BREAKOUT, values)


class Neo4jWritePathInjectionTests(Neo4jInjectionTestCase):
    def test_add_nodes_parameterizes_values_and_property_keys(self):
        client = _client()
        client._execute_query_with_retry = lambda query, brain_id, parameters=None: (
            client.driver.calls.append((query, dict(parameters or {})))
        )
        node = Node(
            uuid=QUOTE_BREAKOUT,
            name=BACKSLASH_BREAKOUT,
            labels=[LABEL_BREAKOUT, "Org-Unit"],
            description=DOUBLE_QUOTE_BREAKOUT,
            properties={
                "role": QUOTE_BREAKOUT,
                "x} SET n.pwned = true //": "v",
                "aliases": ["a", "b"],
            },
        )
        client.add_nodes([node], "brain-a")
        self.assert_queries_are_clean(client)
        query, parameters = client.driver.calls[0]
        self.assertNotIn("pwned", query)
        self.assertIn("MERGE (n:`PERSON___DETACH_DELETE_N___`:`ORG_UNIT` {uuid: $uuid})", query)
        self.assertEqual(parameters["uuid"], QUOTE_BREAKOUT)
        self.assertEqual(parameters["description"], DOUBLE_QUOTE_BREAKOUT)
        self.assertEqual(parameters["props"]["name"], BACKSLASH_BREAKOUT)
        self.assertEqual(parameters["props"]["role"], QUOTE_BREAKOUT)
        self.assertEqual(parameters["aliases"], ["a", "b"])

    def test_add_relationship(self):
        client = _client()
        subject = Node(uuid=QUOTE_BREAKOUT, name="a", labels=["PERSON"])
        obj = Node(uuid=BACKSLASH_BREAKOUT, name="b", labels=["ORG"])
        predicate = Predicate(
            uuid=DOUBLE_QUOTE_BREAKOUT,
            name=LABEL_BREAKOUT,
            description=QUOTE_BREAKOUT,
            flow_key=BACKSLASH_BREAKOUT,
            properties={"v_id": QUOTE_BREAKOUT},
        )
        client.add_relationship(subject, predicate, obj, "brain-a")
        self.assert_queries_are_clean(client)
        query, parameters = client.driver.calls[0]
        self.assertIn("[r:`PERSON___DETACH_DELETE_N___` {uuid: $predicate_uuid}]", query)
        self.assertEqual(parameters["description"], QUOTE_BREAKOUT)
        self.assertEqual(parameters["flow_key"], BACKSLASH_BREAKOUT)

    def test_deprecate_relationship(self):
        client = _client()
        client.deprecate_relationship(
            Node(uuid="1", name=QUOTE_BREAKOUT, labels=[LABEL_BREAKOUT]),
            Predicate(name=LABEL_BREAKOUT, description=""),
            Node(uuid="2", name=BACKSLASH_BREAKOUT, labels=["ORG"]),
            "brain-a",
        )
        self.assert_queries_are_clean(client)
        _, parameters = client.driver.calls[0]
        self.assertEqual(parameters["subject_name"], QUOTE_BREAKOUT)
        self.assertEqual(parameters["object_name"], BACKSLASH_BREAKOUT)

    def test_update_properties_sets_and_removes_through_a_map(self):
        for updating in ["node", "relationship"]:
            client = _client()
            client.update_properties(
                QUOTE_BREAKOUT,
                updating,
                "brain-a",
                {"x'] = 1 SET t.pwned = true //": BACKSLASH_BREAKOUT},
                ["y'] REMOVE t.uuid //"],
            )
            self.assert_queries_are_clean(client)
            query, parameters = client.driver.calls[0]
            self.assertNotIn("pwned", query)
            self.assertIn("SET t += $properties", query)
            self.assertIn(BACKSLASH_BREAKOUT, parameters["properties"].values())
            self.assertIn(None, parameters["properties"].values())

    def test_update_node(self):
        client = _client()
        client.get_by_uuid = Mock(
            return_value=Node(uuid="u", name="n", labels=["PERSON"], properties={})
        )
        client.update_node(
            "u",
            "brain-a",
            new_name=QUOTE_BREAKOUT,
            new_description=BACKSLASH_BREAKOUT,
            new_labels=[LABEL_BREAKOUT],
            new_properties={"k": DOUBLE_QUOTE_BREAKOUT},
            properties_to_remove=["old"],
        )
        self.assert_queries_are_clean(client)
        query, parameters = client.driver.calls[0]
        self.assertIn("REMOVE n:`PERSON`", query)
        self.assertIn("SET n:`PERSON___DETACH_DELETE_N___`", query)
        self.assertEqual(
            parameters["properties"],
            {
                "name": QUOTE_BREAKOUT,
                "description": BACKSLASH_BREAKOUT,
                "k": DOUBLE_QUOTE_BREAKOUT,
                "old": None,
            },
        )

    def test_remove_nodes_and_relationships(self):
        client = _client()
        client.remove_nodes([QUOTE_BREAKOUT, DOUBLE_QUOTE_BREAKOUT], "brain-a")
        client.remove_relationships(
            [
                ({}, {"uuid": BACKSLASH_BREAKOUT}, {}),
                (
                    {"uuid": QUOTE_BREAKOUT},
                    {"name": LABEL_BREAKOUT},
                    {"name": DOUBLE_QUOTE_BREAKOUT, "labels": [LABEL_BREAKOUT]},
                ),
            ],
            "brain-a",
        )
        self.assert_queries_are_clean(client)
        values = self.all_parameter_values(client)
        for payload in [QUOTE_BREAKOUT, DOUBLE_QUOTE_BREAKOUT, BACKSLASH_BREAKOUT]:
            self.assertIn(payload, values)
        by_uuid_query = client.driver.calls[1][0]
        by_endpoints_query = client.driver.calls[2][0]
        self.assertIn("MATCH (n)-[r]->(m) WHERE r['uuid'] IN $rel_uuids", by_uuid_query)
        self.assertIn("MATCH (n)-[r:`PERSON___DETACH_DELETE_N___`]-(m)", by_endpoints_query)

    def test_create_database_uses_parameter(self):
        client = object.__new__(Neo4jClient)
        client.driver = _RecordingDriver()
        client._verify_database_accessible = Mock(side_effect=[False, True])
        client.ensure_database("brain-a`; DROP DATABASE neo4j")
        query, parameters = client.driver.calls[0]
        self.assertEqual(query, "CREATE DATABASE $name")
        self.assertEqual(parameters["name"], "brain-a`; DROP DATABASE neo4j")


class IdentifierValidationTests(unittest.TestCase):
    def test_escape_identifier_rejects_non_word_characters(self):
        client = _client()
        for bad in ["A`B", "A\\u0060B", "A B", "A\nB", "", "A-B", None]:
            with self.assertRaises(ValueError):
                client._escape_identifier(bad)
        self.assertEqual(client._escape_identifier("PERSON_1"), "`PERSON_1`")
        self.assertEqual(client._escape_identifier("CAFÉ"), "`CAFÉ`")

    def test_label_expression_cleans_then_quotes(self):
        client = _client()
        self.assertEqual(
            client._label_expression(["person", "R&D team", "a\\u0060b"]),
            "`PERSON`:`R_D_TEAM`:`A_U0060B`",
        )
        with self.assertRaises(ValueError):
            client._label_expression([])
        with self.assertRaises(ValueError):
            client._label_expression([""])


@unittest.skipUnless(POSTGRES_DEPS_AVAILABLE, "postgresql dependencies unavailable")
class PostgresInjectionTests(unittest.TestCase):
    def test_data_search_rejects_unsafe_collection_names(self):
        client = object.__new__(PostgreSQLDataClient)
        client._brain_connection = MagicMock()
        for bad in ["chunks; DROP TABLE data_text_chunks --", "x y", "Chunks", "1x"]:
            with self.assertRaises(ValueError):
                client.search("q", "brain-a", collection=bad)
        client._brain_connection.assert_not_called()

    def test_networkx_to_node_name_target(self):
        class _Store:
            def __init__(self, brain):
                self._brain = brain

            def ensure_database(self, brain_id):
                return None

            def get_brain(self, brain_id):
                return self._brain

        brain = _BrainGraph("brain-a")
        brain.graph.add_node("A", uuid="A", name="Alice", labels=["PERSON"])
        brain.graph.add_node("B", uuid="B", name="Acme", labels=["ORG"])
        brain.graph.add_edge("A", "B", key="r1", uuid="r1", rel_type="WORKS_AT")
        client = object.__new__(NetworkXGraphClient)
        client._store = _Store(brain)
        to_hits = client.search_relationships(
            "brain-a", query_text="acme", query_search_target="to_node_name"
        )
        from_hits = client.search_relationships(
            "brain-a", query_text="acme", query_search_target="node_name"
        )
        self.assertEqual(to_hits.total, 1)
        self.assertEqual(from_hits.total, 0)


if __name__ == "__main__":
    unittest.main()
