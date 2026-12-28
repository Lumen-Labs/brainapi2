import os
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.constants.kg import GraphSummary
from src.lib.neo4j.client import Neo4jClient
from src.services.api.errors import install_error_handlers
from src.services.api.middlewares.auth import BrainPATMiddleware
from src.services.api.middlewares.brains import BrainMiddleware
from src.services.api.routes.meta import meta_router

try:
    from src.lib.postgresql.graph_store import PostgreSQLGraphStore, _BrainGraph

    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False


def _summary() -> GraphSummary:
    return GraphSummary.from_counts(
        5, 3, {"PERSON": 3, "EVENT": 2}, {"ATTENDED": 2, "KNOWS": 1}
    )


class GraphSummaryModelTests(unittest.TestCase):
    def test_sorts_by_count_then_name_and_drops_empty_entries(self):
        summary = GraphSummary.from_counts(
            10,
            4,
            {"PERSON": 2, "EVENT": 5, "ORG": 2, "GONE": 0, "": 3},
            {"KNOWS": 1, "WORKS_AT": 3, "": 2, "OLD": 0},
        )
        self.assertEqual(
            summary.model_dump(),
            {
                "nodes": 10,
                "relationships": 4,
                "entity_labels": [
                    {"label": "EVENT", "count": 5},
                    {"label": "ORG", "count": 2},
                    {"label": "PERSON", "count": 2},
                ],
                "relationship_types": [
                    {"type": "WORKS_AT", "count": 3},
                    {"type": "KNOWS", "count": 1},
                ],
            },
        )


def _record(**values):
    return values


class Neo4jGraphSummaryTests(unittest.TestCase):
    def _client(self, tokens, counts):
        client = object.__new__(Neo4jClient)
        client.driver = MagicMock()
        client.driver.execute_query.side_effect = [
            Mock(records=tokens),
            Mock(records=counts),
        ]
        client.ensure_database = Mock()
        client._shared_database = lambda: False
        return client

    def test_counts_every_label_and_type_from_count_store_patterns(self):
        client = self._client(
            tokens=[
                _record(kind="label", name="PERSON"),
                _record(kind="label", name="we`ird"),
                _record(kind="type", name="KNOWS"),
            ],
            counts=[
                _record(kind="nodes", name="", count=7),
                _record(kind="relationships", name="", count=4),
                _record(kind="label", name="PERSON", count=6),
                _record(kind="label", name="we`ird", count=1),
                _record(kind="type", name="KNOWS", count=4),
            ],
        )

        summary = client.get_graph_summary("acme")

        client.ensure_database.assert_called_once_with("acme")
        self.assertEqual(summary.nodes, 7)
        self.assertEqual(summary.relationships, 4)
        self.assertEqual(
            [(item.label, item.count) for item in summary.entity_labels],
            [("PERSON", 6), ("we`ird", 1)],
        )
        self.assertEqual(
            [(item.type, item.count) for item in summary.relationship_types],
            [("KNOWS", 4)],
        )
        calls = client.driver.execute_query.call_args_list
        self.assertTrue(all(call.kwargs["database_"] == "acme" for call in calls))
        count_query = calls[1].args[0]
        self.assertIn("MATCH (n:`PERSON`) WITH count(n) AS count", count_query)
        self.assertIn("MATCH (n:`we``ird`) WITH count(n) AS count", count_query)
        self.assertIn("MATCH ()-[r:`KNOWS`]->() WITH count(r) AS count", count_query)
        self.assertIn("MATCH (n) WITH count(n) AS count", count_query)
        self.assertIn("MATCH ()-[r]->() WITH count(r) AS count", count_query)
        for part in count_query.split("UNION ALL"):
            self.assertRegex(
                part.strip(), r"^MATCH \S+ WITH count\([nr]\) AS count RETURN "
            )
        self.assertNotIn("UNWIND", count_query)
        self.assertNotIn("labels(n)", count_query)
        self.assertEqual(
            calls[1].kwargs["parameters_"],
            {"label_0": "PERSON", "label_1": "we`ird", "type_0": "KNOWS"},
        )

    def test_shared_database_filters_counts_by_brain_id(self):
        client = self._client(
            tokens=[
                _record(kind="label", name="EVENT"),
                _record(kind="type", name="MADE"),
            ],
            counts=[
                _record(kind="nodes", name="", count=3),
                _record(kind="relationships", name="", count=2),
                _record(kind="label", name="EVENT", count=2),
                _record(kind="type", name="MADE", count=2),
            ],
        )
        client._shared_database = lambda: True

        summary = client.get_graph_summary("cab23c")

        self.assertEqual(summary.nodes, 3)
        self.assertEqual(summary.relationships, 2)
        self.assertEqual(
            [(item.label, item.count) for item in summary.entity_labels],
            [("EVENT", 2)],
        )
        count_query = client.driver.execute_query.call_args_list[1].args[0]
        self.assertIn("{brain_id: $brain_id}", count_query)
        self.assertIn("MATCH (n {brain_id: $brain_id}) WITH count(n) AS count", count_query)
        self.assertIn(
            "MATCH (n {brain_id: $brain_id})-[r]->() WITH count(r) AS count",
            count_query,
        )
        self.assertIn(
            "MATCH (n:`EVENT` {brain_id: $brain_id}) WITH count(n) AS count",
            count_query,
        )
        self.assertEqual(
            client.driver.execute_query.call_args_list[1].kwargs["parameters_"]["brain_id"],
            "cab23c",
        )

    def test_empty_database_returns_zero_totals(self):
        client = self._client(
            tokens=[],
            counts=[
                _record(kind="nodes", name="", count=0),
                _record(kind="relationships", name="", count=0),
            ],
        )

        summary = client.get_graph_summary("empty")

        self.assertEqual(summary.model_dump()["nodes"], 0)
        self.assertEqual(summary.entity_labels, [])
        self.assertEqual(summary.relationship_types, [])


class _FakeCursor:
    def __init__(self, results):
        self._results = list(results)
        self._current = None
        self.executed: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.executed.append(sql)
        self._current = self._results.pop(0)

    def fetchone(self):
        return self._current[0]

    def fetchall(self):
        return self._current


@unittest.skipUnless(DEPS_AVAILABLE, "postgresql/networkx dependencies unavailable")
class PostgreSQLGraphSummaryTests(unittest.TestCase):
    def _store(self, results):
        store = object.__new__(PostgreSQLGraphStore)
        cursor = _FakeCursor(results)
        connection = MagicMock()
        connection.cursor.return_value = cursor
        connected_brains: list[str] = []

        @contextmanager
        def fake_connection(brain_id):
            connected_brains.append(brain_id)
            yield connection

        store._connection = fake_connection
        store._load_brain = Mock(side_effect=AssertionError("graph was loaded"))
        return store, cursor, connected_brains

    def test_aggregates_in_sql_without_loading_the_graph(self):
        store, cursor, connected_brains = self._store(
            [
                [(5,)],
                [(3,)],
                [("PERSON", 3), ("EVENT", 2)],
                [("ATTENDED", 2), ("KNOWS", 1)],
            ]
        )

        summary = store.graph_summary("acme")

        self.assertEqual(connected_brains, ["acme"])
        self.assertEqual(summary, _summary())
        self.assertIn("jsonb_array_elements_text", cursor.executed[2])
        self.assertIn("GROUP BY rel_type", cursor.executed[3])
        store._load_brain.assert_not_called()

    def test_empty_brain_returns_zero_totals(self):
        store, _, _ = self._store([[(0,)], [(0,)], [], []])

        summary = store.graph_summary("empty")

        self.assertEqual(summary, GraphSummary.from_counts(0, 0, {}, {}))
        store._load_brain.assert_not_called()

    def test_nodes_without_persisted_relationships_use_hydrated_graph(self):
        store, cursor, _ = self._store([[(2,)], [(0,)]])
        brain = _BrainGraph("legacy")
        brain.graph.add_node("A", labels=["PERSON"])
        brain.graph.add_node("B", labels=["PERSON", "ORG"])
        brain.graph.add_edge("A", "B", key="r1", rel_type="WORKS_AT")
        store._load_brain = Mock(return_value=brain)

        summary = store.graph_summary("legacy")

        store._load_brain.assert_called_once_with("legacy")
        self.assertEqual(len(cursor.executed), 2)
        self.assertEqual(
            summary,
            GraphSummary.from_counts(2, 1, {"PERSON": 2, "ORG": 1}, {"WORKS_AT": 1}),
        )

    def test_summarize_brain_counts_duplicate_labels_once(self):
        store = object.__new__(PostgreSQLGraphStore)
        brain = _BrainGraph("acme")
        brain.graph.add_node("A", labels=["PERSON", "PERSON"])
        brain.graph.add_node("B", labels=[])
        brain.graph.add_edge("A", "B", key="r1", rel_type="")

        summary = store.summarize_brain(brain)

        self.assertEqual(summary, GraphSummary.from_counts(2, 1, {"PERSON": 1}, {}))


def _meta_app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)
    app.add_middleware(BrainPATMiddleware)
    app.add_middleware(BrainMiddleware)
    app.include_router(meta_router)
    return app


def _cache_get(key, brain_id=None):
    return {
        "brain:acme": "acme-id",
        "brain:other": "other-id",
    }.get(key)


class MetaSummaryRouteTests(unittest.TestCase):
    def _get(self, headers):
        cache = Mock()
        cache.get.side_effect = _cache_get
        graph = Mock()
        graph.get_graph_summary.return_value = _summary()
        with patch.dict(os.environ, {"BRAINPAT_TOKEN": "system-token"}), patch(
            "src.services.api.middlewares.auth.data_adapter.get_brain",
            side_effect=lambda name_key: Mock(pat=f"{name_key}-pat"),
        ), patch("src.services.api.middlewares.brains.cache_adapter", cache), patch(
            "src.services.api.controllers.meta.graph_adapter", graph
        ):
            response = TestClient(_meta_app()).get("/meta/summary", headers=headers)
        return response, graph

    def test_returns_summary_for_the_selected_brain(self):
        response, graph = self._get({"BrainPAT": "acme-pat", "X-Brain-ID": "acme"})

        self.assertEqual(response.status_code, 200)
        graph.get_graph_summary.assert_called_once_with("acme")
        self.assertEqual(
            response.json(),
            {
                "brain_id": "acme",
                "nodes": 5,
                "relationships": 3,
                "entity_labels": [
                    {"label": "PERSON", "count": 3},
                    {"label": "EVENT", "count": 2},
                ],
                "relationship_types": [
                    {"type": "ATTENDED", "count": 2},
                    {"type": "KNOWS", "count": 1},
                ],
            },
        )

    def test_accepts_bearer_token(self):
        response, graph = self._get(
            {"Authorization": "Bearer acme-pat", "X-Brain-ID": "acme"}
        )

        self.assertEqual(response.status_code, 200)
        graph.get_graph_summary.assert_called_once_with("acme")

    def test_rejects_a_pat_scoped_to_another_brain(self):
        response, graph = self._get({"BrainPAT": "acme-pat", "X-Brain-ID": "other"})

        self.assertEqual(response.status_code, 401)
        graph.get_graph_summary.assert_not_called()

    def test_rejects_missing_credentials(self):
        response, graph = self._get({"X-Brain-ID": "acme"})

        self.assertEqual(response.status_code, 401)
        graph.get_graph_summary.assert_not_called()

    def test_openapi_documents_typed_get_only_operation(self):
        from src.services.api.app import app

        app.openapi_schema = None
        schema = app.openapi()
        path_item = schema["paths"]["/meta/summary"]
        self.assertEqual(set(path_item), {"get"})
        success = path_item["get"]["responses"]["200"]["content"]["application/json"]
        self.assertEqual(
            success["schema"]["$ref"], "#/components/schemas/GraphSummaryResponse"
        )
        properties = schema["components"]["schemas"]["GraphSummaryResponse"][
            "properties"
        ]
        self.assertEqual(
            set(properties),
            {"brain_id", "nodes", "relationships", "entity_labels", "relationship_types"},
        )


if __name__ == "__main__":
    unittest.main()
