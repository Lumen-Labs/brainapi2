import itertools
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from src.core.verification.facts import (
        entity_is_rejected,
        entity_is_verified,
        extract_verification,
    )
    from src.lib.postgresql.graph_store import _BrainGraph
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    DEPS_AVAILABLE = True
except ImportError:
    _BrainGraph = None
    NetworkXGraphClient = None
    DEPS_AVAILABLE = False


class _FakeStore:
    def __init__(self, brain):
        self._brain = brain

    def ensure_database(self, brain_id):
        return None

    def get_brain(self, brain_id):
        return self._brain


def _build_brain():
    brain = _BrainGraph("test-brain")
    brain.graph.add_node("A", uuid="A", name="Alice", labels=["Person"])
    brain.graph.add_node("B", uuid="B", name="Meeting", labels=["Event"])
    brain.graph.add_node("C", uuid="C", name="Bob", labels=["Person"])
    brain.graph.add_node("D", uuid="D", name="Elsewhere", labels=["Event"])
    brain.graph.add_edge(
        "A", "B", key="r1", uuid="r1", rel_type="CAUSED", flow_key="flow1"
    )
    brain.graph.add_edge(
        "B", "C", key="r2", uuid="r2", rel_type="LED_TO", flow_key="flow1"
    )
    brain.graph.add_edge(
        "B", "D", key="r3", uuid="r3", rel_type="UNRELATED", flow_key="other"
    )
    return brain


@unittest.skipUnless(DEPS_AVAILABLE, "postgresql/networkx dependencies unavailable")
class NetworkXEventCentricTests(unittest.TestCase):
    def _client(self):
        client = object.__new__(NetworkXGraphClient)
        client._store = _FakeStore(_build_brain())
        return client

    def test_hub_bridge_refresh_and_rebuild_skip_identity_placeholder(self):
        valid = [("event-a", "event-b", "known", "Known", 1.0)]
        for placeholder_is_event in (False, True):
            with self.subTest(placeholder_is_event=placeholder_is_event):
                brain = _BrainGraph("test-brain")
                for event in ("event-a", "event-b"):
                    brain.graph.add_node(event, labels=["Event"])
                brain.graph.add_node("known", name="Known", labels=["Person"])
                placeholder = "IDENTITY_PLACEHOLDER"
                brain.graph.add_node(
                    placeholder, labels=["Event" if placeholder_is_event else "Person"]
                )
                for event in ("event-a", "event-b"):
                    brain.graph.add_edge("known", event, rel_type="MADE")
                    if not placeholder_is_event:
                        brain.graph.add_edge(placeholder, event, rel_type="MADE")
                if placeholder_is_event:
                    brain.graph.add_edge("known", placeholder, rel_type="MADE")
                client = self._client()
                client._store = Mock(wraps=_FakeStore(brain))
                client._store.delete_hub_bridges_for_entities = Mock(return_value=0)
                client._store.upsert_hub_bridges = Mock(return_value=1)
                client._store.replace_hub_bridges = Mock(return_value=1)

                self.assertEqual(
                    client.refresh_hub_bridges_for_entities(
                        "test-brain", ["known", placeholder]
                    ),
                    1,
                )
                client._store.upsert_hub_bridges.assert_called_once_with(
                    "test-brain", valid
                )
                self.assertEqual(client.rebuild_hub_bridge_index("test-brain"), 1)
                client._store.replace_hub_bridges.assert_called_once_with(
                    "test-brain", valid
                )

    def test_event_path_records_helper_exists(self):
        self.assertTrue(hasattr(NetworkXGraphClient, "_event_path_records"))
        self.assertTrue(hasattr(NetworkXGraphClient, "_node_from_brain"))
        self.assertTrue(hasattr(NetworkXGraphClient, "_predicate_from_edge"))

    def test_get_event_centric_neighbors_returns_matching_flow_paths(self):
        client = self._client()
        results = client.get_event_centric_neighbors(["A"], "test-brain")
        self.assertEqual(len(results), 1)
        n, r1, m, r2, b = results[0]
        self.assertEqual(n.uuid, "A")
        self.assertEqual(m.uuid, "B")
        self.assertEqual(b.uuid, "C")
        self.assertEqual(r1.name, "CAUSED")
        self.assertEqual(r2.name, "LED_TO")
        self.assertEqual(r1.flow_key, "flow1")
        self.assertEqual(r2.flow_key, "flow1")

    def _hub_client(self, events=12, people=6):
        brain = _BrainGraph("test-brain")
        brain.graph.add_node("hub", uuid="hub", name="Hub", labels=["Person"])
        for event in range(events):
            name = f"event-{event}"
            brain.graph.add_node(name, uuid=name, name=name, labels=["Event"])
            brain.graph.add_edge(
                "hub",
                name,
                key=f"in-{event}",
                uuid=f"in-{event}",
                rel_type="MADE",
                flow_key=f"flow-{event}",
            )
            for person in range(people):
                target = f"person-{person}"
                brain.graph.add_node(
                    target, uuid=target, name=target, labels=["Person"]
                )
                brain.graph.add_edge(
                    name,
                    target,
                    key=f"out-{event}-{person}",
                    uuid=f"out-{event}-{person}",
                    rel_type="TARGETED",
                    flow_key=f"flow-{event}",
                    verification_state="rejected" if person == 0 else "unverified",
                )
        client = object.__new__(NetworkXGraphClient)
        client._store = _FakeStore(brain)
        return client, brain

    def test_hub_paths_build_each_node_and_edge_once(self):
        client, brain = self._hub_client()
        seeds = ["hub"] + [f"person-{person}" for person in range(6)]

        def comparable(row):
            return [part.model_dump(exclude={"last_updated"}) for part in row]

        expected = [
            comparable(
                (
                    client._node_from_brain(brain, n),
                    client._predicate_from_edge(r1, d1),
                    client._node_from_brain(brain, m),
                    client._predicate_from_edge(r2, d2),
                    client._node_from_brain(brain, b),
                )
            )
            for n, m, b, r1, r2, d1, d2 in client._event_path_records(brain, seeds)
        ]
        client._node_from_brain = Mock(wraps=client._node_from_brain)
        client._predicate_from_edge = Mock(wraps=client._predicate_from_edge)
        client._incident_edges = Mock(wraps=client._incident_edges)

        results = client.get_event_centric_neighbors(seeds, "test-brain")

        self.assertGreater(len(results), 400)
        self.assertEqual([comparable(row) for row in results], expected)
        nodes = brain.graph.number_of_nodes()
        self.assertEqual(client._node_from_brain.call_count, nodes)
        self.assertEqual(client._incident_edges.call_count, nodes)
        self.assertLessEqual(
            client._predicate_from_edge.call_count, 2 * brain.graph.number_of_edges()
        )

    def test_edges_sharing_an_id_keep_their_own_data(self):
        client = self._client()
        brain = client._store._brain
        for target, text in (("C", "first"), ("D", "second")):
            brain.graph.add_edge(
                "B",
                target,
                key=f"same-{target}",
                uuid="same",
                rel_type="NOTED",
                description=text,
                flow_key="flow1",
            )
        found = {
            row[4].uuid: row[3].description
            for row in client.get_event_centric_neighbors(["A"], "test-brain")
            if row[3].uuid == "same"
        }
        self.assertEqual(found, {"C": "first", "D": "second"})

    def test_quick_state_check_matches_the_full_one(self):
        missing = object()
        states = (missing, None, "", "verified", " Rejected ", "unknown", 3)
        for own, outer, nested in itertools.product(states, repeat=3):
            inner = {} if nested is missing else {"verification_state": nested}
            for wrapped in (inner, json.dumps(inner)):
                props = {"properties": wrapped}
                if outer is not missing:
                    props["verification_state"] = outer
                objects = [
                    SimpleNamespace(properties=props),
                    SimpleNamespace(properties=json.dumps(props)),
                ]
                if own is not missing:
                    for item in objects:
                        item.verification_state = own
                for shape in [props, *objects]:
                    with self.subTest(shape=shape):
                        full = extract_verification(shape).state
                        self.assertEqual(entity_is_rejected(shape), full == "rejected")
                        self.assertEqual(entity_is_verified(shape), full == "verified")
        self.assertFalse(entity_is_rejected(None))

    def test_get_event_centric_neighbors_empty_for_unknown_node(self):
        client = self._client()
        self.assertEqual(client.get_event_centric_neighbors(["Z"], "test-brain"), [])

    def test_get_event_centric_neighbors_empty_input(self):
        client = self._client()
        self.assertEqual(client.get_event_centric_neighbors([], "test-brain"), [])

    def test_get_nexts_by_flow_key_returns_next_triple(self):
        client = self._client()
        res = client.get_nexts_by_flow_key(
            [{"predicate_uuid": "r1", "flow_key": "flow1"}], "test-brain"
        )
        self.assertIn("r1", res)
        triples = res["r1"]
        self.assertEqual(len(triples), 1)
        m, r2, b = triples[0]
        self.assertEqual(m.uuid, "B")
        self.assertEqual(r2.name, "LED_TO")
        self.assertEqual(b.uuid, "C")


if __name__ == "__main__":
    unittest.main()
