import time

from src.constants.kg import Node, Predicate
from src.lib.milvus.client import MilvusClient
from src.lib.neo4j.client import Neo4jClient


class _Result:
    records = [{"ok": True}]


class _Driver:
    def __init__(self):
        self.queries = []

    def execute_query(self, query, parameters_=None, database_=None):
        self.queries.append(query)
        return _Result()


def _neo4j():
    client = Neo4jClient.__new__(Neo4jClient)
    client.driver = _Driver()
    client.ensure_database = lambda database: None
    client._run_query = lambda query, brain_id, params=None, retry=False, ensure=True: (
        client.driver.queries.append(query) or _Result()
    )
    client._note_written_node_label = lambda *args, **kwargs: None
    client._note_written_relationship_type = lambda *args, **kwargs: None
    client._note_written_conflict_rel_type = lambda *args, **kwargs: None
    client._ensure_validity_indexes = lambda *args, **kwargs: None
    client._ensure_conflict_key_indexes = lambda *args, **kwargs: None
    client._neo4j_property_value = lambda value: value
    client._relationship_property_primitives = lambda properties: dict(properties or {})
    client._bind_property_value = lambda value: value
    return client


def _unit(size):
    nodes = []
    relationships = []
    for index in range(size):
        tail = Node(uuid=f"n{index}", name=f"N{index}", labels=["PERSON"])
        tip = Node(uuid="hub", name="Hub", labels=["ORG"])
        nodes.extend([tail, tip])
        relationships.append((
            tail,
            Predicate(uuid=f"r{index}", name="WORKS_AT", description="works"),
            tip,
        ))
    return nodes, relationships


def test_batched_neo4j_writes_cut_round_trips_on_a_large_unit():
    nodes, relationships = _unit(200)
    serial = _neo4j()
    started = time.perf_counter()
    serial.add_nodes(nodes, "brainone")
    for subject, predicate, target in relationships:
        serial.add_relationship(subject, predicate, target, "brainone")
    serial_seconds = time.perf_counter() - started
    serial_queries = len(serial.driver.queries)

    batched = _neo4j()
    started = time.perf_counter()
    with batched.batch_writes("brainone"):
        batched.add_nodes(nodes, "brainone")
        for subject, predicate, target in relationships:
            batched.add_relationship(subject, predicate, target, "brainone")
    batched_seconds = time.perf_counter() - started
    batched_queries = len(batched.driver.queries)

    assert serial_queries >= 400
    assert batched_queries < serial_queries / 10
    assert batched_seconds <= serial_seconds or batched_queries < serial_queries
    print(
        f"neo4j persist baseline_queries={serial_queries} "
        f"batched_queries={batched_queries} "
        f"baseline_s={serial_seconds:.4f} batched_s={batched_seconds:.4f}"
    )


def test_milvus_collection_checks_are_cached():
    client = MilvusClient.__new__(MilvusClient)
    calls = {"has": 0, "load": 0}

    class _Milvus:
        def has_collection(self, store, timeout=None):
            calls["has"] += 1
            return True

        def load_collection(self, store, timeout=None):
            calls["load"] += 1

    client._get_client = lambda brain_id: _Milvus()
    client._ensure_store("relationships", "brainone")
    client._ensure_store("relationships", "brainone")
    client._ensure_store("relationships", "brainone")
    assert calls["has"] == 1
