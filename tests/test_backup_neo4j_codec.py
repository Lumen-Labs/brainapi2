import json
from copy import deepcopy

import pytest

from src.lib.neo4j import backup_codec as codec
from src.lib.postgresql.backup_codec import encode_edge, encode_node, string_to_int64

VECTOR = string_to_int64("vector-ada")
RESOLVED = {VECTOR: ("vectors.nodes", "vector-ada")}


def node(**data):
    document = {"name": "Ada", "labels": ["PERSON"], "metadata": None, **data}
    return encode_node("ada", json.dumps(document), RESOLVED)


def edge(**data):
    return encode_edge(("visit", "VISITED", "ada", "town", json.dumps(data)), RESOLVED)


NODES = {
    "plain": node(description="A mathematician", v_id=VECTOR, source_chunk_ids=["c1"], ratio=1.0),
    "metadata": node(metadata={"deep": [1, {"a": None}]}, observations=[{"text": "é"}]),
    "nested": node(nested={"a": [1, None]}, mixed=[1, "x"], empty=None),
    "renamed": node(**{"Odd Key": "é"}),
    "label order": node(labels=["WRITER", "AUTHOR"]),
    "text vector number": node(v_id=str(VECTOR)),
    "json in text": node(note='{"a": 1}'),
    "empty": node(description="", tags=[]),
}
EDGES = {
    "engine shape": edge(
        description="Ada visited",
        v_id=VECTOR,
        valid_from="2026-01-02",
        properties={"v_id": VECTOR, "valid_from": "2026-01-02", "note": "n"},
    ),
    "blank values": edge(properties={"blank": "", "obj": {"x": 1}, "none": None}),
    "verified": edge(description="d", verification_state="verified"),
    "unusual properties": edge(properties="text"),
    "bare": edge(),
}


def stored(value):
    return json.loads(json.dumps(value))


@pytest.mark.parametrize("record", NODES.values(), ids=NODES)
def test_nodes_come_back_unchanged(record):
    labels, properties, original = codec.node_to_neo4j(deepcopy(record))
    assert codec.node_from_neo4j(labels, stored(properties), RESOLVED, stored(original)) == record


@pytest.mark.parametrize("record", EDGES.values(), ids=EDGES)
def test_relationships_come_back_unchanged(record):
    name, properties, original = codec.edge_to_neo4j(deepcopy(record))
    values = (name, "ada", "town", stored(properties), RESOLVED, stored(original))
    assert codec.edge_from_neo4j(*values) == record


@pytest.mark.parametrize("record", [*NODES.values(), *EDGES.values()], ids=[*NODES, *EDGES])
def test_neo4j_can_store_every_value(record):
    convert = codec.node_to_neo4j if "labels" in record else codec.edge_to_neo4j
    for value in convert(record)[1].values():
        items = value if isinstance(value, list) else [value]
        assert all(isinstance(item, (str, int, float, bool)) for item in items)
        assert len({type(item) for item in items}) <= 1


def test_converting_a_relationship_leaves_its_record_alone():
    before = deepcopy(EDGES["engine shape"])
    codec.edge_to_neo4j(EDGES["engine shape"])
    assert EDGES["engine shape"] == before


def test_ordinary_records_are_not_stored_twice():
    assert codec.node_to_neo4j(NODES["plain"])[2] is None
    assert codec.node_to_neo4j(NODES["metadata"])[2] is None
    assert codec.edge_to_neo4j(EDGES["engine shape"])[2] is None


def test_later_changes_win_over_the_kept_original():
    labels, properties, original = codec.node_to_neo4j(NODES["nested"])
    assert original
    edited = {**properties, "description": "edited"}
    record = codec.node_from_neo4j(labels, edited, RESOLVED, original)
    assert record["props"]["data"]["description"] == "edited"
    record = codec.node_from_neo4j([*labels, "AUTHOR"], properties, RESOLVED, original)
    assert record["labels"] == ["AUTHOR", "PERSON"]


def test_a_relationship_moved_to_another_node_is_exported_as_it_is_now():
    name, properties, original = codec.edge_to_neo4j(EDGES["blank values"])
    assert original
    record = codec.edge_from_neo4j(name, "ada", "city", properties, RESOLVED, original)
    assert record["target"] == "city"
