import pytest

from src.services.brain_merge.identity import (
    MergeIdentityError,
    MergeNodeInput,
    MergeRelationshipInput,
    build_node_crosswalk,
    remap_relationships,
)


def _node(brain, uuid, name, label, happened_at=None, description=None, properties=None):
    return MergeNodeInput(
        brain=brain,
        uuid=uuid,
        name=name,
        labels=[label],
        happened_at=happened_at,
        description=description,
        properties=dict(properties or {}),
    )


def test_same_normalized_name_and_type_collapse_to_brain_a_uuid():
    crosswalk = build_node_crosswalk(
        [_node("a", "a-1", "Alice", "PERSON", description="from a", properties={"source_chunk_ids": ["c1"], "aliases": ["Al"]})],
        [_node("b", "b-1", "alice", "person", description="from b", properties={"source_chunk_ids": ["c1", "c2"], "aliases": ["Ally"]})],
    )

    assert len(crosswalk.nodes) == 1
    node = crosswalk.nodes[0]
    assert node.uuid == "a-1"
    assert crosswalk.uuid_map[("b", "b-1")] == "a-1"
    assert node.description == "from a | from b"
    assert node.properties["source_chunk_ids"] == ["c1", "c2"]
    assert node.properties["aliases"] == ["Al", "Ally"]
    assert crosswalk.collapses[0]["sources"] == [
        {"brain": "a", "uuid": "a-1"},
        {"brain": "b", "uuid": "b-1"},
    ]


def test_events_collapse_only_when_the_normalized_date_matches():
    crosswalk = build_node_crosswalk(
        [_node("a", "e1", "Purchase", "EVENT", happened_at="2024-01-01")],
        [
            _node("b", "e2", "purchase", "event", happened_at="01/01/2024"),
            _node("b", "e3", "Purchase", "EVENT", happened_at="02/01/2024"),
        ],
    )

    by_uuid = {node.uuid: node for node in crosswalk.nodes}
    assert set(by_uuid) == {"e1", "e3"}
    assert crosswalk.uuid_map[("b", "e2")] == "e1"
    assert crosswalk.uuid_map[("b", "e3")] == "e3"


def test_events_with_missing_dates_stay_distinct():
    crosswalk = build_node_crosswalk(
        [_node("a", "e1", "Purchase", "EVENT")],
        [_node("b", "e2", "Purchase", "EVENT", happened_at="  ")],
    )

    assert {node.uuid for node in crosswalk.nodes} == {"e1", "e2"}
    assert crosswalk.collapses == []


def test_same_uuid_with_different_keys_raises():
    with pytest.raises(MergeIdentityError) as caught:
        build_node_crosswalk(
            [_node("a", "same", "Alice", "PERSON")],
            [_node("b", "same", "Bob", "PERSON")],
        )
    assert caught.value.uuid == "same"


def test_relationship_remap_unions_provenance_and_supersedes_older_tip():
    nodes = build_node_crosswalk(
        [
            _node("a", "alice", "Alice", "PERSON"),
            _node("a", "old", "Old", "ORG"),
            _node("a", "new", "New", "ORG"),
        ],
        [],
    )
    relationships, conflicts = remap_relationships(
        [
            MergeRelationshipInput(
                brain="a",
                uuid="r1",
                name="works_at",
                source_uuid="alice",
                target_uuid="old",
                description="first",
                properties={"source_timestamp": "01/01/2020", "source_chunk_ids": ["c1"]},
            ),
            MergeRelationshipInput(
                brain="a",
                uuid="r2",
                name="WORKS_AT",
                source_uuid="alice",
                target_uuid="new",
                description="second",
                properties={"source_timestamp": "01/01/2024", "source_chunk_ids": ["c2"]},
            ),
        ],
        nodes.uuid_map,
        {node.uuid: node.entity_type for node in nodes.nodes},
    )

    assert conflicts == []
    by_tip = {item.target_uuid: item for item in relationships}
    assert by_tip["old"].properties["invalid_at"] == "01/01/2024"
    assert by_tip["old"].properties["deprecated"] is True
    assert "invalid_at" not in by_tip["new"].properties


def test_tied_timestamps_stay_current_and_are_conflicts():
    nodes = build_node_crosswalk(
        [
            _node("a", "alice", "Alice", "PERSON"),
            _node("a", "left", "Left", "ORG"),
            _node("a", "right", "Right", "ORG"),
        ],
        [],
    )
    relationships, conflicts = remap_relationships(
        [
            MergeRelationshipInput(
                "a", "r1", "works_at", "alice", "left", properties={"source_timestamp": "01/01/2024"}
            ),
            MergeRelationshipInput(
                "a", "r2", "works_at", "alice", "right", properties={"source_timestamp": "01/01/2024"}
            ),
        ],
        nodes.uuid_map,
        {node.uuid: node.entity_type for node in nodes.nodes},
    )

    assert all("invalid_at" not in item.properties for item in relationships)
    assert conflicts[0]["reason"] == "timestamps_missing_or_tied"
    assert conflicts[0]["tips"] == ["left", "right"]


def test_event_hub_legs_are_not_superseded_and_self_edges_drop():
    nodes = build_node_crosswalk(
        [
            _node("a", "alice", "Alice", "PERSON"),
            _node("a", "event", "Purchase", "EVENT", happened_at="01/01/2024"),
        ],
        [],
    )
    relationships, conflicts = remap_relationships(
        [
            MergeRelationshipInput(
                "a", "loop", "RELATED", "alice", "alice", properties={"source_timestamp": "01/01/2024"}
            ),
            MergeRelationshipInput(
                "a", "hub", "MADE", "alice", "event", properties={"source_timestamp": "01/01/2020"}
            ),
            MergeRelationshipInput(
                "a", "hub2", "MADE", "alice", "event", properties={"source_timestamp": "01/01/2024"}
            ),
        ],
        nodes.uuid_map,
        {node.uuid: node.entity_type for node in nodes.nodes},
    )

    assert conflicts == []
    assert len(relationships) == 1
    assert relationships[0].source_uuid == "alice"
    assert relationships[0].target_uuid == "event"
    assert "invalid_at" not in relationships[0].properties
    assert "source_chunk_ids" not in relationships[0].properties
