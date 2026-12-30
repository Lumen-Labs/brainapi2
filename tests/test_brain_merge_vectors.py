from __future__ import annotations

import pytest

from src.constants.data import TextChunk
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.services.brain_merge.identity import MergeNodeInput, build_node_crosswalk
from src.services.brain_merge.vectors import PROBE_SAMPLE, transfer_vectors

DIM = 3
LIVE = {store: DIM for store in EMBEDDING_STORES_SIZES}


def _node(brain: str, uuid: str, name: str, labels=None) -> MergeNodeInput:
    return MergeNodeInput(
        brain=brain,
        uuid=uuid,
        name=name,
        labels=list(labels or ["person"]),
    )


def _vector(uuid: str, embeddings: list[float], **metadata) -> Vector:
    return Vector(id=uuid, embeddings=embeddings, metadata={"uuid": uuid, **metadata})


def _basis(index: int, weight: float = 1.0) -> list[float]:
    values = [0.0] * DIM
    values[index] = weight
    return values


def test_matching_probe_copies_floats_and_does_not_embed_the_bulk():
    nodes_a = [_node("a", f"a{i:02d}", f"A{i:02d}") for i in range(20)]
    nodes_b = [_node("b", f"b{i:02d}", f"B{i:02d}") for i in range(20)]
    crosswalk = build_node_crosswalk(nodes_a, nodes_b)
    stored = {node.name: _basis(int(node.name[-2:]) % DIM) for node in [*nodes_a, *nodes_b]}
    calls = []

    def embed_texts(texts):
        calls.append(list(texts))
        return [stored[text] for text in texts]

    transfer = transfer_vectors(
        nodes_a=nodes_a,
        nodes_b=nodes_b,
        uuid_map=crosswalk.uuid_map,
        collapsed_nodes=crosswalk.nodes,
        relationships=[],
        passages=[],
        passage_map={},
        source_vectors={
            "a": {
                "nodes": [_vector(node.uuid, stored[node.name]) for node in nodes_a],
                "data": [],
                "relationships": [],
                "triplets": [],
            },
            "b": {
                "nodes": [_vector(node.uuid, stored[node.name]) for node in nodes_b],
                "data": [],
                "relationships": [],
                "triplets": [],
            },
        },
        stored_dimensions={"a": dict(LIVE), "b": dict(LIVE)},
        embed_texts=embed_texts,
        live_dimensions=LIVE,
    )

    assert transfer.action == "copied"
    assert sum(len(batch) for batch in calls) == PROBE_SAMPLE * 2
    assert len([item for item in transfer.vectors if item.store == "nodes"]) == 40


def test_dimension_mismatch_and_low_cosine_reembed_one_vector_per_node():
    alice_a = _node("a", "a-alice", "Alice")
    alice_b = _node("b", "b-alice", "Alice")
    crosswalk = build_node_crosswalk([alice_a], [alice_b])
    calls = []

    def embed_texts(texts):
        calls.append(list(texts))
        return [[0.0, 0.0, 0.0] for _ in texts]

    passage = TextChunk(id="chunk-b", text="beta memory")
    transfer = transfer_vectors(
        nodes_a=[alice_a],
        nodes_b=[alice_b],
        uuid_map=crosswalk.uuid_map,
        collapsed_nodes=crosswalk.nodes,
        relationships=[],
        passages=[passage],
        passage_map={("a", "chunk-a"): "chunk-a", ("b", "chunk-b"): "chunk-b"},
        source_vectors={
            "a": {
                "nodes": [_vector("a-alice", [1.0, 0.0, 0.0, 0.0])],
                "data": [],
                "relationships": [],
                "triplets": [],
            },
            "b": {
                "nodes": [_vector("b-alice", [1.0, 0.0, 0.0])],
                "data": [],
                "relationships": [],
                "triplets": [],
            },
        },
        stored_dimensions={"a": {"nodes": 4}, "b": {"nodes": DIM}},
        embed_texts=embed_texts,
        live_dimensions=LIVE,
    )

    node_vectors = [item for item in transfer.vectors if item.store == "nodes"]
    data_vectors = [item for item in transfer.vectors if item.store == "data"]
    assert transfer.action == "reembedded"
    assert len(node_vectors) == 1
    assert node_vectors[0].node_uuid == "a-alice"
    assert data_vectors[0].vector.metadata["resource_id"] == "chunk-b"
    assert "beta memory" in calls[-1]


def test_low_median_cosine_reembeds_and_near_misses_stay_distinct():
    bob = _node("a", "bob", "Bob")
    robert = _node("b", "robert", "Robert")
    crosswalk = build_node_crosswalk([bob], [robert])

    def embed_texts(texts):
        return [[0.0, 0.0, 0.0] for _ in texts]

    transfer = transfer_vectors(
        nodes_a=[bob],
        nodes_b=[robert],
        uuid_map=crosswalk.uuid_map,
        collapsed_nodes=crosswalk.nodes,
        relationships=[],
        passages=[TextChunk(id="new-b", text="kept")],
        passage_map={("b", "old-b"): "new-b"},
        source_vectors={
            "a": {
                "nodes": [_vector("bob", [0.0, 1.0, 0.0])],
                "data": [],
                "relationships": [],
                "triplets": [],
            },
            "b": {
                "nodes": [_vector("robert", [0.0, 0.995, 0.09987])],
                "data": [
                    _vector(
                        "data-b",
                        [1.0, 0.0, 0.0],
                        resource_id="old-b",
                    )
                ],
                "relationships": [],
                "triplets": [],
            },
        },
        stored_dimensions={"a": dict(LIVE), "b": dict(LIVE)},
        embed_texts=embed_texts,
        live_dimensions=LIVE,
    )

    assert transfer.action == "reembedded"
    assert {item.node_uuid for item in transfer.vectors if item.store == "nodes"} == {
        "bob",
        "robert",
    }
    assert len(crosswalk.nodes) == 2
    assert transfer.near_misses[0]["brain_a_uuid"] == "bob"
    assert transfer.near_misses[0]["brain_b_uuid"] == "robert"
    assert transfer.near_misses[0]["abstain"] is False
    data = next(item for item in transfer.vectors if item.store == "data")
    assert data.vector.metadata["resource_id"] == "new-b"


def test_copied_passage_vector_follows_the_passage_crosswalk():
    left = _node("a", "left", "Left")
    right = _node("b", "right", "Right")
    crosswalk = build_node_crosswalk([left], [right])
    stored = {"Left": [1.0, 0.0, 0.0], "Right": [0.0, 1.0, 0.0]}

    transfer = transfer_vectors(
        nodes_a=[left],
        nodes_b=[right],
        uuid_map=crosswalk.uuid_map,
        collapsed_nodes=crosswalk.nodes,
        relationships=[],
        passages=[],
        passage_map={("a", "chunk"): "chunk", ("b", "chunk"): "chunk-b"},
        source_vectors={
            "a": {
                "nodes": [_vector("left", stored["Left"])],
                "data": [_vector("d1", [0.2, 0.3, 0.4], resource_id="chunk")],
                "relationships": [],
                "triplets": [],
            },
            "b": {
                "nodes": [_vector("right", stored["Right"])],
                "data": [_vector("d2", [0.5, 0.6, 0.7], resource_id="chunk")],
                "relationships": [],
                "triplets": [],
            },
        },
        stored_dimensions={"a": dict(LIVE), "b": dict(LIVE)},
        embed_texts=lambda texts: [stored[text] for text in texts],
        live_dimensions=LIVE,
    )

    assert transfer.action == "copied"
    resources = {
        item.vector.metadata["resource_id"]
        for item in transfer.vectors
        if item.store == "data"
    }
    assert resources == {"chunk", "chunk-b"}
    assert {
        item.vector.metadata["uuid"] for item in transfer.vectors if item.store == "data"
    } == resources


@pytest.mark.parametrize("reembed", [False, True])
def test_same_triplet_vector_id_in_both_brains_keeps_each_source(reembed):
    source = _vector(
        "same-id", _basis(0), node_ids=["alice", "town"], predicate="VISITED", resource_id="text"
    )
    transfer = transfer_vectors(
        nodes_a=[],
        nodes_b=[],
        uuid_map={("b", "town"): "other-town"},
        collapsed_nodes=[],
        relationships=[],
        passages=[],
        passage_map={("b", "text"): "other-text"},
        source_vectors={side: {"triplets": [source]} for side in ("a", "b")},
        stored_dimensions={"a": {"triplets": DIM + int(reembed)}},
        embed_texts=lambda texts: [_basis(1) for _ in texts],
        live_dimensions=LIVE,
    )
    assert transfer.action == ("reembedded" if reembed else "copied")
    first, second = [item.vector.metadata for item in transfer.vectors]
    assert first["uuid"] != second["uuid"]
    assert first["node_ids"] == ["alice", "town"]
    assert first["resource_id"] == "text"
    assert second["node_ids"] == ["alice", "other-town"]
    assert second["resource_id"] == "other-text"
