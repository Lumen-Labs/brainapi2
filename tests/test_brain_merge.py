from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from src.constants.data import Brain, Observation, TextChunk
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.constants.kg import Node
from src.services.brain_lifecycle import BrainNotFoundError, InvalidBrainIdError
from src.services.brain_merge.errors import BrainMergeError
from src.services.brain_merge.service import BrainMergeService

NODE_DIM = EMBEDDING_STORES_SIZES["nodes"]


def _axis(index: int, weight: float = 1.0) -> list[float]:
    values = [0.0] * NODE_DIM
    values[index % NODE_DIM] = weight
    return values


ALICE = _axis(0, 1.0)
BOB = _axis(1, 1.0)
ROBERT = _axis(1, 0.995)
if NODE_DIM > 2:
    ROBERT[2] = 0.09987


def _node(uuid: str, name: str, labels, description: str, happened_at=None, **properties) -> Node:
    return Node(
        uuid=uuid,
        name=name,
        labels=labels,
        description=description,
        happened_at=happened_at,
        properties=properties,
    )


class Memory:
    def __init__(self):
        self.brains: dict[str, Brain] = {
            "alpha": Brain(name_key="alpha", pat="pat-alpha"),
            "beta": Brain(name_key="beta", pat="pat-beta"),
        }
        self.passages = {
            "alpha": [TextChunk(id="chunk-shared", text="alpha memory")],
            "beta": [TextChunk(id="chunk-shared", text="beta memory")],
        }
        self.observations = {
            "alpha": [],
            "beta": [
                Observation(
                    id="obs-b",
                    text="saw beta",
                    resource_id="chunk-shared",
                )
            ],
        }
        self.nodes = {
            "alpha": [
                _node(
                    "a-alice",
                    "Alice",
                    ["PERSON"],
                    "from a",
                    source_chunk_ids=["chunk-shared"],
                ),
                _node("a-bob", "Bob", ["person"], "bob"),
                _node("e1", "Purchase", ["event"], "january", happened_at="2024-01-01"),
            ],
            "beta": [
                _node(
                    "b-alice",
                    "alice",
                    ["person"],
                    "from b",
                    source_chunk_ids=["chunk-shared"],
                ),
                _node("b-robert", "Robert", ["person"], "robert"),
                _node("e2", "Purchase", ["event"], "february", happened_at="2024-02-01"),
            ],
        }
        self.relationships = {
            "alpha": [
                {
                    "uuid": "r-knows",
                    "name": "KNOWS",
                    "source_uuid": "a-alice",
                    "target_uuid": "a-bob",
                    "description": "knows",
                    "properties": {},
                },
                {
                    "uuid": "r-made-a",
                    "name": "MADE",
                    "source_uuid": "a-alice",
                    "target_uuid": "e1",
                    "description": "made january",
                    "properties": {},
                },
            ],
            "beta": [
                {
                    "uuid": "r-likes",
                    "name": "LIKES",
                    "source_uuid": "b-alice",
                    "target_uuid": "b-robert",
                    "description": "likes",
                    "properties": {},
                },
                {
                    "uuid": "r-made-b",
                    "name": "MADE",
                    "source_uuid": "b-alice",
                    "target_uuid": "e2",
                    "description": "made february",
                    "properties": {},
                },
            ],
        }
        self.vectors = {
            "alpha": {
                "nodes": [
                    Vector(id="va", embeddings=list(ALICE), metadata={"uuid": "a-alice"}),
                    Vector(id="vb", embeddings=list(BOB), metadata={"uuid": "a-bob"}),
                ],
                "data": [],
                "relationships": [],
                "triplets": [],
            },
            "beta": {
                "nodes": [
                    Vector(id="vc", embeddings=list(ALICE), metadata={"uuid": "b-alice"}),
                    Vector(id="vr", embeddings=list(ROBERT), metadata={"uuid": "b-robert"}),
                ],
                "data": [
                    Vector(
                        id="vd",
                        embeddings=[0.2] * EMBEDDING_STORES_SIZES["data"],
                        metadata={"uuid": "vd", "resource_id": "chunk-shared"},
                    )
                ],
                "relationships": [],
                "triplets": [],
            },
        }
        self.saved_passages = []
        self.saved_observations = []
        self.written_nodes = []
        self.written_relationships = []
        self.written_vectors = []
        self.property_updates = []
        self.hubs = []
        self.topics = []
        self.created = []
        self.fail_nodes = False
        self.tasks = {}

    def get_brain(self, name_key: str):
        return self.brains.get(name_key)

    def get_brain_by_pat(self, pat: str):
        for brain in self.brains.values():
            if brain.pat == pat:
                return brain
        return None

    def create_brain(self, name_key: str, pat_scopes=None):
        brain = Brain(
            name_key=name_key,
            pat="pat-joined",
            pat_scopes=list(pat_scopes or []),
        )
        self.brains[name_key] = brain
        self.created.append(name_key)
        return brain

    def _page(self, table: dict, brain_id: str, limit: int, offset: int):
        return list(table.get(brain_id, []))[offset : offset + limit]

    def page_text_chunks(self, brain_id, *, limit, offset):
        return self._page(self.passages, brain_id, limit, offset)

    def page_observations(self, brain_id, *, limit, offset):
        return self._page(self.observations, brain_id, limit, offset)

    def page_structured_data(self, brain_id, *, limit, offset):
        return []

    def page_changelogs(self, brain_id, *, limit, offset):
        return []

    def save_text_chunk(self, chunk, brain_id):
        self.saved_passages.append((brain_id, chunk))

    def save_observations(self, observations, brain_id):
        self.saved_observations.extend(observations)

    def save_structured_data(self, item, brain_id):
        return None

    def save_kg_changes(self, item, brain_id):
        return None

    def page_nodes(self, brain_id, *, limit, offset):
        return self._page(self.nodes, brain_id, limit, offset)

    def page_relationships(self, brain_id, *, limit, offset):
        return self._page(self.relationships, brain_id, limit, offset)

    def add_nodes(self, nodes, brain_id):
        if self.fail_nodes:
            raise RuntimeError("graph write failed")
        self.written_nodes.extend(nodes)

    def add_relationship(self, subject, predicate, target, brain_id):
        self.written_relationships.append((subject.uuid, predicate.name, target.uuid))

    def update_properties(self, uuid, updating, brain_id, new_properties, properties_to_remove=None):
        self.property_updates.append((uuid, new_properties))

    def rebuild_hub_bridge_index(self, brain_id):
        self.hubs.append(brain_id)

    def rebuild_topic_index(self, brain_id):
        self.topics.append(brain_id)

    def page_vectors(self, store, brain_id, *, limit, offset):
        rows = self.vectors.get(brain_id, {}).get(store, [])
        return list(rows)[offset : offset + limit]

    def vector_dimension(self, store, brain_id):
        return EMBEDDING_STORES_SIZES[store]

    def add_vectors(self, vectors, store, brain_id):
        self.written_vectors.extend((store, vector) for vector in vectors)
        return [f"{store}-{index}" for index, _ in enumerate(vectors)]

    def get_task_keys(self, brain_id):
        return [f"task:{task_id}" for task_id in self.tasks.get(brain_id, {})]

    def get_task(self, task_id, brain_id=None):
        payload = self.tasks.get(brain_id, {}).get(task_id)
        if payload is None:
            return None
        return json.dumps(payload)


class Lifecycle:
    def __init__(self, memory: Memory):
        self.memory = memory
        self.deleted = []

    @contextmanager
    def lock_brains(self, *brain_ids):
        yield

    def delete_unlocked(self, brain_id):
        self.deleted.append(brain_id)
        self.memory.brains.pop(brain_id, None)


def _service(memory: Memory | None = None) -> tuple[BrainMergeService, Memory, Lifecycle, list]:
    memory = memory or Memory()
    lifecycle = Lifecycle(memory)
    calls = []

    def embed_texts(texts):
        calls.append(list(texts))
        table = {
            "Alice": ALICE,
            "alice": ALICE,
            "Bob": BOB,
            "Robert": ROBERT,
            "Purchase": _axis(0, 0.5),
        }
        return [list(table.get(text, _axis(0, 0.1))) for text in texts]

    service = BrainMergeService(
        data=memory,
        graph=memory,
        vectors=memory,
        cache=memory,
        lifecycle=lifecycle,
        embed_texts=embed_texts,
        page_size=1,
    )
    return service, memory, lifecycle, calls


def test_merge_unifies_exact_names_and_keeps_distinct_events_and_edges():
    service, memory, _, calls = _service()
    source_uuids = {
        brain: [node.uuid for node in nodes]
        for brain, nodes in memory.nodes.items()
    }

    report = service.merge("alpha", "beta", "joined")

    written = {node.uuid: node for node in memory.written_nodes}
    assert set(written) == {"a-alice", "a-bob", "b-robert", "e1", "e2"}
    assert written["a-alice"].description == "from a | from b"
    assert set(written["a-alice"].properties["source_chunk_ids"]) == {
        "chunk-shared",
        memory.saved_passages[1][1].id,
    }
    assert {edge[1] for edge in memory.written_relationships} == {"KNOWS", "LIKES", "MADE"}
    assert {edge[2] for edge in memory.written_relationships if edge[1] == "MADE"} == {"e1", "e2"}
    assert source_uuids == {
        brain: [node.uuid for node in nodes]
        for brain, nodes in memory.nodes.items()
    }
    assert memory.get_brain("alpha") is not None
    assert memory.get_brain("beta") is not None
    assert memory.get_brain_by_pat(report["pat"]).name_key == "joined"
    assert report["embedding_action"] == "copied"
    assert report["collapsed"][0]["survivor_uuid"] == "a-alice"
    assert report["near_misses"][0]["name_a"] == "Bob"
    assert report["near_misses"][0]["name_b"] == "Robert"
    assert memory.saved_observations[0].resource_id == memory.saved_passages[1][1].id
    assert memory.hubs == ["joined"]
    assert memory.topics == ["joined"]
    assert "alpha memory" not in {text for batch in calls for text in batch}
    data_vector = next(vector for store, vector in memory.written_vectors if store == "data")
    assert data_vector.metadata["resource_id"] == memory.saved_passages[1][1].id


def test_policy_mismatch_and_identity_conflict_write_nothing():
    service, memory, lifecycle, _ = _service()
    memory.brains["alpha"] = SimpleNamespace(
        name_key="alpha",
        pat="pat-alpha",
        pat_scopes=[],
        ingest_node_policy="atomic",
    )
    memory.brains["beta"] = SimpleNamespace(
        name_key="beta",
        pat="pat-beta",
        pat_scopes=[],
        ingest_node_policy="concept",
    )

    with pytest.raises(BrainMergeError) as policy:
        service.merge("alpha", "beta", "joined")

    assert policy.value.code == "BRAIN_MERGE_POLICY"
    assert memory.created == []
    assert lifecycle.deleted == []

    memory.brains["beta"] = Brain(name_key="beta", pat="pat-beta")
    memory.nodes["beta"][0] = _node("a-alice", "Other", ["person"], "different")
    with pytest.raises(BrainMergeError) as conflict:
        service.merge("alpha", "beta", "joined")

    assert conflict.value.code == "BRAIN_MERGE_CONFLICT"
    assert memory.created == []


def test_failed_write_deletes_only_the_output_brain():
    service, memory, lifecycle, _ = _service()
    memory.fail_nodes = True

    with pytest.raises(RuntimeError):
        service.merge("alpha", "beta", "joined")

    assert lifecycle.deleted == ["joined"]
    assert memory.get_brain("joined") is None
    assert memory.get_brain("alpha") is not None
    assert memory.get_brain("beta") is not None


def test_merge_refuses_missing_busy_output_and_running_ingest():
    service, memory, _, _ = _service()

    with pytest.raises(BrainNotFoundError):
        service.merge("alpha", "missing", "joined")
    with pytest.raises(InvalidBrainIdError):
        service.merge("alpha", "beta", "bad-id")

    memory.brains["joined"] = Brain(name_key="joined", pat="pat-existing")
    with pytest.raises(BrainMergeError) as occupied:
        service.merge("alpha", "beta", "joined")
    assert occupied.value.code == "BRAIN_MERGE_CONFLICT"
    memory.brains.pop("joined")

    memory.tasks["alpha"] = {"task1": {"status": "started"}}
    with pytest.raises(BrainMergeError) as running:
        service.merge("alpha", "beta", "joined")
    assert running.value.code == "BRAIN_MERGE_IN_PROGRESS"
    assert memory.created == []
