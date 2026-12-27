from __future__ import annotations

import hashlib
from unittest.mock import patch

import numpy as np

from backup_test_helpers import clients, execute, new_brain_name, requires_postgres
from src.constants.agents import ArchitectAgentEntity, ArchitectAgentRelationship
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.core.saving.identity import stable_vector_id
from src.scripts import repair_shared_vectors as repair

pytestmark = requires_postgres
RELATIONSHIPS = {
    "r1": ("Ada visited the town", "VISITED"),
    "r2": ("Ada visited the town", "VISITED"),
    "r3": ("Ada left the town", "LEFT"),
    "r4": ("", "LIKES"),
}


def vector_id(uuid):
    return stable_vector_id("relationships", uuid)


def embedding(text, store="relationships"):
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    size = EMBEDDING_STORES_SIZES[store]
    return np.random.default_rng(seed).normal(size=size).astype("<f4").tolist()


class Provider:
    def __init__(self):
        self.texts = []

    def __call__(self, texts, store=None):
        self.texts.extend(texts)
        return [embedding(text, store) for text in texts]


def damaged_brain():
    brain = new_brain_name("fix")
    data, graph, vectors = clients()
    data.create_brain(brain)
    for uuid in ("ada", "town"):
        graph.merge_node(brain, ["THING"], {"uuid": uuid, "name": uuid}, {"uuid": uuid})
    for uuid, (description, kind) in RELATIONSHIPS.items():
        text = description or kind
        shared = vectors.add_vectors(
            [Vector(id="", embeddings=embedding(text), metadata={"uuid": uuid})], "relationships", brain
        )[0]
        assert shared == repair.SHARED_ID
        properties = {"uuid": uuid, "description": description, "amount": 2, "v_id": shared}
        graph.merge_relationship(
            brain, ["THING"], "ada", ["THING"], "town", kind, properties,
            subject_uuid="ada", object_uuid="town",
        )
    return brain


def stored(brain):
    rows = execute(
        brain,
        "SELECT r.uuid, v.uuid, v.metadata->>'uuid', v.embeddings FROM kg_relationships r "
        "JOIN vectors_relationships v ON v.id = (r.data->>'v_id')::bigint",
    )
    return {row[0]: row[1:] for row in rows}


def test_each_relationship_gets_its_own_embedding_back():
    brain, provider = damaged_brain(), Provider()
    before = stored(brain)
    assert len(before) >= 3
    assert {row[0] for row in before.values()} == {""}

    counts = repair.repair_store(brain, "relationships", batch_size=2, embed_texts=provider)

    distinct = {RELATIONSHIPS[uuid][0] or RELATIONSHIPS[uuid][1] for uuid in before}
    assert counts == ("relationships", len(before), len(before), 0, len(distinct))
    assert sorted(provider.texts) == sorted(distinct)
    after = stored(brain)
    assert after.keys() == before.keys()
    for uuid, (vector_uuid, owner, values) in after.items():
        description, kind = RELATIONSHIPS[uuid]
        assert (vector_uuid, owner) == (vector_id(uuid), uuid)
        assert np.allclose(np.fromstring(str(values).strip("[]"), sep=","), embedding(description or kind), atol=1e-5)
    assert execute(brain, "SELECT count(*) FROM vectors_relationships") == [(len(before),)]


def test_a_second_run_changes_nothing_and_calls_no_provider():
    brain = damaged_brain()
    repair.repair_store(brain, "relationships", embed_texts=Provider())
    before, provider = stored(brain), Provider()
    assert repair.repair_store(brain, "relationships", embed_texts=provider).affected == 0
    assert provider.texts == []
    assert stored(brain).keys() == before.keys()


def test_an_interrupted_run_continues_without_embedding_again():
    brain, provider = damaged_brain(), Provider()
    count = len(stored(brain))
    with patch.object(repair, "_switch", side_effect=RuntimeError):
        try:
            repair.repair_store(brain, "relationships", workers=3, embed_texts=provider)
        except RuntimeError:
            pass
    assert {row[0] for row in stored(brain).values()} == {""}
    second = Provider()
    assert repair.repair_store(brain, "relationships", embed_texts=second).repaired == count
    assert second.texts == []
    assert {row[0] for row in stored(brain).values()} == {vector_id(uuid) for uuid in stored(brain)}


def test_a_dry_run_only_counts(capsys):
    brain, provider = damaged_brain(), Provider()
    count = len(stored(brain))
    with patch("src.scripts.reembed._embed_with_adapter", provider):
        assert repair.main(["--brain", brain, "--dry-run"]) == 0
    assert f'"affected": {count}, "repaired": 0' in capsys.readouterr().out
    assert provider.texts == []
    assert {row[0] for row in stored(brain).values()} == {""}


def test_a_provider_failure_keeps_the_records_for_the_next_run():
    brain = damaged_brain()
    count = len(stored(brain))

    def fail(texts, store=None):
        raise RuntimeError("provider is down")

    with patch("src.scripts.reembed._embed_with_adapter", fail):
        assert repair.main(["--brain", brain]) == 1
    assert repair.repair_store(brain, "relationships", embed_texts=Provider()).repaired == count


def test_nodes_are_repaired_too():
    brain = new_brain_name("fix")
    data, graph, vectors = clients()
    data.create_brain(brain)
    shared = vectors.add_vectors(
        [Vector(id="", embeddings=embedding("x", "nodes"), metadata={})], "nodes", brain
    )[0]
    for name in ("Ada", "Bob"):
        graph.merge_node(brain, ["PERSON"], {"uuid": name, "name": name}, {"uuid": name, "v_id": shared})
    assert repair.repair_store(brain, "nodes", embed_texts=Provider()).repaired == 2
    for name in ("Ada", "Bob"):
        hit = vectors.search_vectors(embedding(name, "nodes"), brain, "nodes", 1)[0]
        assert (hit.metadata["uuid"], hit.metadata["labels"]) == (name, ["PERSON"])


def test_new_relationships_with_the_same_text_keep_separate_embeddings():
    from src.core.instances import embeddings_adapter, graph_adapter, vector_store_adapter
    from src.core.saving.ingestion_manager import IngestionManager

    brain = new_brain_name("fix")
    clients()[0].create_brain(brain)
    ada, town = (
        ArchitectAgentEntity(uuid=name, name=name, type="THING", flow_key="flow") for name in ("ada", "town")
    )
    vector = Vector(id="random", embeddings=embedding("same"), metadata={})
    with patch.object(embeddings_adapter, "embed_text", return_value=vector):
        manager = IngestionManager(embeddings_adapter, vector_store_adapter, graph_adapter)
        ids = [
            manager.process_rel_vectors(
                ArchitectAgentRelationship(
                    uuid=uuid, name="VISITED", description="same", tail=ada, tip=town, flow_key="flow"
                ),
                brain,
            )[1]
            for uuid in ("r1", "r2", "r3")
        ]
    assert len(set(ids)) == 3
    assert {row[0] for row in execute(brain, "SELECT uuid FROM vectors_relationships")} == {
        vector_id(uuid) for uuid in ("r1", "r2", "r3")
    }
