from __future__ import annotations

import hashlib
from unittest.mock import patch

import numpy as np

from backup_test_helpers import clients, execute, new_brain_name, requires_postgres
from src.constants.embeddings import EMBEDDING_STORES_SIZES, Vector
from src.scripts import repair_name_only_vectors as repair

pytestmark = requires_postgres
RELATIONSHIPS = {
    "name-only": ("REQUIRES", "", "Cron jobs require a config file", "REQUIRES"),
    "same-text": ("REQUIRES", None, "Cron jobs require a config file", "REQUIRES"),
    "correct": ("REQUIRES", "", "Pods require a node", "Pods require a node"),
    "top-level": ("MADE", "Ada made a plan", "Ada made a plan", "Ada made a plan"),
    "no-description": ("LIKES", "", "", "LIKES"),
}


def embedding(text):
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    size = EMBEDDING_STORES_SIZES["relationships"]
    return np.random.default_rng(seed).normal(size=size).astype("<f4").tolist()


class Provider:
    def __init__(self):
        self.texts = []

    def __call__(self, texts, store=None):
        self.texts.extend(texts)
        return [embedding(text) for text in texts]


def damaged_brain():
    brain = new_brain_name("nam")
    data, graph, vectors = clients()
    data.create_brain(brain)
    for uuid in ("ada", "town"):
        graph.merge_node(brain, ["THING"], {"uuid": uuid, "name": uuid}, {"uuid": uuid})
    for uuid, (kind, description, nested, embedded) in RELATIONSHIPS.items():
        vector_id = vectors.add_vectors(
            [Vector(id=uuid, embeddings=embedding(embedded), metadata={"uuid": uuid})],
            "relationships",
            brain,
        )[0]
        graph.merge_relationship(
            brain, ["THING"], "ada", ["THING"], "town", kind,
            {
                "uuid": uuid, "description": description, "v_id": vector_id, "flow_key": uuid,
                "properties": {"description": nested} if nested else {},
            },
            subject_uuid="ada", object_uuid="town",
        )
    return brain


def stored(brain):
    rows = execute(
        brain,
        "SELECT r.uuid, v.id, v.metadata, v.embeddings::text FROM kg_relationships r "
        "JOIN vectors_relationships v ON v.id = (r.data->>'v_id')::bigint",
    )
    return {row[0]: row[1:] for row in rows}


def matches(row, text):
    return np.allclose(np.fromstring(row[2].strip("[]"), sep=","), embedding(text), atol=1e-5)


def test_only_name_embeddings_of_described_relationships_change():
    brain, provider = damaged_brain(), Provider()
    before = stored(brain)
    assert before.keys() == RELATIONSHIPS.keys()
    counts = repair.repair_brain(brain, embed_texts=provider)
    assert counts == (3, 2, 2, 0, 1)
    assert sorted(provider.texts) == ["Cron jobs require a config file", "REQUIRES"]
    after = stored(brain)
    for uuid, (kind, description, nested, _) in RELATIONSHIPS.items():
        assert after[uuid][:2] == before[uuid][:2]
        assert matches(after[uuid], description or nested or kind)


def test_a_second_run_changes_nothing():
    brain = damaged_brain()
    repair.repair_brain(brain, workers=3, batch_size=1, embed_texts=Provider())
    before = stored(brain)
    assert repair.repair_brain(brain, embed_texts=Provider())[1:] == (0, 0, 0, 0)
    assert stored(brain) == before


def test_a_dry_run_only_counts(capsys):
    brain = damaged_brain()
    before = stored(brain)
    with patch("src.scripts.reembed._embed_with_adapter", Provider()):
        assert repair.main(["--brain", brain, "--dry-run"]) == 0
    assert '"affected": 2, "repaired": 0' in capsys.readouterr().out
    assert stored(brain) == before


def test_an_embedding_written_meanwhile_is_kept():
    brain = damaged_brain()
    find = repair._find

    def find_then_write(connection, table, names):
        result = find(connection, table, names)
        clients()[2].add_vectors(
            [Vector(id="name-only", embeddings=embedding("newer"), metadata={"uuid": "name-only"})],
            "relationships",
            brain,
        )
        return result

    with patch.object(repair, "_find", find_then_write):
        assert repair.repair_brain(brain, embed_texts=Provider()).repaired == 1
    assert matches(stored(brain)["name-only"], "newer")


def test_an_embedding_used_by_different_texts_is_reported_not_changed():
    brain = damaged_brain()
    vector_id = stored(brain)["name-only"][0]
    execute(
        brain,
        "UPDATE kg_relationships SET data = jsonb_set(data, '{v_id}', to_jsonb(%s::bigint)) "
        "WHERE uuid = 'correct'",
        (vector_id,),
    )
    counts = repair.repair_brain(brain, embed_texts=Provider())
    assert (counts.affected, counts.repaired, counts.shared) == (1, 1, 1)
    assert matches(stored(brain)["name-only"], "REQUIRES")


def test_reembedding_a_brain_reads_nested_descriptions():
    from src.scripts.reembed import load_and_attach_texts

    brain = damaged_brain()
    rows = [
        {"id": row[0], "uuid": uuid, "metadata": row[1]} for uuid, row in stored(brain).items()
    ]
    load_and_attach_texts(brain, "relationships", rows)
    assert {row["uuid"]: row["text"] for row in rows} == {
        uuid: description or nested or kind
        for uuid, (kind, description, nested, _) in RELATIONSHIPS.items()
    }


def test_a_provider_failure_keeps_the_brain_repairable():
    brain = damaged_brain()

    def fail(texts, store=None):
        raise RuntimeError("provider is down")

    with patch("src.scripts.reembed._embed_with_adapter", fail):
        assert repair.main(["--brain", brain]) == 1
    assert repair.repair_brain(brain, embed_texts=Provider()).repaired == 2
