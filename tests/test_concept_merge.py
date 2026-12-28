from types import SimpleNamespace
from unittest.mock import patch

from src.core.saving.concept_merge import (
    find_concept_alias,
    record_alias,
    should_soft_merge_concept,
)


def test_soft_merge_default_off_and_never_merges_events_or_entities():
    concept = SimpleNamespace(node_kind="concept", type="CONCEPT", properties={})
    event = SimpleNamespace(node_kind="event", type="EVENT", properties={})
    person = SimpleNamespace(node_kind="entity", type="PERSON", properties={})
    with patch("src.core.saving.concept_merge.config") as config:
        config.ingest_concept_soft_merge = False
        assert should_soft_merge_concept(concept) is False
        config.ingest_concept_soft_merge = True
        assert should_soft_merge_concept(concept) is True
        assert should_soft_merge_concept(event) is False
        assert should_soft_merge_concept(person) is False


def test_alias_requires_same_type_and_concept_kind():
    entity = SimpleNamespace(type="CONCEPT", node_kind="concept")
    match = SimpleNamespace(
        uuid="keep",
        labels=["CONCEPT"],
        properties={"node_kind": "concept", "name": "large language models"},
    )
    event = SimpleNamespace(
        uuid="event",
        labels=["EVENT"],
        properties={"node_kind": "event"},
    )
    person = SimpleNamespace(
        uuid="person",
        labels=["PERSON"],
        properties={"node_kind": "entity"},
    )
    embedding = [1.0, 0.0]
    found = find_concept_alias(
        entity,
        [match, event, person],
        embedding=embedding,
        candidate_embeddings={
            "keep": [0.99, 0.01],
            "event": [1.0, 0.0],
            "person": [1.0, 0.0],
        },
        min_similarity=0.5,
    )
    assert found is match
    props = record_alias(match.properties, "LLM")
    assert "LLM" in props["aliases"]
