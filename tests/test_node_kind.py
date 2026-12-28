from types import SimpleNamespace

from src.core.saving.node_kind import (
    MAX_CONCEPTS_PER_UNIT,
    apply_node_kinds,
    cap_concepts,
    classify_node_kind,
    drop_duplicate_concepts,
    finalize_scout_entities,
    is_type_named,
)
from src.core.saving.node_policy import bind_ingest_policies, reset_ingest_policies


def test_type_named_nodes_are_rejected():
    assert is_type_named("Money", "MONEY")
    assert is_type_named("PERSON", "person")
    assert classify_node_kind("Money", "MONEY") is None
    assert classify_node_kind("Friends", "UNIT") is None


def test_named_entities_events_and_concepts():
    assert classify_node_kind("Acme Inc.", "ORGANIZATION") == "entity"
    assert classify_node_kind("Mark Johnson", "PERSON") == "entity"
    assert classify_node_kind("Melanie", "PERSON", node_kind="concept") == "entity"
    assert classify_node_kind("John went to New York City", "EVENT") == "event"
    assert classify_node_kind("CEO", "ROLE") == "concept"
    assert classify_node_kind("joint venture", "CONCEPT") == "concept"
    assert classify_node_kind("meetings", "TOPIC") == "concept"


def test_identifiers_and_amounts_are_not_nodes():
    assert classify_node_kind("user@example.com", "EMAIL") is None
    assert classify_node_kind("100000000", "MONEY") is None
    assert classify_node_kind("sku:123", "PRODUCT") is None


def test_apply_node_kinds_drops_placeholders_and_stamps_kind():
    entities = [
        SimpleNamespace(name="Money", type="MONEY", properties={}, node_kind=None),
        SimpleNamespace(name="Acme Inc.", type="ORGANIZATION", properties={}, node_kind=None),
        SimpleNamespace(
            name="Acme Inc. raised funding",
            type="EVENT",
            properties={},
            node_kind=None,
        ),
        SimpleNamespace(name="CEO", type="ROLE", properties={}, node_kind=None),
    ]
    kept, histogram = apply_node_kinds(entities)
    names = [entity.name for entity in kept]
    assert "Money" not in names
    assert histogram["dropped"] == 1
    assert histogram["type_named_dropped"] == 1
    assert histogram["entity"] == 1
    assert histogram["event"] == 1
    assert histogram["concept"] == 1
    kinds = {entity.name: entity.node_kind for entity in kept}
    assert kinds["Acme Inc."] == "entity"
    assert kinds["CEO"] == "concept"


def test_finalize_scout_entities_only_classifies_in_concept_policy():
    placeholders = [
        SimpleNamespace(name="Money", type="MONEY", properties={}, node_kind=None),
        SimpleNamespace(name="Apple", type="ORGANIZATION", properties={}, node_kind=None),
    ]
    atomic_tokens = bind_ingest_policies(node_policy="atomic")
    try:
        kept_atomic = finalize_scout_entities(placeholders)
        assert len(kept_atomic) == 2
    finally:
        reset_ingest_policies(*atomic_tokens)

    concept_tokens = bind_ingest_policies(node_policy="concept")
    try:
        kept_concept = finalize_scout_entities(placeholders)
        assert [entity.name for entity in kept_concept] == ["Apple"]
    finally:
        reset_ingest_policies(*concept_tokens)


def test_drop_duplicate_concepts_keeps_category_hubs():
    entities = [
        SimpleNamespace(name="Melanie", type="PERSON", node_kind="entity"),
        SimpleNamespace(
            name="Melanie ran a charity race",
            type="EVENT",
            node_kind="event",
        ),
        SimpleNamespace(name="Melanie", type="CONCEPT", node_kind="concept"),
        SimpleNamespace(
            name="Melanie ran a charity race",
            type="CONCEPT",
            node_kind="concept",
        ),
        SimpleNamespace(name="mental health", type="CONCEPT", node_kind="concept"),
        SimpleNamespace(name="CEO", type="ROLE", node_kind="concept"),
    ]
    kept, dropped = drop_duplicate_concepts(entities)
    names = [entity.name for entity in kept]
    assert dropped == 2
    assert "mental health" in names
    assert "CEO" in names
    assert names.count("Melanie") == 1
    assert names.count("Melanie ran a charity race") == 1


def test_apply_node_kinds_drops_person_tagged_as_concept():
    entities = [
        SimpleNamespace(
            name="Caroline", type="PERSON", properties={}, node_kind="concept"
        ),
        SimpleNamespace(name="support group", type="CONCEPT", properties={}, node_kind="concept"),
    ]
    kept, histogram = apply_node_kinds(entities)
    kinds = {entity.name: entity.node_kind for entity in kept}
    assert kinds["Caroline"] == "entity"
    assert kinds["support group"] == "concept"
    assert histogram["entity"] == 1
    assert histogram["concept"] == 1


def test_cap_concepts_keeps_role_hubs():
    entities = [
        SimpleNamespace(name="Melanie", type="PERSON", node_kind="entity"),
        SimpleNamespace(name="CEO", type="ROLE", node_kind="concept"),
        SimpleNamespace(name="joint venture", type="CONCEPT", node_kind="concept"),
    ]
    fillers = [
        SimpleNamespace(name=f"filler{i}", type="TOPIC", node_kind="concept")
        for i in range(MAX_CONCEPTS_PER_UNIT)
    ]
    kept, dropped = cap_concepts(entities + fillers)
    names = [entity.name for entity in kept]
    assert dropped == 2
    assert "Melanie" in names
    assert "CEO" in names
    assert "joint venture" in names
    assert sum(1 for entity in kept if entity.node_kind == "concept") == MAX_CONCEPTS_PER_UNIT
    assert MAX_CONCEPTS_PER_UNIT == 4


def test_apply_node_kinds_does_not_cap_events():
    entities = [
        SimpleNamespace(name="Melanie", type="PERSON", node_kind="entity"),
        SimpleNamespace(
            name="Melanie bought running shoes",
            type="EVENT",
            node_kind="event",
        ),
    ]
    extras = [
        SimpleNamespace(name=f"act {i}", type="EVENT", node_kind="event")
        for i in range(20)
    ]
    kept, histogram = apply_node_kinds(entities + extras)
    names = [entity.name for entity in kept]
    assert "Melanie bought running shoes" in names
    assert histogram["event"] == 21
    assert histogram["entity"] == 1
