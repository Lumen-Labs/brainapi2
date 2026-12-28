from src.constants.prompts.architect_agent import (
    ARCHITECT_AGENT_SYSTEM_PROMPT,
    BATCH_ARCHITECT_SYSTEM_PROMPT,
)
from src.core.agents.architect_agent import (
    compact_scout_entity_prompt_payloads,
    format_scout_entity_prompt_payloads,
    remap_batch_extract_aliases,
    scout_entity_prompt_payload,
)
from src.core.agents.core.prompts import build_system_internal_prompt
from src.core.agents.core.schema_utils import (
    _BATCH_EXTRACT_OMIT_FIELDS,
    flatten_json_schema_for_llm,
)
from src.core.agents.scout_agent import ScoutEntity
from src.core.saving.architect_batch import (
    BatchEndpoint,
    BatchExtractResponse,
    BatchRelationship,
)
from src.core.saving.ingest_cost import count_source_tokens
from src.utils.cleanup import strip_properties


def test_batch_system_prompt_is_much_shorter_than_legacy():
    assert len(BATCH_ARCHITECT_SYSTEM_PROMPT) < len(ARCHITECT_AGENT_SYSTEM_PROMPT) / 4
    batch_tokens, _, _ = count_source_tokens(BATCH_ARCHITECT_SYSTEM_PROMPT)
    legacy_tokens, _, _ = count_source_tokens(ARCHITECT_AGENT_SYSTEM_PROMPT)
    assert batch_tokens < 400
    assert batch_tokens < legacy_tokens / 4


def test_schema_prompt_is_compact():
    flattened = flatten_json_schema_for_llm(
        BatchExtractResponse.model_json_schema(),
        omit_fields=_BATCH_EXTRACT_OMIT_FIELDS,
    )
    uuid_schema = flattened["properties"]["new_nodes"]["items"]["properties"]["uuid"]
    assert uuid_schema.get("type") == "string"
    assert "anyOf" not in uuid_schema
    assert "title" not in uuid_schema
    item_props = flattened["properties"]["new_nodes"]["items"]["properties"]
    rel_props = flattened["properties"]["relationships"]["items"]["properties"]
    assert rel_props["tail"] == {"type": "string"}
    assert rel_props["tip"] == {"type": "string"}
    assert "span_start" not in rel_props
    assert "span_end" not in rel_props
    assert "description" not in item_props
    assert "properties" not in item_props
    assert "description" not in rel_props
    assert "properties" not in rel_props
    text = build_system_internal_prompt(
        [], BatchExtractResponse, model="x", thinking=False
    )
    tokens, _, _ = count_source_tokens(text)
    assert '"title"' not in text
    assert '"span_start"' not in text
    assert '"polarity"' not in text
    assert '"description"' not in text
    assert tokens < 400


def test_scout_entity_prompt_payload_omits_non_event_descriptions():
    person = ScoutEntity(
        uuid="u-person",
        type="PERSON",
        name="Melanie",
        node_kind="entity",
        description="Melanie is a speaker who likes pottery",
        properties={"role": "speaker"},
        polarity="neutral",
    )
    event = ScoutEntity(
        uuid="u-event",
        type="EVENT",
        name="Read",
        node_kind="event",
        description="Melanie read Charlotte's Web",
        happened_at="2023-05-08",
        polarity="neutral",
    )
    person_payload = scout_entity_prompt_payload(person)
    event_payload = scout_entity_prompt_payload(event)
    assert "description" not in person_payload
    assert "properties" not in person_payload
    assert "polarity" not in person_payload
    assert event_payload["description"] == "Melanie read Charlotte's Web"
    assert event_payload["happened_at"] == "2023-05-08"
    full_person = strip_properties([person.model_dump(mode="json")])[0]
    compact_tokens, _, _ = count_source_tokens(str(person_payload))
    full_tokens, _, _ = count_source_tokens(str(full_person))
    assert compact_tokens < full_tokens
    packed = format_scout_entity_prompt_payloads([person, event])
    assert ": " not in packed
    assert ", " not in packed
    person_json, event_json = packed[1:-1].split("},{", 1)
    assert '"description"' not in person_json
    assert "Melanie read Charlotte's Web" in packed
    assert '"uuid":"0"' in packed
    assert '"uuid":"1"' in packed
    assert "u-person" not in packed
    assert "u-event" not in packed
    echoed = ScoutEntity(
        uuid="u-dup",
        type="EVENT",
        name="Melanie finished a pottery project",
        node_kind="event",
        description="Melanie finished a pottery project",
    )
    echoed_payload = scout_entity_prompt_payload(echoed)
    assert "description" not in echoed_payload
    packed_aliases, aliases = compact_scout_entity_prompt_payloads([person, event])
    assert aliases == {"0": "u-person", "1": "u-event"}
    remapped = remap_batch_extract_aliases(
        BatchExtractResponse(
            relationships=[
                BatchRelationship(
                    tail="0",
                    tip="1",
                    name="MADE",
                    source_span="Melanie read Charlotte's Web",
                )
            ]
        ),
        aliases,
    )
    assert remapped.relationships[0].tail == "u-person"
    assert remapped.relationships[0].tip == "u-event"
    object_rel = remap_batch_extract_aliases(
        BatchExtractResponse(
            relationships=[
                BatchRelationship(
                    tail=BatchEndpoint(uuid="0", name="Melanie", type="PERSON"),
                    tip=BatchEndpoint(uuid="1", name="Read", type="EVENT"),
                    name="MADE",
                    source_span="Melanie read Charlotte's Web",
                )
            ]
        ),
        aliases,
    )
    assert object_rel.relationships[0].tail.uuid == "u-person"
    assert object_rel.relationships[0].tip.uuid == "u-event"
