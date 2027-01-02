"""Tests for compact extraction parsing, expansion, and token size."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from src.core.agents.architect_agent import ArchitectAgent
from src.core.agents.scout_agent import ScoutAgent, ScoutEntity
from src.core.saving.architect_batch import validate_batch_extract
from src.core.saving.chunk_provenance import translate_relationship_spans
from src.core.saving.compact_extract import (
    parse_compact_extract,
    salvage_truncated_json,
    shorten_scout_entities,
)
from src.core.saving.ingest_cost import count_source_tokens


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "compact_extract_fixture.json"


def _fixture():
    return json.loads(FIXTURE_PATH.read_text())


def _entities(raw):
    return [
        ScoutEntity(
            uuid=item["uuid"],
            name=item["name"],
            type=item["type"],
            description=item.get("description"),
            happened_at=item.get("happened_at"),
            properties=item.get("properties") or {},
        )
        for item in raw
    ]


def test_parse_compact_extract_expands_refs_and_spans():
    """test parse compact extract expands refs and spans()."""
    data = _fixture()
    entities = _entities(data["entities"])
    extracted, issues = parse_compact_extract(
        data["compact_extract"],
        source_text=data["source"],
        scout_entities=entities,
    )
    assert not issues
    assert len(extracted.relationships) == 4
    first = extracted.relationships[0]
    assert first.tail.uuid == "u-alice"
    assert first.tail.name == "Alice"
    assert first.tail.type == "PERSON"
    assert first.tip.uuid == "u-hiring"
    assert first.tip.description
    assert first.source_span == data["source"][0:46]
    assert first.span_start == 0
    assert first.span_end == 46
    assert first.description
    validation = validate_batch_extract(
        extracted, source_text=data["source"], scout_entities=entities
    )
    assert validation.usable
    assert len(validation.accepted) == 4


def test_parse_compact_extract_accepts_verbose_payload():
    """test parse compact extract accepts verbose payload()."""
    data = _fixture()
    entities = _entities(data["entities"])
    extracted, issues = parse_compact_extract(
        data["verbose_extract"],
        source_text=data["source"],
        scout_entities=entities,
    )
    assert not issues
    assert extracted.relationships[0].tail.name == "Alice"
    assert extracted.relationships[0].source_span.startswith("Alice hired Bob")


def test_parse_compact_extract_malformed_payload():
    """test parse compact extract malformed payload()."""
    extracted, issues = parse_compact_extract(
        "not-json",
        source_text="Alice hired Bob.",
        scout_entities=[],
    )
    assert extracted.relationships == []
    assert issues[0].reason == "malformed_payload"


def test_parse_compact_extract_missing_and_unknown_ids():
    """test parse compact extract missing and unknown ids()."""
    data = _fixture()
    entities = _entities(data["entities"])
    extracted, issues = parse_compact_extract(
        {
            "relationships": [
                {"tip": "e1", "name": "MADE", "span_start": 0, "span_end": 10},
                {"tail": "e0", "name": "MADE", "span_start": 0, "span_end": 10},
                {
                    "tail": "missing",
                    "tip": "e1",
                    "name": "MADE",
                    "span_start": 0,
                    "span_end": 10,
                },
            ]
        },
        source_text=data["source"],
        scout_entities=entities,
    )
    assert extracted.relationships == []
    assert [issue.reason for issue in issues] == [
        "missing_tail_id",
        "missing_tip_id",
        "unknown_tail_id",
    ]


def test_parse_compact_extract_bad_spans_and_quote_anchor():
    """test parse compact extract bad spans and quote anchor()."""
    data = _fixture()
    entities = _entities(data["entities"])
    extracted, issues = parse_compact_extract(
        {
            "relationships": [
                {
                    "tail": "e0",
                    "tip": "e1",
                    "name": "MADE",
                    "span_start": 40,
                    "span_end": 4,
                },
                {
                    "tail": "e2",
                    "tip": "e3",
                    "name": "IN_LOCATION",
                    "quote": "Bob reported to Alice in Berlin.",
                },
                {
                    "tail": "e0",
                    "tip": "e2",
                    "name": "HIRED",
                    "quote": "Alice hired Bob as a contractor",
                },
            ]
        },
        source_text=data["source"],
        scout_entities=entities,
    )
    assert [issue.reason for issue in issues] == ["bad_span"]
    assert len(extracted.relationships) == 2
    assert extracted.relationships[0].source_span == "Bob reported to Alice in Berlin."
    assert extracted.relationships[1].span_start == 0


def test_compact_expansion_keeps_piece_relative_spans_for_provenance():
    """test compact expansion keeps piece relative spans for provenance()."""
    piece = "Bob reported to Alice in Berlin."
    prefix = "[Prior scratchpad]\nsummary of earlier pieces\n\n[Current unit]\n"
    unit = prefix + piece
    entities = [
        ScoutEntity(uuid="u-bob", name="Bob", type="PERSON"),
        ScoutEntity(uuid="u-berlin", name="Berlin", type="CITY"),
    ]
    start = unit.index("Bob reported")
    end = start + len(piece)
    extracted, issues = parse_compact_extract(
        {
            "relationships": [
                {
                    "tail": "e0",
                    "tip": "e1",
                    "name": "IN_LOCATION",
                    "span_start": start,
                    "span_end": end,
                }
            ]
        },
        source_text=unit,
        scout_entities=entities,
    )
    assert not issues
    rel = extracted.relationships[0]
    assert rel.source_span == piece
    document = "Earlier notes. " + piece
    stored = type(
        "Rel",
        (),
        {
            "properties": {
                "source_span": rel.source_span,
                "span_start": rel.span_start,
                "span_end": rel.span_end,
            }
        },
    )()
    translate_relationship_spans(
        [stored],
        unit_text=unit,
        piece_text=piece,
        document_text=document,
        piece_start=document.index(piece),
    )
    props = stored.properties
    assert document[props["span_start"] : props["span_end"]] == piece


def test_salvage_truncated_compact_json():
    """test salvage truncated compact json()."""
    raw = (
        '{"new_nodes": [], "relationships": ['
        '{"tail": "e0", "tip": "e1", "name": "MADE", "span_start": 0, "span_end": 12},'
        '{"tail": "e1", "tip": "e2", "name": "TARGE'
    )
    salvaged = salvage_truncated_json(raw)
    assert salvaged is not None
    assert len(salvaged["relationships"]) == 1
    assert salvaged["relationships"][0]["name"] == "MADE"


def test_shorten_scout_entities_drops_non_event_descriptions():
    """test shorten scout entities drops non event descriptions()."""
    entities = [
        ScoutEntity(
            name="Alice",
            type="PERSON",
            description="Alice hired Bob as a contractor.",
        ),
        ScoutEntity(
            name="Hiring",
            type="EVENT",
            description=(
                "Alice hired Bob as a contractor on 12/03/2024 "
                "for a very long contract description that should be clipped."
            ),
        ),
    ]
    shorten_scout_entities(entities)
    assert entities[0].description is None
    assert entities[1].description
    assert len(entities[1].description) <= 160


def test_compact_vs_verbose_output_tokens_on_fixture():
    """test compact vs verbose output tokens on fixture()."""
    data = _fixture()
    verbose_blob = json.dumps(
        {
            "scout": data["verbose_scout"],
            "architect": data["verbose_extract"],
        },
        separators=(",", ":"),
    )
    compact_blob = json.dumps(
        {
            "scout": data["compact_scout"],
            "architect": data["compact_extract"],
        },
        separators=(",", ":"),
    )
    verbose_tokens, tokenizer, estimated = count_source_tokens(verbose_blob)
    compact_tokens, _, _ = count_source_tokens(compact_blob)
    assert tokenizer == "tiktoken/cl100k_base"
    assert estimated is False
    assert compact_tokens < verbose_tokens
    reduction = 1 - (compact_tokens / verbose_tokens)
    print(
        "compact_extract_token_compare "
        f"verbose_chars={len(verbose_blob)} compact_chars={len(compact_blob)} "
        f"verbose_tokens={verbose_tokens} compact_tokens={compact_tokens} "
        f"reduction={reduction:.1%}"
    )
    assert reduction >= 0.40


def _architect():
    return ArchitectAgent(
        llm_adapter=MagicMock(),
        cache_adapter=MagicMock(),
        kg=MagicMock(),
        vector_store=MagicMock(),
        embeddings=MagicMock(),
        ingestion_manager=MagicMock(),
    )


def test_run_batch_extract_compact_queues_expanded_relationships():
    """test run batch extract compact queues expanded relationships()."""
    data = _fixture()
    agent = _architect()
    entities = _entities(data["entities"])
    with patch(
        "src.core.agents.architect_agent.compact_extract_enabled", return_value=True
    ), patch.object(agent, "_get_agent"), patch.object(agent, "run_tooler") as tooler:
        agent.agent = MagicMock()
        agent.agent.invoke.return_value = {
            "structured_response": data["compact_extract"],
            "messages": [],
        }
        rels = agent.run_batch_extract(
            data["source"],
            entities,
            escalate=True,
            timeout=5,
        )
        tooler.assert_not_called()
        assert len(rels) == 4
        assert rels[0].tail.name == "Alice"
        assert rels[0].tip.name == "Hiring"
        assert rels[0].properties.get("source_span")
        prompt = agent.agent.invoke.call_args.args[0]["messages"][0]["content"]
        assert "span_start" in prompt
        assert "e0" in prompt


def test_run_batch_extract_compact_repairs_only_invalid_items():
    """test run batch extract compact repairs only invalid items()."""
    data = _fixture()
    agent = _architect()
    entities = _entities(data["entities"])
    bad = {
        "relationships": [
            data["compact_extract"]["relationships"][0],
            {
                "tail": "missing",
                "tip": "e1",
                "name": "MADE",
                "span_start": 0,
                "span_end": 10,
            },
        ]
    }
    repaired = {"relationships": [data["compact_extract"]["relationships"][1]]}
    with patch(
        "src.core.agents.architect_agent.compact_extract_enabled", return_value=True
    ), patch.object(agent, "_get_agent"), patch.object(agent, "run_tooler"):
        agent.agent = MagicMock()
        agent.agent.invoke.side_effect = [
            {"structured_response": bad, "messages": []},
            {"structured_response": repaired, "messages": []},
        ]
        rels = agent.run_batch_extract(
            data["source"],
            entities,
            escalate=False,
            timeout=5,
        )
        assert agent.agent.invoke.call_count == 2
        repair_prompt = agent.agent.invoke.call_args_list[1].args[0]["messages"][0][
            "content"
        ]
        assert "Repair ONLY the invalid items" in repair_prompt
        assert "unknown_tail_id" in repair_prompt
        assert len(rels) == 2


def test_run_batch_extract_compact_continues_after_truncation():
    """test run batch extract compact continues after truncation()."""
    data = _fixture()
    agent = _architect()
    entities = _entities(data["entities"])
    truncated = (
        '{"relationships": ['
        '{"tail": "e0", "tip": "e1", "name": "MADE", '
        '"span_start": 0, "span_end": 46, "amount": 40},'
        '{"tail": "e1", "tip": "e2", "name": "TARGE'
    )
    continued = {
        "relationships": data["compact_extract"]["relationships"][1:]
    }
    with patch(
        "src.core.agents.architect_agent.compact_extract_enabled", return_value=True
    ), patch.object(agent, "_get_agent"), patch.object(agent, "run_tooler") as tooler:
        agent.agent = MagicMock()
        agent.agent.invoke.side_effect = [
            {
                "structured_response": None,
                "messages": [
                    AIMessage(
                        content=truncated,
                        response_metadata={"stopReason": "max_tokens"},
                    )
                ],
            },
            {"structured_response": continued, "messages": []},
        ]
        rels = agent.run_batch_extract(
            data["source"],
            entities,
            escalate=True,
            timeout=5,
        )
        tooler.assert_not_called()
        assert agent.agent.invoke.call_count == 2
        continue_prompt = agent.agent.invoke.call_args_list[1].args[0]["messages"][0][
            "content"
        ]
        assert "cut off at the output limit" in continue_prompt
        assert len(rels) >= 2


def test_scout_compact_continues_after_truncation():
    """test scout compact continues after truncation()."""
    scout = ScoutAgent(None, None, None, None, None)
    scout.agent = MagicMock()
    scout._get_agent = MagicMock(return_value=scout.agent)  # pylint: disable=protected-access
    truncated = (
        '{"entities": ['
        '{"type": "PERSON", "name": "Alice"},'
        '{"type": "EVENT", "name": "Hir'
    )
    scout.agent.invoke.side_effect = [
        {
            "structured_response": None,
            "messages": [
                AIMessage(
                    content=truncated,
                    response_metadata={"stopReason": "max_tokens"},
                )
            ],
        },
        {
            "structured_response": {
                "entities": [
                    {"type": "PERSON", "name": "Bob"},
                    {"type": "CITY", "name": "Berlin"},
                ]
            },
            "messages": [],
        },
    ]
    with patch(
        "src.core.agents.scout_agent.compact_extract_enabled", return_value=True
    ):
        response = scout.run(
            "Alice hired Bob as a contractor on 12/03/2024. Bob reported to Alice in Berlin."
        )
    names = [entity.name for entity in response.entities]
    assert names == ["Alice", "Bob", "Berlin"]
    continue_prompt = scout.agent.invoke.call_args_list[1].args[0]["messages"][0][
        "content"
    ]
    assert "cut off" in continue_prompt
