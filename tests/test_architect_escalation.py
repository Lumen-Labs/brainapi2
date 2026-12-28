import os

ENV_DEFAULTS = {
    "BRAINPAT_TOKEN": "test-token",
    "MODELS_MODE": "local",
    "PIPELINE_MODE": "accurate",
    "EMBEDDINGS_LOCAL_MODEL": "local-model",
    "EMBEDDINGS_SMALL_MODEL": "small-model",
    "EMBEDDING_NODES_DIMENSION": "3",
    "EMBEDDING_TRIPLETS_DIMENSION": "3",
    "EMBEDDING_OBSERVATIONS_DIMENSION": "3",
    "EMBEDDING_DATA_DIMENSION": "3",
    "EMBEDDING_RELATIONSHIPS_DIMENSION": "3",
    "REDIS_HOST": "localhost",
    "REDIS_PORT": "6379",
    "NEO4J_HOST": "localhost",
    "NEO4J_PORT": "7687",
    "NEO4J_USERNAME": "neo4j",
    "NEO4J_PASSWORD": "password",
    "MILVUS_HOST": "localhost",
    "MILVUS_PORT": "19530",
    "MONGO_CONNECTION_STRING": "mongodb://localhost:27017",
    "CELERY_WORKER_CONCURRENCY": "1",
    "OLLAMA_HOST": "localhost",
    "OLLAMA_PORT": "11434",
    "OLLAMA_LLM_SMALL_MODEL": "small",
    "OLLAMA_LLM_LARGE_MODEL": "large",
}
for key, value in ENV_DEFAULTS.items():
    os.environ.setdefault(key, value)

from unittest.mock import MagicMock, patch

import pytest

from src.core.agents.architect_agent import ArchitectAgent
from src.core.agents.scout_agent import ScoutEntity
from src.core.saving.architect_batch import BatchExtractResponse
from src.core.saving.auto_kg import (
    _architect_parts_for_policy,
    _dense_architect_parts,
    _filter_entities_for_text,
)
from src.core.saving.node_policy import bind_ingest_policies, reset_ingest_policies
from src.core.saving.ingest_cost import IngestCostLedger
from src.utils.text_chunking import chunk_text


def _entity(uuid: str, name: str, type_: str = "Event"):
    return ScoutEntity(uuid=uuid, name=name, type=type_)


def test_chunk_text_splits_dialogue_on_single_newlines():
    lines = [f"Speaker: turn number {i} with some filler text." for i in range(20)]
    text = "\n".join(lines)
    parts = chunk_text(text, max_chars=200)
    assert len(parts) > 1
    assert all(len(p) <= 200 for p in parts)
    joined = "\n".join(parts)
    assert "Speaker: turn number 0" in joined
    assert "Speaker: turn number 19" in joined


def test_dense_architect_parts_splits_entity_heavy_dialogue():
    lines = [
        "Caroline: I applied to adoption agencies this week.",
        "Melanie: That is huge. How are Oscar and Bailey?",
        "Caroline: Oscar hid a bone. Bailey is new.",
        "Melanie: Show me Oliver too.",
        "Caroline: I also painted a horse with dad.",
        "Melanie: Proud of you.",
    ]
    text = "\n".join(lines)
    entities = [
        _entity(f"e{i}", name)
        for i, name in enumerate(
            [
                "Caroline",
                "Melanie",
                "Applied to adoption agencies",
                "Oscar",
                "Bailey",
                "Oliver",
                "Hid a bone",
                "Painted a horse",
                "Horseback riding",
                "Self-portrait",
                "Goodbyes",
                "Support",
                "Conversation",
            ]
        )
    ]
    assert len(entities) >= 12
    parts = _dense_architect_parts(
        text, entities, entity_threshold=12, dense_max_chars=120
    )
    assert len(parts) > 1
    session = "\n".join(f"Speaker (D1:{i}): turn number {i} about Caroline and Melanie." for i in range(24))
    session_entities = [_entity(f"n{i}", f"Name{i}") for i in range(21)]
    kept = _dense_architect_parts(
        session, session_entities, entity_threshold=12, dense_max_chars=4000
    )
    assert kept == [session.strip()]
    overflow = "\n".join(
        f"Speaker (D6:{i}): turn {i} about the museum, camping, and books."
        for i in range(40)
    )
    overflow_entities = [_entity(f"x{i}", f"Entity{i}") for i in range(59)]
    overflow_parts = _dense_architect_parts(
        overflow, overflow_entities, entity_threshold=12, dense_max_chars=4000
    )
    assert len(overflow_parts) > 1
    assert all(len(part) <= 4000 for part in overflow_parts)
    filtered = _filter_entities_for_text(entities, parts[0])
    assert filtered
    assert len(filtered) <= len(entities)


def test_concept_policy_skips_dense_architect_rechunk():
    text = "\n".join(
        f"Speaker (D7:{i}): turn {i} about running shoes, books, and destress."
        for i in range(80)
    )
    assert len(text) > 4000
    entities = [_entity(f"e{i}", f"Act {i}") for i in range(21)]
    atomic_tokens = bind_ingest_policies(node_policy="atomic")
    try:
        atomic_parts = _architect_parts_for_policy(
            text, entities, entity_threshold=12, dense_max_chars=4000
        )
    finally:
        reset_ingest_policies(*atomic_tokens)
    assert len(atomic_parts) > 1
    concept_tokens = bind_ingest_policies(node_policy="concept")
    try:
        concept_parts = _architect_parts_for_policy(
            text, entities, entity_threshold=12, dense_max_chars=4000
        )
    finally:
        reset_ingest_policies(*concept_tokens)
    assert concept_parts == [text.strip()]


def test_run_batch_extract_empty_with_escalate_disabled_stays_partial():
    agent = ArchitectAgent(
        llm_adapter=MagicMock(),
        cache_adapter=MagicMock(),
        kg=MagicMock(),
        vector_store=MagicMock(),
        embeddings=MagicMock(),
        ingestion_manager=MagicMock(),
    )
    source = "Alice met Bob."
    entities = [
        ScoutEntity(uuid="u1", name="Alice", type="PERSON"),
        ScoutEntity(uuid="u2", name="Bob", type="PERSON"),
    ]
    empty = BatchExtractResponse(relationships=[], new_nodes=[])

    with patch.object(agent, "_get_agent"), patch.object(
        agent, "run_tooler"
    ) as tooler:
        agent.agent = MagicMock()
        agent.agent.invoke.return_value = {
            "structured_response": empty,
            "messages": [],
        }
        ledger = IngestCostLedger()
        rels = agent.run_batch_extract(
            source,
            entities,
            cost_ledger=ledger,
            escalate=False,
            timeout=5,
            max_retries=1,
        )
        tooler.assert_not_called()
        assert rels == []
        assert ledger.architect_escalations == 0
        assert agent.agent.invoke.call_count >= 2
        assert ledger.architect_repair_calls == 1


def test_run_batch_extract_escalate_respects_zero_turn_budget():
    agent = ArchitectAgent(
        llm_adapter=MagicMock(),
        cache_adapter=MagicMock(),
        kg=MagicMock(),
        vector_store=MagicMock(),
        embeddings=MagicMock(),
        ingestion_manager=MagicMock(),
    )
    source = "Alice met Bob."
    entities = [
        ScoutEntity(uuid="u1", name="Alice", type="PERSON"),
        ScoutEntity(uuid="u2", name="Bob", type="PERSON"),
    ]
    empty = BatchExtractResponse(relationships=[], new_nodes=[])

    with patch.object(agent, "_get_agent"), patch.object(
        agent, "run_tooler"
    ) as tooler, patch(
        "src.core.agents.architect_agent.config"
    ) as mock_config:
        mock_config.ingest_architect_max_schema_calls = 2
        mock_config.ingest_architect_escalate_max_turns = 0
        agent.agent = MagicMock()
        agent.agent.invoke.return_value = {
            "structured_response": empty,
            "messages": [],
        }
        ledger = IngestCostLedger()
        rels = agent.run_batch_extract(
            source,
            entities,
            cost_ledger=ledger,
            escalate=True,
            timeout=5,
            max_retries=1,
        )
        tooler.assert_not_called()
        assert rels == []
        assert ledger.architect_escalations == 1
        assert agent.agent.invoke.call_count == 2
        assert ledger.architect_repair_calls == 1
        assert "escalate_budget_exhausted" in ledger.janitor_drop_reasons


@pytest.mark.parametrize("overflow", [False, True])
def test_run_batched_janitor_caps_llm_calls(overflow):
    from src.core.saving.ingest_limits import IngestModelLimitError, invocation_limits
    from src.constants.agents import ArchitectAgentEntity, ArchitectAgentRelationship

    agent = ArchitectAgent(
        llm_adapter=MagicMock(),
        cache_adapter=MagicMock(),
        kg=MagicMock(),
        vector_store=MagicMock(),
        embeddings=MagicMock(),
        ingestion_manager=MagicMock(),
    )

    pending = [
        ArchitectAgentRelationship(
            flow_key=f"f{i}",
            tail=ArchitectAgentEntity(uuid=f"t{i}", name=f"Tail{i}", type="PERSON"),
            tip=ArchitectAgentEntity(uuid=f"p{i}", name=f"Tip{i}", type="PERSON"),
            name="RELATED",
            description="not in source text at all",
            properties={},
        )
        for i in range(5)
    ]
    agent.pending_persistence_batches = [pending]
    agent.relationships_set = list(pending)

    janitor = MagicMock()
    def validate(input_relationships, **kwargs):
        if overflow and len(input_relationships) > 1:
            raise IngestModelLimitError("Model response exceeded the output limit")
        return "OK"

    janitor.run_atomic_janitor.side_effect = validate
    agent.janitor_agent = janitor
    agent._janitor_agent_brain_id = "default"

    ledger = IngestCostLedger()
    with patch(
        "src.core.agents.architect_agent.config"
    ) as mock_config, patch(
        "src.core.saving.grounding.triage_relationships_for_janitor"
    ) as triage_mock:
        mock_config.ingest_janitor_max_llm_calls = 1
        triage = MagicMock()
        triage.accept = []
        triage.reject = []
        triage.ambiguous = pending
        triage_mock.return_value = triage
        token = invocation_limits.set((None,))
        try:
            agent.run_batched_janitor(
                text="Alice met Bob.",
                brain_id="default",
                batch_size=2,
                cost_ledger=ledger,
            )
        finally:
            invocation_limits.reset(token)

    assert janitor.run_atomic_janitor.call_count == (3 if overflow else 1)
    assert agent.take_pending_relationships() == pending[:2]
    assert any(
        str(r).startswith("janitor_budget_exhausted")
        for r in ledger.janitor_drop_reasons
    )


def test_chunk_text_merges_session_header_into_body():
    header = (
        "Conversation between Caroline and Melanie.\n"
        "Session time: 1:51 pm on 15 July, 2023.\n"
        "Session id: session_8."
    )
    turns = "\n".join(
        f"Caroline (D8:{i}): filler about adoption and pottery class {i}."
        for i in range(80)
    )
    text = f"{header}\n\n{turns}"
    parts = chunk_text(text, max_chars=6000)
    assert parts
    assert parts[0].startswith("Conversation between")
    assert "Caroline (D8:0)" in parts[0]
    assert all("Session id: session_8." not in p or "Caroline (D8:0)" in p for p in parts)


def test_enrich_skips_architect_on_empty_scout_chunk():
    from src.core.saving import auto_kg

    header = "Conversation between Caroline and Melanie.\nSession id: session_8."
    body = "Caroline told Melanie she applied to adoption agencies this week."
    scout = MagicMock()

    class _Resp:
        def __init__(self, entities):
            self.entities = entities

    scout._run_chunk.side_effect = [
        _Resp([]),
        _Resp(
            [
                ScoutEntity(uuid="u1", name="Caroline", type="PERSON"),
                ScoutEntity(uuid="u2", name="Melanie", type="PERSON"),
                ScoutEntity(uuid="u3", name="Applied to adoption agencies", type="EVENT"),
            ]
        ),
    ]
    architect = MagicMock()
    architect.session_id = "s1"
    architect.relationships_set = []
    architect.pending_persistence_batches = []
    architect.take_pending_relationships.return_value = []
    architect.defer_janitor = True
    captured = []

    def _capture_batch(text, entities, **kwargs):
        captured.append((text, list(entities)))
        return []

    architect.run_batch_extract.side_effect = _capture_batch

    with patch.object(auto_kg, "ScoutAgent", return_value=scout), patch.object(
        auto_kg, "ArchitectAgent", return_value=architect
    ), patch.object(auto_kg, "IngestionManager", return_value=MagicMock()), patch.object(
        auto_kg, "source_cut", side_effect=[len(header) + 2, len(body)]
    ), patch.object(
        auto_kg.config, "pipeline_mode", "accurate"
    ), patch.object(
        auto_kg.config, "ingest_architect_mode", "batch"
    ), patch.object(
        auto_kg.config, "ingest_architect_prior_context", "scratchpad"
    ), patch.object(
        auto_kg.config, "ingest_architect_per_unit", True
    ), patch.object(
        auto_kg.config, "ingest_defer_janitor", False
    ), patch.object(
        auto_kg.config, "run_graph_consolidator", False
    ):
        auto_kg.enrich_kg_from_input(header + "\n\n" + body, brain_id="brain-empty-scout")

    assert scout._run_chunk.call_count == 2
    assert len(captured) == 1
    assert captured[0][0].endswith("[Current span]\n" + body)
    assert [e.name for e in captured[0][1]] == [
        "Caroline",
        "Melanie",
        "Applied to adoption agencies",
    ]
