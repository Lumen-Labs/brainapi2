from types import SimpleNamespace
from unittest.mock import patch

from src.constants.data import Brain
from src.constants.prompts.architect_agent import BATCH_ARCHITECT_SYSTEM_PROMPT
from src.constants.tasks.ingestion import IngestionTaskArgs
from src.services.api.constants.requests import IngestionRequestBody
from src.constants.prompts.concept_policy import (
    ATOMIC_PHRASE_RULE,
    CONCEPT_KIND_BLOCK,
    apply_node_policy_to_prompt,
    resolve_agent_prompt,
)
from src.constants.prompts.scout_agent import (
    SCOUT_AGENT_EXTRACT_ENTITIES_PROMPT,
    SCOUT_AGENT_SYSTEM_PROMPT,
)
from src.core.saving.node_policy import (
    bind_brain_ingest_policies,
    bind_ingest_policies,
    get_active_node_policy,
    get_active_pipeline_mode,
    reset_ingest_policies,
    resolve_brain_ingest_policies,
    validate_node_policy,
)


def test_validate_node_policy_defaults_atomic():
    from src.config import config, validate_ingest_node_policy

    assert validate_node_policy(None) == "atomic"
    assert validate_node_policy("CONCEPT") == "concept"
    assert validate_ingest_node_policy("atomic") == "atomic"
    try:
        validate_ingest_node_policy("phrase")
        raise AssertionError("expected invalid policy")
    except ValueError:
        pass
    assert config.ingest_node_policy in ("atomic", "concept")
    assert isinstance(config.ingest_concept_soft_merge, bool)
    assert int(config.janitor_hop_top_k) >= 0


def test_brain_policy_is_pinned_and_request_cannot_retarget():
    brain = Brain(name_key="freshconcept", ingest_node_policy="concept")
    policy, pipeline = resolve_brain_ingest_policies(brain)
    assert policy == "concept"
    assert pipeline is None
    env_tokens = bind_ingest_policies(node_policy="atomic")
    try:
        pinned = resolve_brain_ingest_policies(brain)
        assert pinned[0] == "concept"
        assert get_active_node_policy() == "atomic"
    finally:
        reset_ingest_policies(*env_tokens)


def test_pinned_pipeline_mode_overrides_server_default():
    brain = Brain(
        name_key="freshlight",
        ingest_node_policy="atomic",
        ingest_pipeline_mode="lightweight",
    )
    policy, pipeline = resolve_brain_ingest_policies(brain)
    assert policy == "atomic"
    tokens = bind_ingest_policies(node_policy=policy, pipeline_mode=pipeline)
    try:
        assert get_active_pipeline_mode() == "lightweight"
    finally:
        reset_ingest_policies(*tokens)


def test_ingest_request_cannot_override_pinned_policy():
    assert "ingest_node_policy" not in IngestionTaskArgs.model_fields
    assert "ingest_pipeline_mode" not in IngestionTaskArgs.model_fields
    body = IngestionRequestBody.model_validate(
        {
            "data": {"data_type": "text", "text_data": "hello"},
            "brain_id": "pinnedbrain",
            "ingest_node_policy": "concept",
            "ingest_pipeline_mode": "lightweight",
        }
    )
    dumped = body.model_dump()
    assert "ingest_node_policy" not in dumped
    assert "ingest_pipeline_mode" not in dumped
    assert body.brain_id == "pinnedbrain"


def test_bind_brain_ingest_policies_reads_pinned_record():
    brain = Brain(
        name_key="pinconcept",
        ingest_node_policy="concept",
        ingest_pipeline_mode="accurate",
    )
    fake = SimpleNamespace(get_brain=lambda name_key: brain)
    with patch("src.services.data.main.data_adapter", fake):
        tokens = bind_brain_ingest_policies("pinconcept")
        try:
            assert get_active_node_policy() == "concept"
            assert get_active_pipeline_mode() == "accurate"
        finally:
            reset_ingest_policies(*tokens)


def test_concept_prompts_drop_atomic_phrase_rule():
    atomic = apply_node_policy_to_prompt(SCOUT_AGENT_EXTRACT_ENTITIES_PROMPT, "atomic")
    concept = apply_node_policy_to_prompt(SCOUT_AGENT_EXTRACT_ENTITIES_PROMPT, "concept")
    assert ATOMIC_PHRASE_RULE in atomic
    assert ATOMIC_PHRASE_RULE not in concept
    assert CONCEPT_KIND_BLOCK in concept
    tokens = bind_ingest_policies(node_policy="concept")
    try:
        system = resolve_agent_prompt("SCOUT_AGENT_SYSTEM_PROMPT", SCOUT_AGENT_SYSTEM_PROMPT)
        extract = resolve_agent_prompt(
            "SCOUT_AGENT_EXTRACT_ENTITIES_PROMPT", SCOUT_AGENT_EXTRACT_ENTITIES_PROMPT
        )
        assert "John went to New York City" in system
        assert ATOMIC_PHRASE_RULE not in system
        assert ATOMIC_PHRASE_RULE not in extract
        assert "not composite" not in extract.lower()
        assert "reusable categories" in system
        architect = apply_node_policy_to_prompt(
            BATCH_ARCHITECT_SYSTEM_PROMPT, "concept"
        )
        assert ATOMIC_PHRASE_RULE not in architect
        assert CONCEPT_KIND_BLOCK in architect
        assert "one-off filler nouns" in system
        lowered_system = system.lower()
        lowered_extract = extract.lower()
        lowered_architect = architect.lower()
        assert "at most 4 concept" in lowered_architect
        assert "never omit event hubs" in lowered_system
        assert "never omit event hubs" in lowered_extract
        assert "dropped after scout" in lowered_system
        assert "dropped after scout" in lowered_extract
        assert "one hub per clause" not in lowered_system
        assert "one hub per clause" not in lowered_extract
        assert "one hub per clause" not in lowered_architect
        assert "temporally anchored" in lowered_system
        assert "temporally anchored" in lowered_extract
        assert "temporally anchored" in lowered_architect
        assert "purchase" in lowered_system
        assert "purchase" in lowered_extract
        assert "do not emit one event per clause" in lowered_system
    finally:
        reset_ingest_policies(*tokens)
