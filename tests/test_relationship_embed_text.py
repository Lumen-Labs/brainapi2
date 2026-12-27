from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.constants.agents import ArchitectAgentEntity, ArchitectAgentRelationship
from src.constants.embeddings import Vector
from src.core.saving.ingestion_manager import IngestionManager
from src.core.search.catalog_graph import relationship_embed_text
from src.scripts.reembed import ingestion_text_for_row

NESTED = {"description": "Cron jobs require a config file"}


@pytest.mark.parametrize(
    ("description", "properties", "expected"),
    [
        ("Top", NESTED, "Top"),
        ("", NESTED, NESTED["description"]),
        ("  ", NESTED, NESTED["description"]),
        (None, NESTED, NESTED["description"]),
        (None, {"description": " "}, "REQUIRES"),
        (None, None, "REQUIRES"),
    ],
)
def test_the_description_is_used_before_the_name(description, properties, expected):
    assert relationship_embed_text("REQUIRES", description, properties) == expected


def test_ingestion_embeds_a_description_stored_in_properties():
    embeddings = MagicMock()
    embeddings.embed_text.return_value = Vector(id="x", embeddings=[1.0], metadata={})
    ends = [ArchitectAgentEntity(uuid=n, name=n, type="THING", flow_key="f") for n in ("a", "b")]
    relationship = ArchitectAgentRelationship(
        name="REQUIRES", properties=dict(NESTED), tail=ends[0], tip=ends[1], flow_key="f"
    )
    IngestionManager(embeddings, MagicMock(), MagicMock()).embed_rel_vector(relationship)
    embeddings.embed_text.assert_called_once_with(NESTED["description"])


def test_batch_ingestion_embeds_a_description_stored_in_properties(monkeypatch):
    from src.workers.tasks import ingestion

    adapter = MagicMock()
    adapter.embed_texts.side_effect = lambda texts: [
        Vector(id=text, embeddings=[float(len(text))], metadata={}) for text in texts
    ]
    monkeypatch.setattr(ingestion, "embeddings_adapter", adapter)
    row = {
        "uuid": "r", "name": "REQUIRES", "flow_key": "f", "properties": dict(NESTED),
        "tail": {"uuid": "a", "name": "Cron job", "type": "THING"},
        "tip": {"uuid": "b", "name": "Config file", "type": "THING"},
    }
    result = ingestion.extract_architect_relationships(
        [row], brain_id="brain", parent_task_id="task", source_chunk_id="chunk",
        source_key=None, source_timestamp=None,
    )
    texts = [text for call in adapter.embed_texts.call_args_list for text in call.args[0]]
    assert NESTED["description"] in texts
    assert "REQUIRES" not in texts
    assert result["relationships"][0]["description_embedding"] == [float(len(NESTED["description"]))]


def test_reembedding_uses_the_same_text():
    row = {"id": 1, "uuid": "r", "metadata": {"uuid": "r", "predicate": "REQUIRES"}}
    sidecar = {"relationships": {"r": {"rel_type": "REQUIRES", "description": NESTED["description"]}}}
    assert ingestion_text_for_row("relationships", row, sidecar) == NESTED["description"]
