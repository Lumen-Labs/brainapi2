"""Tests for logging in graph consolidation."""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/core/layers/graph_consolidation/graph_consolidation.py"
)


def _load_graph_consolidation():
    """Load graph_consolidation with its shared adapter imports stubbed."""
    stubs = {
        "src.core.agents.architect_agent": SimpleNamespace(
            ArchitectAgentRelationship=object
        ),
        "src.core.agents.janitor_agent": SimpleNamespace(JanitorAgent=object),
        "src.core.agents.kg_agent": SimpleNamespace(KGAgent=object),
        "src.services.input.agents": SimpleNamespace(
            cache_adapter=MagicMock(),
            embeddings_adapter=MagicMock(),
            graph_adapter=MagicMock(),
            llm_small_adapter=MagicMock(),
            vector_store_adapter=MagicMock(),
        ),
        "src.core.instances": SimpleNamespace(llm_small_adapter=MagicMock()),
    }
    spec = importlib.util.spec_from_file_location(
        "src.core.layers.graph_consolidation.graph_consolidation", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


def _records_for(module, caplog):
    """Return the log records emitted by the loaded graph_consolidation module."""
    return [record for record in caplog.records if record.name == module.__name__]


def test_consolidate_graph_logs_progress_without_stdout(caplog, capsys):
    """Progress messages are logged at DEBUG and nothing is printed to stdout."""
    module = _load_graph_consolidation()
    with patch.object(module, "JanitorAgent") as janitor_cls, patch.object(
        module, "KGAgent"
    ) as kg_cls:
        janitor_cls.return_value.run_graph_consolidator.return_value = [
            "task-1",
            "task-2",
        ]
        kg_cls.return_value.run_graph_consolidator_operator.return_value = "OK"
        caplog.set_level(logging.DEBUG, logger=module.__name__)

        module.consolidate_graph(["rel-1", "rel-2"], brain_id="brain-test")

    records = _records_for(module, caplog)
    assert [record.levelno for record in records] == [logging.DEBUG, logging.DEBUG]
    assert "Total batches: 1" in records[0].getMessage()
    assert "Janitor analysis for batch" in records[1].getMessage()
    assert "task-1" in records[1].getMessage()
    assert "task-2" in records[1].getMessage()
    assert janitor_cls.return_value.run_graph_consolidator.call_args.args[0] == [
        "rel-1",
        "rel-2",
    ]
    kg_operator = kg_cls.return_value.run_graph_consolidator_operator
    assert [call.args[0] for call in kg_operator.call_args_list] == [
        "task-1",
        "task-2",
    ]
    assert capsys.readouterr().out == ""


def test_consolidate_graph_logs_failed_task_and_continues(caplog, capsys):
    """A failed task logs its traceback and the loop still runs the next task."""
    module = _load_graph_consolidation()
    kg_operator = MagicMock()
    kg_operator.side_effect = [RuntimeError("boom"), "OK"]
    with patch.object(module, "JanitorAgent") as janitor_cls, patch.object(
        module, "KGAgent"
    ) as kg_cls:
        janitor_cls.return_value.run_graph_consolidator.return_value = [
            "failing-task",
            "next-task",
        ]
        kg_cls.return_value.run_graph_consolidator_operator = kg_operator
        caplog.set_level(logging.DEBUG, logger=module.__name__)

        module.consolidate_graph(["rel-1"], brain_id="brain-test")

    assert [call.args[0] for call in kg_operator.call_args_list] == [
        "failing-task",
        "next-task",
    ]
    records = _records_for(module, caplog)
    errors = [record for record in records if record.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is not None
    assert errors[0].exc_info[0] is RuntimeError
    assert "Exception error for kg_agent.run_graph_consolidator_operator" in errors[
        0
    ].getMessage()
    assert "boom" in caplog.text
    assert capsys.readouterr().out == ""
