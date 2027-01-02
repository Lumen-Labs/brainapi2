"""Offline checks: scripted model replies, no API key and no running BrainAPI."""

import asyncio
import sys
from pathlib import Path

import httpx
import pytest
from agentprobe.sweep import sweep
from agentprobe.testing import probe, script
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

import main
from fake_brainapi import BRAIN_ID, QUESTION


@pytest.fixture(autouse=True)
def fixture_brain(monkeypatch):
    """Use the one brain the stand-in server knows."""
    monkeypatch.setattr(main, "BRAIN_ID", BRAIN_ID)


@pytest.fixture(name="tools", scope="module")
def fixture_tools():
    """Load brainapi_recall from the stand-in server, through the real MCP adapter."""
    server = str(Path(__file__).with_name("fake_brainapi.py"))
    client = MultiServerMCPClient(
        {"brainapi": {"transport": "stdio", "command": sys.executable, "args": [server]}},
        tool_interceptors=[main.use_example_brain],
    )
    return asyncio.run(main.recall_tools(client))


def test_recalled_context_reaches_the_model(tools):
    """The fact BrainAPI returned is in the first request the model gets."""
    with probe() as p:
        model = p.model(script.reply("Priya Raman leads Project Heron.")).langchain()
        result = asyncio.run(p.arun(lambda q: main.answer(q, model, tools), QUESTION))
        result.assert_no_crash()
        result.assert_model_received("led by Priya Raman", role="tool", request=1)
        assert result.answer == "Priya Raman leads Project Heron."


@pytest.mark.parametrize("failure", ["timeout", httpx.ConnectError("connection refused")])
def test_a_failed_lookup_is_reported_to_the_model(tools, failure):
    """The run goes on, and the model is told that memory is unavailable."""
    with probe() as p:
        model = p.model(script.reply("Memory is unavailable right now.")).langchain()
        failing = p.wrap(tools)
        p.on("brainapi_recall").always_fail(with_=failure)
        result = asyncio.run(p.arun(lambda q: main.answer(q, model, failing), QUESTION))
        result.assert_no_crash()
        result.assert_model_received(main.LOOKUP_FAILED, role="tool", request=1)
        assert result.answer == "Memory is unavailable right now."


def test_an_error_inside_a_recall_result_is_a_failed_lookup(tools, monkeypatch):
    """BrainAPI returns its own errors as results, so nothing raises by itself."""
    monkeypatch.setattr(main, "BRAIN_ID", "another-brain")
    with probe() as p:
        model = p.model(script.reply("Memory is unavailable right now.")).langchain()
        result = asyncio.run(p.arun(lambda q: main.answer(q, model, tools), QUESTION))
        result.assert_no_crash()
        result.assert_model_received(main.LOOKUP_FAILED, role="tool", request=1)
        assert result.answer == "Memory is unavailable right now."


def test_the_model_can_correct_invalid_arguments(tools):
    """A bad argument is the model's to fix, so it sees what was wrong."""
    with probe() as p:
        bad = {"question": QUESTION, "as_of": "not a date"}
        model = p.model(
            script.tool_call("brainapi_recall", bad), script.reply("Priya Raman.")
        ).langchain()
        result = asyncio.run(p.arun(lambda q: main.answer(q, model, tools), QUESTION))
        result.assert_model_received("as_of is not a date", role="tool", request=2)
        assert result.answer == "Priya Raman."


def test_the_user_always_gets_a_reply(tools, monkeypatch):
    """Empty replies, endless tool calls and bad tool calls don't end the run."""
    monkeypatch.setenv("OPENAI_API_KEY", "not-used")

    async def ask(question):
        return await main.answer(question, ChatOpenAI(model="not-called"), tools)

    kinds = ["empty_reply", "stuck", "unknown_tool", "invalid_args", "cut_off_reply"]
    sweep(ask, QUESTION, include=kinds).assert_ok()
