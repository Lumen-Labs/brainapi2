# LangGraph agent with BrainAPI memory over MCP

A small [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) agent that answers
from BrainAPI. It saves three facts with `brainapi_remember`, looks your question up with
`brainapi_recall`, and gives the result to the model.

The graph makes the first lookup itself, because a model can skip a tool and guess. After that the
model can call `brainapi_recall` again if it needs more.

## Prerequisites

- Python 3.11 or newer.
- BrainAPI running locally, with its MCP server on `http://localhost:8001/mcp`
  (see the [main README](../../README.md)).
- An OpenAI API key, or a local model server that speaks the OpenAI API, such as Ollama.

## Install

```sh
cd examples/langgraph
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```sh
export BRAINPAT_TOKEN="your BrainAPI token"
export OPENAI_API_KEY="your OpenAI key"
python main.py "Who leads Project Heron?"
```

To use a local Ollama model instead of OpenAI:

```sh
export OPENAI_API_KEY="ollama"
export OPENAI_BASE_URL="http://localhost:11434/v1"
export OPENAI_MODEL="qwen2.5:7b"
```

Expected output (the model's wording can differ, and later runs say `already_known`):

```text
added: Project Heron is led by Priya Raman.
added: Project Heron launches on 14 March 2027.
added: The Project Heron budget is 40,000 euros.

Q: Who leads Project Heron?
A: Project Heron is led by Priya Raman.
```

The script exits with a non-zero status if BrainAPI can't be reached at the start, a fact isn't
saved, or the model gives no answer. If only the lookup fails, the model says that memory is
unavailable and the script exits normally.

| Variable | Default | Meaning |
| --- | --- | --- |
| `BRAINPAT_TOKEN` | required | BrainAPI token, sent as a Bearer token |
| `BRAINAPI_MCP_URL` | `http://localhost:8001/mcp` | BrainAPI MCP server |
| `BRAINAPI_BRAIN_ID` | `langgraphexample` | Brain that stores the sample facts |
| `OPENAI_API_KEY` | required | Key for the model |
| `OPENAI_BASE_URL` | OpenAI | Any server that speaks the OpenAI API |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name |

## Test

```sh
python -m pytest -q
```

Run them when you change this example or bump one of its dependencies. They take about two seconds
and need no API key and no running BrainAPI. The model's replies are scripted with
[AgentProbe](https://github.com/chhayankjain/agentprobe-toolkit), and `fake_brainapi.py` stands in
for the MCP server. They check that:

- the right brain and question are used, the recalled fact reaches the model, and the model's answer
  reaches the user;
- when a lookup times out, the connection is lost or BrainAPI returns an error, the run goes on and
  the model is told that memory is unavailable;
- the model sees what was wrong when it sends an invalid argument, so it can correct it;
- the user still gets a reply when the model returns nothing, keeps calling tools or sends a bad
  tool call.

## Troubleshooting

- **`KeyError: 'BRAINPAT_TOKEN'`**: set the variable in the shell that runs the script.
- **`ConnectError`**: BrainAPI's MCP server isn't running at `BRAINAPI_MCP_URL`. Check it with
  `curl http://localhost:8001/health`.
- **`BrainAPI did not save a fact`**: the message gives BrainAPI's reason. With a token that belongs
  to one brain, set `BRAINAPI_BRAIN_ID` to that brain.
- **The answer ignores the recalled facts**: try a larger model. Small local models don't always
  follow the instructions.

## Tested with

- BrainAPI 2.23.14, run from source with PostgreSQL storage
- LangGraph 1.3.6, langchain-core 1.9.8 and langchain-mcp-adapters 0.3.2
- Python 3.11 and 3.12
- `qwen2.5:7b` on Ollama
