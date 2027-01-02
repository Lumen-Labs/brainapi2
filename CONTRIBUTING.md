# Contributing to BrainAPI

Thank you for your interest in BrainAPI (`brainapi2`), the memory and context layer for AI agents from Lumen Platforms, Inc. This guide explains how to set up a working copy, how to check your changes, and how a pull request moves from your fork to a merge.

You do not have to write code to help. Fixing a typo, adding a test, trying the quickstart on your machine and reporting what broke, and reviewing other people's pull requests all count as contributions.

## Contents

- [Before you start](#before-you-start)
- [Licensing and the CLA](#licensing-and-the-cla)
- [Development setup](#development-setup)
- [Running tests and checks](#running-tests-and-checks)
- [Branch and pull request flow](#branch-and-pull-request-flow)
- [Commit messages](#commit-messages)
- [AI-assisted contributions](#ai-assisted-contributions)
- [Project layout](#project-layout)
- [Getting help](#getting-help)

## Before you start

1. Search the existing issues and pull requests of this repository (the **Issues** and **Pull requests** tabs).
2. Look for issues labelled `good first issue` or `help wanted`. Each one lists the files involved, the steps and the acceptance criteria.
3. **Open or claim an issue before you write code**, unless the change is trivial (a typo, a broken link or a one-line fix). Comment on the issue to say you want to take it. A maintainer will reply and assign it to you. This avoids two people building the same thing.
4. For anything that changes public behaviour (API routes, configuration variables, data formats), describe your approach in the issue first and wait for a maintainer to agree.
5. Read the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, follow [SECURITY.md](SECURITY.md) and **do not** open a public issue.

Maintainers aim to give a first reply to new issues and pull requests within **2 business days**.

## Licensing and the CLA

BrainAPI is licensed under the **Business Source License 1.1** ([LICENSE](LICENSE)). Its Licensor is Lumen Platforms, Inc., its Additional Use Grant is None, its Change Date is 13 August 2030, and its Change License is the Apache License, Version 2.0 (the text is in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)). A commercial licence is available; see the License section of the [README](README.md). The repository has no separate licence file for individual folders; `LICENSE` is the licence of the repository.

Every contributor signs a **Contributor License Agreement (CLA)** before a pull request can be merged. The text (version 1.1) is in [this gist](https://gist.github.com/ChrisCoder9000/94971944a982ef42c3d3bbb0817e39d8).

How it works:

1. Open your first pull request as usual.
2. The **CLA Assistant** bot comments on the pull request with a link.
3. Follow the link and sign with your GitHub account. You sign once. The signature covers your later pull requests to this repository.
4. The CLA check turns green. **A pull request cannot be merged until the CLA is signed.**

If you contribute on behalf of an employer, make sure you are allowed to. If you have questions about the CLA, ask in your pull request or write to contact@brain-api.dev.

Do not copy code from other projects unless its licence is compatible with the repository's licence (see [LICENSE](LICENSE)), and say so in the pull request.

## Development setup

### Prerequisites

| Tool | Version | Needed for |
| --- | --- | --- |
| Python | 3.11 or 3.12 (`pyproject.toml` requires >=3.11,<4; the container image uses 3.11; the repository's workflow files use 3.12) | Core service, tests |
| [Poetry](https://python-poetry.org/) | 2.x (the workflow files pin 2.1.3) | Python dependencies |
| Docker with Compose | recent | Backing services (Neo4j, Milvus, MongoDB, Redis, RabbitMQ) |
| A C++ compiler | any | Only if no prebuilt wheel exists for `cpp-chunker` on your platform |
| Node.js | 22.x | `console/` (web UI) and `tui/` (installer CLI) |
| Rust | 1.85.0 (`mcp-stdio-http-bridge/rust-toolchain.toml`) | Only for `mcp-stdio-http-bridge/` |

### Dev container (optional)

[`.devcontainer/`](.devcontainer/devcontainer.json) provides Python 3.11, Poetry, Node.js, Docker-in-Docker and pre-commit, and runs `poetry install` for you. Rust is not included. Open the repository in VS Code and run **Dev Containers: Reopen in Container**, or create a GitHub Codespace. Docker runs inside the container, so you can use the `make start-*` targets there. On Windows, clone inside WSL or use **Dev Containers: Clone Repository in Container Volume**, so that files keep LF line endings.

### Pre-commit hooks (optional)

The hooks check whitespace, end-of-file newlines, YAML and JSON syntax, large files, private keys and merge-conflict markers. They do not run formatters, linters or tests.

```sh
pipx install pre-commit   # already installed in the dev container
pre-commit install        # run the hooks on each commit
pre-commit run            # or check the staged files by hand
```

### Fork and clone

```sh
git clone https://github.com/<your-username>/brainapi2.git
cd brainapi2
git remote add upstream https://github.com/Lumen-Labs/brainapi2.git   # the repository URL shown on its GitHub page
poetry install
```

Heavy optional extras (local OCR, local ML models) are installed on demand with `make install-extras`, which reads your `.env`.

### Configuration

Copy the example environment file and edit it:

```sh
cp .env.example .env
```

`.env` is for your machine only. **Never commit it, and never paste real keys, tokens or passwords into issues, pull requests or logs.** The example file documents the variables. Use the model providers that the README and `.env.example` already document.

You do **not** need a configured `.env` or any API key to run the unit tests: `tests/conftest.py` sets safe test values before the test run starts.

### Run the stack from source

```sh
make start-all       # backing services + API (:8000) + MCP (:8001) + Celery worker
make stop-all
```

Useful single targets: `make start-api`, `make start-mcp`, `make start-neo4j` (and the other `start-*` / `stop-*` pairs in the `Makefile`). Console in dev mode: `make start-api` in one terminal and `make start-console-dev` in another (http://localhost:5173/console/).

If you only want a running instance, the quickest route is the TUI: `npm install -g brainapi-tui`, then `brainapi init` and `brainapi start`. See [`tui/README.md`](tui/README.md).

## Running tests and checks

**Some GitHub Actions checks run on pull requests, but they are not required.** Run the checks on your own machine and paste the results into your pull request (the template asks for them). Maintainers re-run the checks locally before they merge.

Run the checks that match the files you changed. If you changed Python, run the Python checks. If you changed `console/` or `tui/`, run those as well.

### Python (core, plugins)

```sh
# the whole suite
poetry run pytest -q

# one file, or tests that match a name
poetry run pytest -q tests/test_source_sync.py
poetry run pytest -q -k "plain_text"

# byte-compile check used by the project's workflow files
poetry run python -m compileall -q src tests deploy/backup_restore.py

# lint (configuration in .pylintrc and pyproject.toml): run it on the files you changed
poetry run pylint path/to/changed_file.py
```

Notes:

- Tests are in `tests/` and use pytest. Add a test for every bug you fix and every behaviour you add. Keep tests deterministic and free of network access; use mocks or the fixtures in `tests/`.
- A few end-to-end test modules need a real PostgreSQL or Neo4j. They read `PROGRESSIVE_POSTGRES_TEST_URI`, `NEO4J_E2E_REQUIRED` and the `NEO4J_*` variables (see the top of `tests/test_intent_mcp_backends_e2e.py` and `tests/test_graph_injection_neo4j_e2e.py`). You do not have to run them unless your change touches that code. Say in the pull request which ones you ran.
- If you change `pyproject.toml` dependencies, discuss it in the issue first. The repository keeps both `poetry.lock` and `uv.lock` in sync (`poetry check --lock` and `uv lock --check` must pass).
- There is no code formatter configured for Python. Follow the style of the file you are editing, and do not reformat code you did not change. Do not add new pylint warnings to the code you touch.

### Evaluation and benchmark helpers

Only if you changed `evals/` or `benchmarks/`:

```sh
python -m venv evals/.venv
evals/.venv/bin/pip install -r evals/requirements.txt pytest
PYTHONPATH=. EVAL_EMBEDDING_PROVIDER=hash EVAL_RERANKER=lexical evals/.venv/bin/pytest -q evals/tests

python -m venv benchmarks/.venv
benchmarks/.venv/bin/pip install -r benchmarks/requirements.txt pytest
benchmarks/.venv/bin/pytest -q benchmarks/locomo/test_sota_helpers.py benchmarks/beam/test_beam_helpers.py
```

### LangGraph example

Only if you changed `examples/langgraph/`:

```sh
python -m venv examples/langgraph/.venv
examples/langgraph/.venv/bin/pip install -r examples/langgraph/requirements.txt
(cd examples/langgraph && .venv/bin/python -m pytest -q)
```

### Console (web UI)

```sh
cd console
npm ci
npm run build      # runs the TypeScript check and the production build
```

### TUI (installer CLI)

```sh
cd tui
npm ci
npm run typecheck
npm run build
```

The TUI scripts regenerate `tui/src/embedded/install-extras-script.ts` from `scripts/install_extras.py`. If you change `scripts/install_extras.py`, commit the regenerated file too. The console build writes `console/tsconfig.tsbuildinfo`, a build cache. Check `git status` before you commit.

### MCP stdio bridge (Rust)

```sh
cd mcp-stdio-http-bridge
cargo test --locked
```

## Branch and pull request flow

1. **Sync** your fork with `upstream/main` (`git fetch upstream && git switch main && git merge --ff-only upstream/main`).
2. **Branch** from `main` with a short descriptive name: `fix/short-description`, `feat/short-description`, `docs/short-description` or `test/short-description`.
3. **Make a focused change.** One pull request should do one thing and link one issue. Large mixed pull requests are hard to review and will be asked to split.
4. **Run the checks** from the section above and keep the output.
5. **Open the pull request** against the `main` branch of this repository. Fill in the template. Link the issue (`Closes #123`), describe what changed and why, and **paste the output of your local test and lint runs**. Pull requests without test results will be asked to add them.
6. **Sign the CLA** when the CLA Assistant bot asks you to (first pull request only).
7. **Review.** A maintainer will review your pull request. Please respond to comments and push follow-up commits to the same branch. Do not force-push over a review in progress unless asked; maintainers may squash on merge.
8. **Merge.** Maintainers review pull requests. Once the review is complete, the pull request contains the pasted local results, and the CLA is signed, **only the project owner merges it**.

A pull request with no activity for **30 days** is marked stale. If there is still no activity **14 days** after that, it is closed. Comment on it to keep it open, and you are welcome to reopen a closed one.

## Commit messages

The existing history uses short, imperative subject lines that describe the change, for example:

```text
Fix re-embed text, reconcile, and per-store Bedrock dimensions.
Return grounded recall evidence consistently across MCP and HTTP
docs(readme): add v3 event-centric section and console screenshots
```

Please follow this:

- Subject: imperative mood, about 72 characters or fewer, no trailing full stop needed.
- Body (optional, recommended for non-trivial changes): explain *why* the change is needed and anything a reviewer should know. Wrap at about 80 characters.
- A `type(scope):` prefix such as `docs(readme):` or `fix(plugins):` is welcome but not required.
- Reference the issue in the pull request description (`Closes #123`).
- Keep unrelated changes in separate commits. Commits are not required to be signed off; the CLA covers your contribution.

## AI-assisted contributions

You may use AI tools to help you write code. You remain responsible for every line you submit.

- **Disclosure is required:** if an AI tool wrote any part of the change, say so in the pull request description (the template has a line for it), and say which parts.
- Read, run and understand your change before you open the pull request. Pull requests with untested, unreviewed or unexplained generated code will be closed.
- The pasted test results must come from your own run.

## Project layout

| Path | What is there |
| --- | --- |
| `src/` | Core Python service: API (`src/services/api`), MCP server (`src/services/mcp`), workers (`src/workers`), agents and pipelines (`src/core`), storage and model clients (`src/lib`), adapters and interfaces (`src/adapters`), shared helpers (`src/utils`) |
| `plugins/` | Bundled plugins (`source_sync`, `intent_memory`) |
| `tests/` | pytest suite for the core service and plugins |
| `console/` | Web console (React, TypeScript, Vite) |
| `tui/` | `brainapi` installer and runtime CLI (TypeScript) |
| `mcp-stdio-http-bridge/` | Rust stdio-to-HTTP bridge for MCP clients |
| `deploy/` | Docker Compose profiles and environment templates |
| `docs/` | Self-host guide, API notes, architecture decision records (`docs/decisions`) |
| `evals/`, `benchmarks/` | Evaluation harnesses and benchmark helpers |

## Getting help

- Questions about a specific issue: comment on the issue.
- General questions and chat: the [Discord](https://discord.gg/VTngQTaeDf) linked from the README.
- Documentation lives at https://brainapi.lumen-labs.ai/docs/v2. Its source is in the separate documentation repository (https://github.com/Lumen-Labs/brainapi-docs), which has its own contributing guide.
