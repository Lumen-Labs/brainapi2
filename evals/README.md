# Use-case evaluation harness

Compares **BrainAPI** (`POST /ingest/` + `POST /retrieve/context`) with a **well-tuned hybrid search baseline** (BM25 + dense vectors + RRF or weighted fusion + reranker), an **undated** hybrid copy, a **raw-log agentic** baseline, and a BrainAPI undated-corpus arm. Every arm shares the same answerer and the same prompt budget. Chat and embeddings are selected only from env/config (no hard-coded model ids for paid providers).

This suite is intentionally **not** flattering. Local/small-scale numbers are labeled as such. The report will not claim BrainAPI beats hybrid search unless Wilson 95% intervals on the same scored items do not overlap.

Academic memory/search leaderboards stay in [`benchmarks/`](../benchmarks/). This package does not import `src/`.

## Use cases

| Id | What it tests | BrainAPI on current main |
| --- | --- | --- |
| `versioned_rules` | As-of clause text and changelogs over dated regulation versions | Adapter always sends native `as_of` on `POST /retrieve/context` (product half-open filter; undated facts omitted when `as_of` is set) and records `as_of_mode`. |
| `policy_conflicts` | Precision/recall of contradicting statement pairs | Default path is **scan-then-list**: `POST /retrieve/conflicts/scan`, wait for the job, then `GET /retrieve/conflicts`. Results map to ingested statement/doc ids before scoring. Scan/list failures are recorded as **error** or **skipped**; they do not fall back to the `temporal_conflicts` sidecar. |
| `expert_knowhow` | Multi-hop procedural QA over runbooks | **Runnable on current main.** |
| `decision_precedent` | Optional: prior incident decisions | Same path as know-how. **Excluded from public reporting by default** (gold provenance not established). |

Each dataset has `smoke` / `dev` / `test` splits and a README covering provenance and licensing.

## Hybrid baseline (must be strong, not naive RAG)

Independent of the product search stack:

1. Chunk documents (size/overlap tuned on **dev** only).
2. Okapi BM25.
3. Dense vectors: **`BAAI/bge-large-en-v1.5` by default** (no API key; BGE-EN query instruction applied only to queries). OpenAI/Azure embeddings when `EVAL_EMBEDDING_PROVIDER=openai` and a key is set. **`sentence-transformers/all-MiniLM-L6-v2` is the cheaper documented option** (`EVAL_BASELINE_PROFILE=minilm`). **Hashed n-grams are CI-smoke only.**
4. Fuse with **RRF** or **min-max weighted** fusion (grid-searched on dev).
5. Rerank the fused head with **`BAAI/bge-reranker-v2-m3`** by default. MiniLM’s `cross-encoder/ms-marco-MiniLM-L-6-v2` is the cheaper option. Lexical rerank is smoke-only.
6. **As-of (`hybrid+metadata`):** filter chunks by `valid_from` / `valid_to` before retrieval (inclusive gold interval). The `hybrid_undated` arm strips those fields and does **not** prefilter.
7. **Conflicts:** retrieve near-duplicate statements from *other* docs, score numeric/negation clashes, down-rank plan-scoped or sunset articles. Threshold can be tuned on dev. Reports split **seeded**, **natural**, and **combined** pair slices.

Naive RAG (no date filter, no rerank, no fusion) is **not** the metadata baseline. It is close to `hybrid_undated` plus weaker retrieval, which is why that arm exists as an explicit comparison.

## Arms

| Arm | CLI names | Notes |
| --- | --- | --- |
| `hybrid+metadata` | `hybrid`, `hybrid_baseline` | Date-aware hybrid. Default `--systems hybrid`. |
| `hybrid_undated` | `hybrid_undated` | Same index without validity metadata or as-of prefilter. |
| `rawlog` | `rawlog`, `agentic-search` | Immutable SQLite FTS5 log + read-only SQL. LLM mode uses tools (`describe` / `search` / `query`) up to `EVAL_RAWLOG_MAX_STEPS`. Extractive smoke uses an FTS5 shortcut (no LLM). |
| `brainapi` | `brainapi` | Native `as_of` on retrieve. |
| `brainapi_undated` | `brainapi_undated` | Validity metadata omitted at ingest; `as_of` still sent at query. |

Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md).

Install the strong stack with `pip install -r evals/requirements-strong.txt`. Reports set `baseline_tier` to `strong` or `smoke_hash`, and `baseline_profile` to `sota` (BGE) or `minilm`. Do not quote `smoke_hash` numbers as the well-tuned bar.

Tune grid for MiniLM (`EVAL_BASELINE_PROFILE=minilm`): chunk size `{500,800}`, overlap `{80,120}`, fusion `{rrf,weighted}`, `rrf_k` `{10,60}`, dense weight `{0.35,0.65}`, retrieve_k `{20,40}`, rerank depth `{8,16}` (96 trials after dropping unused RRF dense weights). The default BGE SOTA profile uses a smaller grid (chunk `{500,800}`, fusion `{rrf,weighted}`, dense weight `{0.35,0.65}`, retrieve_k `{20,40}`, rerank depth `16`; 12 trials after the same RRF skip) because `bge-reranker-v2-m3` is too expensive for 96 cells on CPU. Both grids are searched on **dev only**. Smoke uses a tiny grid and hashed embeddings. Trials are written into `report.json`.

## Shared answerer / prompt budget

| Knob | Value |
| --- | --- |
| max passages | 8 |
| max context chars | 6000 |
| max answer tokens | 256 |
| temperature | 0 |
| system prompt | `evals/prompts.py` `ANSWER_SYSTEM` (hashed into the report) |

`--answerer extractive` (CI / local smoke) uses span/must-include extraction from retrieved chunks — no LLM. `--answerer llm` and `--judge` use `EVAL_LLM_MODEL` (and optional `EVAL_LLM_PROVIDER` / `EVAL_LLM_BASE_URL`) for every arm, including the raw-log agent, and the judge. There is no default chat model. Embeddings and the cross-encoder reranker are not chat LLMs.

### All-Bedrock real run

Real published runs should use only Bedrock for every chat step (answerer, judge, raw-log agent). No other paid provider is required. Set env only; do not put model ids in code:

```bash
EVAL_LLM_PROVIDER=bedrock
EVAL_LLM_MODEL=          # your Bedrock model id
EVAL_AWS_REGION=         # your region
# Credentials: EVAL_LLM_API_KEY or AWS_BEARER_TOKEN_BEDROCK or the default AWS chain
# Optional OpenAI-compatible runtime:
# EVAL_LLM_BASE_URL=https://bedrock-runtime.<region>.amazonaws.com/openai/v1

# Embeddings: Bedrock or local open models (existing BGE profile is the local default)
EVAL_EMBEDDING_PROVIDER=bedrock   # or sentence-transformers
EVAL_EMBEDDING_MODEL=             # required when provider is bedrock; no default id
```

`./evals.sh smoke` stays hash+lexical and does not need Bedrock.

Scoring: exact match where the gold is short; otherwise `must_include` phrases. Optional LLM judge (`--judge`) with a fixed rubric. Cohen's kappa vs the hand-labeled sample in `datasets/judge_agreement.jsonl` is always reported against exact-match, and against the LLM judge when `--judge` is on.

## Setup

```bash
cd evals
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt          # CI / smoke (no models)
.venv/bin/pip install -r requirements-strong.txt   # test/dev hybrid (BGE SOTA; MiniLM via EVAL_BASELINE_PROFILE=minilm)
cp .env.example .env
# edit .env — never commit it
./evals.sh selftest
./evals.sh smoke
```

`./evals.sh smoke` runs the tiny `smoke` split of every use case with **hashed embeddings + lexical rerank** (no model download, no secrets). If `BRAINPAT_TOKEN` (or `EVAL_API_KEY`) is unset, the BrainAPI arm is skipped and the report stays `local/small-scale`. Smoke ingest uses **skip-enrichment** only. Staging/real BrainAPI comparisons run **graph enrichment by default**. If `EVAL_EXPECTED_BRAINAPI_MODEL` is set, preflight checks that the target reports that chat model; otherwise the BrainAPI LLM is not verified.

Test splits are ≥150 scored items for versioned rules, policy conflicts, and expert know-how. Gold production is documented in each dataset `GOLD.md`. Regenerate from public sources with `PYTHONPATH=. python3 -m evals.datasets.build_public_corpora`.

## Commands

```bash
./evals.sh list-datasets
./evals.sh selftest
./evals.sh smoke                         # local/small-scale, all arms (+ BrainAPI if token present)
./evals.sh evaluate --use-case expert_knowhow --split test --systems hybrid --run ek-local
./evals.sh evaluate --use-case versioned_rules,policy_conflicts,expert_knowhow \
    --split test --systems hybrid+metadata,hybrid_undated,rawlog,brainapi,brainapi_undated \
    --answerer llm --run staging-full
./evals.sh report --run local-smoke
./evals.sh download-far                  # public-domain FAR HTML; does not invent gold labels
```

From repo root:

```bash
PYTHONPATH=. python3 -m evals smoke
PYTHONPATH=. python3 -m pytest -q evals/tests
```

## Environment variables

Do **not** hardcode or commit secrets. Staging keys are expected to already exist in the operator environment.

| Variable | Required | Purpose |
| --- | --- | --- |
| `BRAINAPI_URL` / `EVAL_BRAINAPI_URL` | for BrainAPI arm | Default `http://localhost:8000` (docker stack). Point at staging for real runs. |
| `BRAINPAT_TOKEN` / `EVAL_API_KEY` | for BrainAPI arm | PAT. Server also needs `BRAIN_CREATION_ALLOWED=true` so `evaluc*` brains can be created. |
| `EVAL_LLM_API_KEY` | for `--answerer llm` / `--judge` | Chat API key. Bedrock also accepts `AWS_BEARER_TOKEN_BEDROCK` or the default AWS chain. `ANTHROPIC_API_KEY` is a non-Bedrock fallback. `OPENAI_API_KEY` is used for embeddings unless `EVAL_EMBEDDING_API_KEY` is set. |
| `EVAL_LLM_MODEL` | for `--answerer llm` / `--judge` | Shared chat model id. Empty by default. Recorded as `llm_model` in `report.json`. |
| `EVAL_LLM_PROVIDER` | optional | Provider label (`bedrock` for an all-Bedrock run). Recorded in the report. |
| `EVAL_LLM_BASE_URL` | optional | OpenAI-compatible chat base URL. Empty by default. Bedrock fills `https://bedrock-runtime.<region>.amazonaws.com/openai/v1` when provider is `bedrock` and this is unset. |
| `EVAL_AWS_REGION` | for Bedrock without a base URL | Also reads `AWS_REGION` / `AWS_DEFAULT_REGION`. |
| `EVAL_RAWLOG_MAX_STEPS` | optional | Raw-log agent step cap (default 8). |
| `EVAL_SEED` | optional | Recorded in the report (default 0). |
| `EVAL_LLM_INPUT_USD_PER_1M` / `EVAL_LLM_OUTPUT_USD_PER_1M` | optional | Enables `$`/query in reports. |
| `EVAL_EXPECTED_BRAINAPI_MODEL` | optional | If set, BrainAPI preflight fails unless health/config report that chat model. |
| `EVAL_EMBEDDING_PROVIDER` | optional | Default `sentence-transformers` (local open models). `bedrock` (model id from `EVAL_EMBEDDING_MODEL`, no default), `openai`/`azure` with a key, or `hash` for CI smoke. |
| `EVAL_BASELINE_PROFILE` | optional | Default `sota` (`BAAI/bge-large-en-v1.5` + `BAAI/bge-reranker-v2-m3`). `minilm` selects the cheaper MiniLM pair. |
| `EVAL_EMBEDDING_API_KEY` / `EVAL_EMBEDDING_BASE_URL` / `EVAL_EMBEDDING_MODEL` | optional | OpenAI embeddings, or override the dense model name. |
| `EVAL_RERANKER` / `EVAL_CROSS_ENCODER_MODEL` | optional | Default `cross-encoder` (`BAAI/bge-reranker-v2-m3`). `lexical` is smoke-only. |
| `EVAL_AS_OF_FIELD` | optional | Name of the native as-of body field if it is not `as_of`. Native `as_of` is always sent for point-in-time questions. |
| `EVAL_CONFLICT_PATH` | optional | GET list path. Default `/retrieve/conflicts`. Never POSTed. |
| `EVAL_CONFLICT_SCAN_PATH` | optional | POST scan path. Default `/retrieve/conflicts/scan`. Conflict evals scan, wait, then list. Failures are error/skipped, not a silent sidecar fallback. Sidecar-only mode needs both `EVAL_CONFLICT_SCAN_PATH=off` and `EVAL_CONFLICT_PATH=off`; turning off only the scan path still uses scan-then-list because the list path default remains. |
| `EVAL_CONFLICT_PLUGIN` | optional | Default `temporal_conflicts` (sidecar on `/retrieve/context`) when scan-then-list is disabled. Results are mapped to ingested statement/doc ids before pair F1 is scored. |
| `EVAL_RUNS_DIR` / `EVAL_SCALE` / `EVAL_BRAIN_PREFIX` | optional | Defaults: `evals/runs`, `local/small-scale`, `evaluc`. |

The harness **never** writes locomo/beam/searchbench/demorecsys brains.

## Outputs

Each run directory (`evals/runs/<run_id>/`):

- `report.json` — machine-readable results (schema_version, `llm_model`, scale, env redacted, per-system metrics, tuning trials, capabilities). `llm_model` is whatever `EVAL_LLM_MODEL` was.
- `report.md` — human report with the no-claim policy, Wilson intervals, p50/p95, ingest time, tokens/calls.
- `answers.jsonl` — per-question predictions.
- `<use_case>.jsonl` — same, split by use case.

Metrics: accuracy (or conflict-pair P/R/F1), Wilson 95% CI, p50/p95 end-to-end and retrieve latency, ingest time, token and HTTP/LLM call counts.

## Local vs staging

Anything produced without staging URL + LLM keys is labeled **`scale: local/small-scale`** unless you set `EVAL_SCALE`. Do not paste smoke-hash numbers into external claims. The well-tuned hybrid bar is `baseline_tier: strong` with `baseline_profile: sota` (BGE-large embeddings + BGE reranker-v2-m3, tuned on dev). MiniLM is a cheaper documented option, not the external bar. The CI job only installs `evals/requirements.txt` and runs unit tests plus a hybrid-only **smoke** split (no docker, no secrets, no model download).

## Product constraints honoured

- No product behavior or feature-flag default changes.
- No deployment or CI credential changes.
- Native `as_of` is always sent; conflict scan/list is still probed. Missing conflict APIs stay capability-pending. Hybrid+metadata still produces numbers.

### Local effective-date reader smoke

On a **disposable** PostgreSQL database with pgvector and Redis on loopback,
with the normal engine and eval Python dependencies installed, run:

```bash
export POSTGRES_HOST=127.0.0.1 POSTGRES_PORT=<disposable PostgreSQL port>
export POSTGRES_USERNAME=<disposable PG user> POSTGRES_PASSWORD=<disposable PG password>
export POSTGRES_DATABASE=postgres POSTGRES_SYSTEM_DATABASE=postgres POSTGRES_MAINTENANCE_DATABASE=postgres
export REDIS_HOST=127.0.0.1 REDIS_PORT=<disposable Redis port>
export INGEST_PUBLICATION_LOCK_DIR=<writable local test directory>
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 AWS_EC2_METADATA_DISABLED=true
python -m evals.local_effective_dates_smoke 0
python -m evals.local_effective_dates_smoke 1
```

This runs the actual `brainapi_undated` adapter on the 13 frozen
`ci_smoke` versioned-rules documents and two smoke questions via the product
API and an isolated worker. It uses deterministic hash embeddings and
skip-enrichment, then exercises grounded date boundaries through the API on
additional synthetic cases. It cannot measure production model quality,
graph recall on real sources, or historical coverage of documents that do
not state dates in their text.


The smoke also probes date/source-timestamp mismatches and same-source
revisions whose publication order differs from effective order (with a late
older revision and replay). To compare to the pre-follow-up engine, run
the candidate's script as a path from the previous checkout, with
`PYTHONPATH` set to that previous checkout and arguments
`1 --legacy-precedence`. The inputs and timestamps are identical; only the
expected output changes.
