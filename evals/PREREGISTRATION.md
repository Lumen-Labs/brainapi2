# Eval pre-registration

This file freezes the use-case eval **before** any BrainAPI-side tuning against these numbers. Change the datasets, gold, metrics, or arm configs only by bumping `evals.SCHEMA_VERSION` and recording the delta here.

Schema: `1.3`

## Frozen eval set

| Use case | Public reporting default | Gold |
| --- | --- | --- |
| `versioned_rules` | yes | `datasets/versioned_rules/GOLD.md` |
| `policy_conflicts` | yes | `datasets/policy_conflicts/GOLD.md` (seeded, natural, and combined slices) |
| `expert_knowhow` | yes | `datasets/expert_knowhow/GOLD.md` |
| `decision_precedent` | **no** | `datasets/decision_precedent/GOLD.md` (provenance not established) |

Splits: `smoke` / `dev` / `test`. Hybrid hyper-parameters may be searched on **dev only**. Test is held out.

## Arms (systems)

| Arm | What it is |
| --- | --- |
| `hybrid+metadata` | Tuned BM25 + dense + fusion + rerank. Prefilters chunks by `valid_from`/`valid_to` (inclusive gold interval). Alias: `hybrid`, `hybrid_baseline`. |
| `hybrid_undated` | Same retriever **without** validity metadata and **without** an as-of prefilter. |
| `rawlog` | Agent over an immutable SQLite document log (FTS5 search + read-only SQL). Hatchery-style. Same answerer model and prompt budget. Step cap: `EVAL_RAWLOG_MAX_STEPS` (default 8). |
| `brainapi` | Product ingest + `POST /retrieve/context` with native `as_of`. |
| `brainapi_undated` | Same product path; validity metadata stripped at ingest so dates must be extracted from text. Still runs if extraction fails. Native `as_of` is still sent at query time (undated facts omitted when `as_of` is set). |

## Shared knobs (must match across arms)

- Answerer: `--answerer extractive` or `--answerer llm`
- Chat model: `EVAL_LLM_MODEL` (no default). Provider: `EVAL_LLM_PROVIDER` (set `bedrock` for an all-Bedrock run)
- Judge: same model as the answerer
- Prompt budget: `PROMPT_BUDGET` in `evals/config.py` (`max_passages=8`, `max_chars=6000`, `max_answer_tokens=256`, `temperature=0`)
- Seed: `EVAL_SEED` (default 0)

Embeddings are **not** a chat LLM. Select via `EVAL_EMBEDDING_PROVIDER` + `EVAL_EMBEDDING_MODEL` (Bedrock or local open models). Smoke forces hashed n-grams.

## Headline metrics (every arm, every use case)

- Accuracy, with Wilson 95% CI
- Strict accuracy (degraded rows counted wrong)
- Abstention rate
- p50 / p95 end-to-end latency
- Token counts and `$` / query when `EVAL_LLM_INPUT_USD_PER_1M` / `EVAL_LLM_OUTPUT_USD_PER_1M` are set
- Seed and `n`
- `as_of_mode` as recorded by the adapter

`policy_conflicts` also reports pair P/R/F1 on **seeded**, **natural**, and **combined** slices. Never combined-only.

## Win rule

No win is claimed unless Wilson 95% intervals on the **same scored items** do not overlap. Capability-pending BrainAPI cells are not losses. `include_history` is not a date filter.

## All-Bedrock real runs

Point every LLM step (answerer, judge, raw-log agent, any other chat call) at Bedrock through env only. Do not hard-code a model id. See `evals/README.md` and `evals/.env.example`.
