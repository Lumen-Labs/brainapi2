# MemDerive harness

Adapter for [MemDerive](https://arxiv.org/abs/2610.25373) (`DeriveMem` dataset + DerivEval companion). HTTP-only against BrainAPI (no `src/` imports). Official worlds are **downloaded at run time** from the original source; this tree does **not** vendor the release.

This package has been dry-run on a bundled mock world only. **No live DeriveMem scores are claimed.**

## License status

Checked before adding the adapter:

| Artifact | What we found | Link |
| --- | --- | --- |
| Dataset + code mirror | README License section: “Code is licensed under Apache-2.0. Synthetic world data is licensed under CC BY 4.0. Identify the dataset version and source revision when using the release.” | [anonymous.4open.science/r/DeriveMem-67C6](https://anonymous.4open.science/r/DeriveMem-67C6) |
| `LICENSE` on that mirror | Apache License, Version 2.0, January 2004 | [LICENSE](https://anonymous.4open.science/r/DeriveMem-67C6/LICENSE) |
| Paper | Reproducibility paragraph names the two anonymous mirrors. **No license statement** in the abstract or that paragraph. | [arXiv:2610.25373](https://arxiv.org/abs/2610.25373) |
| DerivEval companion | Linked from the paper as `https://anonymous.4open.science/r/DerivEval-6799`. Automated fetch of that URL returned 403 from this environment; we did not obtain a separate LICENSE file. | [DerivEval-6799](https://anonymous.4open.science/r/DerivEval-6799) |
| Mirror host | Anonymous GitHub used for double-blind review. Direct zip/API fetch is often blocked by a browser challenge. The README on the dataset mirror is the license grant we used. | [DeriveMem-67C6](https://anonymous.4open.science/r/DeriveMem-67C6) |

**Redistribution / derived results.** Apache-2.0 covers the code (reproduction and distribution of the Work and Derivative Works with the license notice). CC BY 4.0 covers the synthetic worlds (sharing and adaptation with attribution). Publishing numbers or write-ups that *use* the data is compatible with CC BY 4.0 if you name the dataset, source URL, version/revision, and the CC BY 4.0 license. This harness still does not copy the official worlds into git.

The bundled `mock_ops_w0` world is original fixture data for offline tests. It is **not** the DeriveMem release.

Print the same findings: `./memderive.sh license`

## Scoring (paper)

MemDerive answer and citation scoring is **deterministic** and does not use an LLM judge ([README](https://anonymous.4open.science/r/DeriveMem-67C6): “Answer and evidence scoring is deterministic and requires no LLM judge.”). Implemented here from §4.1 and §4.3 of the paper:

- **AnsAcc** — typed exact match of `y_q` for `answerable` / `justified-zero`; `unknown` label otherwise
- **AnsblAcc** — answerability label only
- **p_E / r_W / citation F1** — citations vs support and best witness
- **WitAcc** — AnsAcc and p_E ≥ 0.5 and r_W ≥ 0.5
- **Refresh explicit vs implicit** — Definition 4.3 (explicit: an arriving witness event asserts a fact that contains the new answer; otherwise implicit)
- **Preservation** — unchanged transitions that stay correct, conditioned on a correct previous answer
- Wilson 95% CIs on binary rates, strict accuracy (degraded retrieval = wrong), latency p50/p95, tokens, optional $/query

Optional LLM judging (`MEMDERIVE_ENABLE_LLM_JUDGE=1`) is an overlay only. The paper’s reported chat model for answering (and for judge prompts on other benches) is **not Bedrock**. Live runs in this harness use Bedrock for every LLM step instead.

## Arms (same answer model and prompt budget)

Pre-registered in `preregistered.json` (`k=15`, shared `prompt_budget`):

1. `bm25_event` — BM25 over events (`evals.baseline.bm25`)
2. `rawlog_agentic` — SQLite FTS5 + SQL over the event log (scripted tools offline; live runs can keep the same tools under the Bedrock answer model)
3. `hybrid` — BM25 + dense + rerank (`evals.baseline` fusion/rerank)
4. `brainapi` — `POST /ingest/` with `source_timestamp`, `POST /retrieve/context` with `as_of` when the question has a cutoff
5. `brainapi_rawlog` — union of BrainAPI context and the raw log under the same budget

## Configure an all-Bedrock live run

No model id is shipped. Set ids from your account. Do not commit secrets.

```bash
export MEMDERIVE_LLM_PROVIDER=bedrock
export AWS_REGION=<your-region>
# credentials via the usual AWS chain; do not put keys in git
export MEMDERIVE_ANSWER_MODEL=<bedrock-chat-model-id>

# Optional LLM judge overlay (not the paper’s MemDerive scorer):
# export MEMDERIVE_ENABLE_LLM_JUDGE=1
# export MEMDERIVE_JUDGE_MODEL=<bedrock-chat-model-id>

export MEMDERIVE_EMBEDDING_PROVIDER=bedrock
export MEMDERIVE_EMBEDDING_MODEL=<bedrock-embedding-model-id>
export MEMDERIVE_EMBEDDING_FAMILY=<titan-or-cohere-request-shape>

# Or local open embeddings instead of Bedrock embeddings:
# export MEMDERIVE_EMBEDDING_PROVIDER=local
# export MEMDERIVE_EMBEDDING_MODEL=<local-open-embedding-id>

# Optional OpenAI-compatible Bedrock proxy:
# export MEMDERIVE_LLM_BASE_URL=<endpoint>
# export MEMDERIVE_EMBEDDING_BASE_URL=<endpoint>
# export MEMDERIVE_EMBEDDING_PROVIDER=openai-compatible

export BRAINPAT_TOKEN=<pat>
export BRAINAPI_URL=http://localhost:8000
```

`evaluate` without `--dry-run` refuses any LLM provider other than `bedrock` and refuses a missing answer-model id.

Optional cost: `MEMDERIVE_INPUT_USD_PER_1M` and `MEMDERIVE_OUTPUT_USD_PER_1M`.

## Commands

```bash
cd benchmarks
./memderive.sh license
./memderive.sh preregistered
./memderive.sh dry-run
./memderive.sh download          # official worlds; may need a manual browser save if the mirror challenges
./memderive.sh evaluate --world tripops_w1
```

Dry-run writes `runs/memderive-dry-run/report.json` and `report.md` with an explicit disclaimer.
