# Implementation Plan: BrainAPI R&D after the 23 Oct 2026 brief

## Overview

BrainAPI's objective is **better data-store and ingest quality**, **more precise retrieval of specific facts that are not sitting in the surrounding passage**, and **lower ingest LLM cost at the same time**. Conversation-history RAG is a different use case: it is good when the answer is local to nearby dialogue. That is not the product score, and it is not a reason to retire the graph.

This plan filters the 23 Oct 2026 literature dump against that objective. Papers were verified on arXiv 2026-10-23. Vendor multiples that cannot be reconstructed stay unlabeled as evidence.

## Product filter (maintainer)

| Use case | What wins | BrainAPI claim? |
| --- | --- | --- |
| Answer lives in nearby conversation (`local_context`) | Dense/BM25 RAG over raw units | No — expected RAG territory |
| Specific entity/event/time/list not tight to the local passage (`specific_non_local`) | Event-centric graph + passages | Yes — this is the product |
| Coding agent learns from past trajectories (FrontierMemory) | Dream/skills harness | Later substrate, not the 30-day ingest/precision OKR |

Measurement: `PYTHONPATH=benchmarks poetry run python -m locomo slice-report`. Session-level `graph_only` is a coarse proxy (a whole session blob can hide a needle). The product signal is **`needle_graph_only` on `specific_non_local`**: gold answer tokens in graph facts, not in retrieved passages. `needle_passage_only` on that slice is construction or retrieve loss. Overall LoCoMo / Raw-RAG leaderboards are regression controls.

## Architecture Decisions

- Keep the two-tier retrieve rule in `00-scope-and-constraints.md`: `/retrieve/context` stays sub-second with **no query-time LLM loop**.
- Adopt a paper only if it moves ingest quality, non-local precision, or ingest cost. Reject "beat naive RAG on LoCoMo" as an OKR.
- LoCoMo conv-26 is a **split regression**: local vs specific. FILTERED lists sit on the specific side.
- FrontierMemory is deferred (different use case, n=15 underpowered).
- CONCEPT merge stays off. Lightweight stays non-default. Published eval brains (`kimilocf9a`/`kimilocf9c`, BEAM) are not mutated.
- Existing ingest agents stay in force: **brainapi-architect-cost**, **brainapi-ingest-benchmarker**, **brainapi-ingest-granularity**, **brainapi-locomo-quality**.

## Scientific critique of the brief

**Summary.** The brief is a useful 30-day steering memo. Its strongest move is to stop treating LoCoMo 93.1 as the product goal. Several quantitative claims in it are over-compressed relative to the papers they cite.

**Strengths**

- Correct **indirectness** diagnosis: LoCoMo/LongMemEval quiz personal facts; FrontierMemory asks whether memory from prior trajectories changes downstream task pass rate. That is a different construct.
- Correct insistence on a **naive RAG baseline**. 2610.30755 and 2610.24671 both show explicit memory often fails to beat raw-history retrieval when the comparison is controlled.
- QGMem (2610.11920) is event-indexed memory plus a **query-time local graph**. That is closer to BrainAPI's existing EVENT-hub design than to Mem0-style mutation, so it is a retrieval idea, not a reason to rebuild ingest.
- Security papers (2610.29869, 2610.19549) belong in hygiene, not in quality leaderboards.

**Critical issues (threaten conclusions if quoted as-is)**

1. **Naive RAG "outperforms 12 systems"** — 2610.30755 reports Raw-RAG first in **6 of 7** benchmark–model settings by **0.13–5.53 points**, with the mechanism "higher evidence coverage can offset lower utilization." That is not a large, consistent effect, and it is confined to conversation-memory benches. Using it to retire GraphRAG is an overgeneralization (indirectness + effect-size inflation).
2. **MemoryTax as a bitter lesson** — 2610.29823 is **one LoCoMo conversation, one run per cell**. The authors say so. Pi + Opus 5.5 at 99% is partly **photo captions** the full-context reader never saw. This is GRADE-very-low for any general claim that designed memory is obsolete.
3. **Databricks ~3× pass rate** — the brief gives no n, baseline definition, attempt count, or whether the 2-hour index is in the cost. Until **brainapi-competitor-intel** reconstructs the protocol, the multiple is **unusable**. Possible selection and confounding (stronger harness vs memory contents).
4. **FrontierMemory n=15, one attempt, binary full-pass** — Letta repaired broken source verifiers (53% of kept tasks). That is good internal validity work. It does not create power. A 73.3% vs 66.7% rank (Opus vs Kimi on Letta's harness) is not a BrainAPI result and is not a significant product win.

**Important issues (change interpretation, not fatal to the 30-day plan)**

- QGMem's "local graph token into the LLM" is **incompatible with ADR-006** on `/retrieve/context`. Adapt as MCP/deep navigation, not as a context-API loop.
- MemDev-Bench (2610.27524): memory helps localization **and** causes failures when history is irrelevant. A FrontierMemory run that only reports mean pass rate will hide this.
- MemDerive (2610.25373): derived-state with Datalog gold is a **diagnostic**, not a replacement leaderboard. High value for temporal/multi-hop failure attribution.
- Recsys papers (MATE 2610.06050, MARI 2610.11501) are adjacent to `/retrieve/recommend`, not to the naive-RAG rebuttal. Do not load them into the conversation-QA gate.
- LoCoMo 93.1 as a remaining "priority action" in older docs (`12`, `13`) is now **misaligned**. Keep it as a non-regression ceiling, not a 30-day OKR.

**Minor issues**

- Cache Engineering (2610.28577) operates on **KV cache `drop`/`repos`**, not on BrainAPI's HTTP retrieve. Investigate on agent/MCP traces; do not pretend it is a `/retrieve/context` knob.
- Compaction Laundering is a cursor-compaction attack class. Relevant if BrainAPI ever summarizes memories into a prompt prefix; not an ingest-merge argument.

**Recommendations**

- Score every retrieve eval with `slice-report`. Do not average local_context with specific_non_local.
- If `specific_non_local` is `passage_only`, fix construction or retrieve — do not add another writer LLM.
- Quote papers with n, runs, and effect size. Refuse vendor multiples without a protocol.
- Keep Architect/EVENT-hub ingest cuts; they already serve quality + cost.

**Overall assessment.** Evidence for "retire designed memory because naive RAG wins conversation QA" is **low** and **the wrong use case**. Evidence for "measure non-local specific-fact precision separately, keep EVENT hubs, do not persist bad abstractions, keep cutting Architect tokens" is **high** and matches the product objective.

## Filter: last-30-days findings vs the objective

Verdicts are `adopt` / `adapt` / `reject-for-this-OKR` / `already-landed`. They are not scientific validations of the papers.

| Finding | Quality of store/ingest | Non-local precision | Ingest cost | Verdict |
| --- | --- | --- | --- | --- |
| Raw-RAG wins LoCoMo/LongMemEval (2610.30755) | Indirect: construction loss diagnostic only | Wrong use case (local convo) | — | **reject-for-this-OKR** as product score; **adapt** as negative control on `local_context` |
| Explicit vs raw-history (2610.24671) | Construction vs retrieval split | Yes, if scored on specific slice | Warns against expensive writers that drop evidence | **adopt** diagnostic |
| MemoryTax (2610.29823) | — | Wrong bench (n=1 LoCoMo) | Method: cost next to accuracy | **adapt** ledger method; **reject** bitter-lesson quote |
| QGMem (2610.11920) | Event-indexed units (already our model) | Query-aware event graph | Query-time, not ingest | **adapt** EVENT-focus retrieve; no LLM graph-token on context API |
| Anti-Persistence (2610.27406) | Do not write Janitor opinions as facts | Stops error reproduction at retrieve | Can skip Janitor LLM | **adopt** (verify; Janitor already exception-only) |
| GraphRAG-LTM (2610.19549) | Do not delete EVENT/bridge triplets | Multi-hop evidence path | Cheap prune is a precision loss | **adopt** as hygiene invariant |
| MemDerive (2610.25373) | Derived-state gold | Specific facts not in one record | Eval only | **adapt** as a tiny diagnostic set later |
| FrontierMemory 1.0 | — | Different use case (learn from trajectories) | Dream cost is not ingest | **reject-for-this-OKR**; substrate later |
| MemDev-Bench (2610.27524) | Irrelevant history poisons | Code-agent localization | — | **reject-for-this-OKR** |
| Databricks ~3× / Membase | Unknown protocol | SWE-style, not fact precision | 2h index not our ingest | **reject** until protocol reconstructed; do not quote |
| Cohere/Nemotron/Gemma plugins | — | Ranking of specific hits on **search** | Index/query, not ingest LLM | **defer**; not ingest cost |
| Cache Engineering (2610.28577) | — | KV cache, not HTTP retrieve | — | **reject-for-this-OKR** |
| Compaction Laundering (2610.29869) | Provenance | — | — | **defer** |
| MATE / MARI recsys | — | Recommend surface | — | **defer** |
| Bemula unlearning | — | — | — | **out of scope** |
| Architect prompt/EVENT cuts (already in-repo) | EVENT hubs, type-named=0 | Graph EvR non-drop | `architect_input_tokens` down | **already-landed**; keep |

Interesting enough to change R&D now: the **slice diagnostic**, **construction-vs-retrieval on the specific slice**, **EVENT-hub / no-bad-abstraction ingest**, **QGMem-style query-aware event focus (no extra ingest tokens)**.

## Scientific brainstorming (proposals, not findings)

**Session.** Focal question was originally "worth its tax vs raw-history RAG." **Maintainer decision (2026-10-23):** that is the wrong question. RAG is good for convo history; BrainAPI is for precise retrieval of specific information not tight to surrounding context. Re-scoped question: *which last-30-days findings move ingest quality, non-local precision, or ingest cost?* Purpose: plan, not validate. Decision owner: maintainer. Origin of ideas: `AI-assisted`, then `post-check` after arXiv lookup and the maintainer correction.

**In scope:** eval harnesses, write-time hygiene, search/MCP plugins, retrieve ledgers. **Out of scope:** CONCEPT merge, lightweight-as-default, OCR, product retrieve LLM, mutating published brains, clinical/dual-use work (none implicated).

### Independent ideas

| ID | Statement | Type | Assumptions | Disconfirming observation |
| --- | --- | --- | --- | --- |
| I1 | A matched-budget Raw-RAG arm on the same LoCoMo slice will beat BrainAPI on passage EvR if construction dropped gold evidence. | idea | Same reader, same token cap, raw units indexed. | BrainAPI EvR ≥ Raw-RAG on the slice. |
| I2 | FrontierMemory gold-memory smoke (2 tasks) will fail on BrainAPI retrieve before any dream run, exposing surface mismatch not memory quality. | idea | Gold memory can be attached as skills/facts. | Both tasks pass with gold memory. |
| I3 | Janitor should not persist inferred rules (Anti-Persistence, 2610.27406); only trajectories and source-grounded nodes. | idea | Janitor outputs are currently skippable. | Temporal EvR drops when abstractions are withheld. |
| I4 | A retrieve-time MemoryTax ledger will show `/retrieve/context` cheaper than full-history for the reader even if ingest was expensive. | idea | Reader tokens dominate product cost. | Context payload ≥ full session text. |
| I5 | Cohere/Nemotron rerank belongs on `/retrieve/search` only; shipping it on context API violates ADR-006 and will not be the naive-RAG rebuttal. | idea | Plugin hook already exists. | Search nDCG up, LoCoMo EvR unchanged (non-regression). |
| I6 | MemDerive-style Datalog gold on a tiny derived-state set diagnoses multi-hop better than another LoCoMo judge pass. | idea | We can author ≤20 symbolic items. | Failures remain unattributed after DAG probes. |
| I7 | Provenance hashes on compacted facts close the compaction-laundering class for BrainAPI-produced prefixes. | idea | Compaction happens in agents, not yet in retrieve. | No BrainAPI-produced prefix is ever compacted. |
| I8 | Stop treating LoCoMo 93.1 as a 30-day OKR. | idea | Product goal is substrate + multi-hop. | A customer eval is still LoCoMo-only (then keep as contract test). |
| I9 | Reconstruct MemCurrent protocol before quoting 3×. | idea | Public blog is incomplete. | Protocol fields all recovered from public text. |
| I10 | QGMem query-time local graph as an **MCP** tool, not context API. | idea | Deep navigation may use extra LLM. | MCP latency makes it unused. |

**Post-check (literature).** I1 support-located (2610.30755, 2610.24671). I3 support-located (2610.27406). I4 method-located, claim not validated (2610.29823 n=1). I6 support-located as diagnostic (2610.25373). I7 adjacent (2610.29869). I2/I8/I9/I10 not-checked beyond the brief and Letta blog. Recsys IDs 2610.06050 / 2610.11501 were screened and **not** clustered into the 30-day conversation gate.

**Criteria (defined before any ranking; scores are decision aids, not a winner).** Information gain; relevance to product goal; feasibility under ADR-006; reversibility; statistical validity of the eval; security/provenance. Human judgment and ethics/feasibility gates remain controlling. **No automatic selection.**

**Adversarial notes.** I1 can be gamed by giving Raw-RAG a larger budget or a stronger reader — match both. I2 can fail because FrontierMemory files are unavailable; that is an access problem, not a BrainAPI quality result. I3 can look like a quality drop if current answers depend on ungrounded Janitor text. I5 can be used to smuggle LLM rerank onto context API — forbid it.

**Gate outcomes.** No human-subjects/biosafety issues. Dual-use: none. Do not upload unpublished BrainAPI eval dumps to external AI APIs.

**Decision log.** Maintainer rejected I1-as-OKR (naive RAG vs LoCoMo as the 30-day score). Adopted the use-case split (I8-class). Next action: **slice diagnostic + keep EVENT-preserving ingest cuts**. FrontierMemory (I2) is not the next action.

## Paper lookup

## Retrieval Summary

- Query: verify every arXiv ID in the 23 Oct 2026 BrainAPI R&D brief, plus MemDerive / MemDev-Bench / DyadMem / Bemula / GraphRAG-LTM / CognitiveCanvas listed alongside.
- Scope: targeted lookup by `id_list` (not keyword search).
- Databases queried: arXiv API (`export.arxiv.org/api/query`) parsed with `paper-lookup/scripts/arxiv_atom.py`. FrontierMemory via https://www.frontiermemory.com/blog/v1/ (WebFetch).
- Access date: 2026-10-23.
- Count reconciliation: 16/16 requested IDs returned; no `Error` feed titles; `total_results=16`.

## Results

| arXiv | Title (as indexed) | Why it is in this plan |
| --- | --- | --- |
| [2610.30755](https://arxiv.org/abs/2610.30755) | Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought | Mandatory Raw-RAG control. 6/7 settings, +0.13–5.53. |
| [2610.24671](https://arxiv.org/abs/2610.24671) | Do Conversational Agents Need Explicit Memory? A Controlled Comparison with Raw-History Retrieval | Construction vs retrieval loss split; LongMemEval-S + BEAM-100K. |
| [2610.29823](https://arxiv.org/abs/2610.29823) | MemoryTax: The Bitter Lesson of Agent Memory | Cost-next-to-accuracy method; n=1 LoCoMo conv, 1 run/cell. |
| [2610.11920](https://arxiv.org/abs/2610.11920) | Event-Centric Memory with Query-Aware Graph Augmentation (QGMem) | Query-time local graph; align with EVENT hubs, not ingest rewrite. |
| [2610.27406](https://arxiv.org/abs/2610.27406) | More Memory, Worse Agents: Error Reproduction and Anti-Persistence | Do not persist Janitor abstractions. |
| [2610.27524](https://arxiv.org/abs/2610.27524) | MemDev-Bench: Does Memory Help Code Agents? | Memory helps edits and causes irrelevant-history failures. |
| [2610.25373](https://arxiv.org/abs/2610.25373) | MemDerive: A Diagnostic Benchmark for Agent Memory over Evolving Data | Derived-state DAG probes. |
| [2610.03020](https://arxiv.org/abs/2610.03020) | DyadMem: A Long-Term Memory Benchmark of How Agents Work with Users | Gold-Memory vs Full-Pipeline gap. |
| [2610.18052](https://arxiv.org/abs/2610.18052) | Can Agents Forget When Asked? (Bemula) | Unlearning; no system >1.5% end-to-end. Out of 30-day scope. |
| [2610.14224](https://arxiv.org/abs/2610.14224) | Harness²: Recursive Agent Harnessing for an Open World | Harness recursion, not graph ingest. |
| [2610.29869](https://arxiv.org/abs/2610.29869) | Compaction Laundering | Provenance on compacted prefixes. |
| [2610.28577](https://arxiv.org/abs/2610.28577) | Cache Engineering for Agents | KV `drop`/`repos`; MCP/agent traces only. |
| [2610.19549](https://arxiv.org/abs/2610.19549) | GraphRAG-LTM | Bridge-triplet deletion threat; keep EVENT hubs. |
| [2610.23559](https://arxiv.org/abs/2610.23559) | Interactive GraphRAG Workspace (CognitiveCanvas) | Audit/steer UI; not ingest. |
| [2610.11501](https://arxiv.org/abs/2610.11501) | Beyond Sequences: Distilling Structured Decision Memory (MARI) | Recsys; defer to recommend workstream. |
| [2610.06050](https://arxiv.org/abs/2610.06050) | MATE: Adaptive Long- and Short-Term User Memory for LLM-Based Recommendation | Recsys; defer. |

FrontierMemory 1.0 is a **blog benchmark**, not an arXiv paper: Letta Research, Oct 2026, 15 tasks, gold memory + 219/665 relevant trajectories, full-pass binary, one attempt.

## Provenance

- Endpoint: `GET https://export.arxiv.org/api/query` with `id_list` of the 16 IDs above, `max_results=20`.
- Parser: `arxiv_atom.py` (rejects HTTP-200 error feeds).
- Identifier conversions: none (native arXiv IDs).
- Warnings: abstracts are untrusted third-party text. MemoryTax and Naive-RAG PDFs were not fully read; claims above are from abstracts + (for MemoryTax) the abstract's own n=1 caveat. Databricks MemCurrent was **not** retrieved from a primary paper in this lookup.

## Task List

### Phase 1: Non-local precision slice (the actual product measurement)

## Task 1: Classify local_context vs specific_non_local

**Description:** Add a deterministic slice so RAG-friendly one-session single-hop is not averaged with multi-hop/temporal/multi-session questions.

**Acceptance criteria:**
- [x] `benchmarks/locomo/slices.py` labels `local_context` vs `specific_non_local`.
- [x] Multi-session cat-4 counts as specific.
- [x] `locomo selftest-metrics` covers the labels.

**Verification:**
- [ ] `PYTHONPATH=benchmarks poetry run python -m locomo selftest-metrics`

**Dependencies:** None

**Files likely touched:** `benchmarks/locomo/slices.py`, `benchmarks/locomo/metrics.py`

**Estimated scope:** S

## Task 2: Channel attribution (graph_only vs passage_only)

**Description:** On each row, record whether graph recovered gold sessions that passages missed (`graph_only` = product signal) or the reverse (`passage_only` = construction/retrieve loss on the graph).

**Acceptance criteria:**
- [x] `channel_attribution` plus `slice-report` CLI.
- [ ] Ledger written from an existing full conv-26 run and from s7 EvR.

**Verification:**
- [ ] `PYTHONPATH=benchmarks poetry run python -m locomo slice-report --run locomo-compose-sota-conv26-v4d --out benchmarks/runs/retrieval-slice-ledger.json`

**Dependencies:** Task 1

**Files likely touched:** `benchmarks/locomo/cli.py`, `benchmarks/runs/retrieval-slice-ledger.json`

**Estimated scope:** S

## Task 3: Raw-RAG only as a local_context negative control

**Description:** Optional later harness arm. Expected to match BrainAPI on `local_context`. Must not be cited as a product win. On `specific_non_local`, `graph_only` is the readout.

**Acceptance criteria:**
- [ ] If run, ledger splits slices. No overall LoCoMo quote.
- [ ] Product `/retrieve/context` unchanged.

**Verification:**
- [ ] Human review of any ledger summary.

**Dependencies:** Task 2

**Files likely touched:** `benchmarks/locomo/` (later)

**Estimated scope:** S

### Checkpoint: Slice diagnostic

- [ ] selftest-metrics passes
- [ ] Ledger exists; `specific_non_local` attribution is the headline
- [ ] Do **not** proceed to FrontierMemory as the next ingest/precision step

### Phase 2: FrontierMemory (deferred — different use case)

## Task 4: Gold-memory solvability smoke (2 tasks)

**Description:** Attach published gold memory; run 2 FrontierMemory tasks against BrainAPI-backed skills/facts. If access is blocked, stop and record the blocker.

**Acceptance criteria:**
- [ ] Pass/fail per task with verifier output stored.
- [ ] Failure classified: verifier / retrieve surface / missing gold attach — not "memory quality."

**Verification:**
- [ ] `benchmarks/runs/frontiermemory-gold-smoke.json`

**Dependencies:** Explicit maintainer ask only. Not on the ingest/precision critical path.

**Files likely touched:** `benchmarks/` (new harness wrapper)

**Estimated scope:** M

## Task 5: Dream-from-trajectories wrapper

**Description:** Offline memory generation from the 219 relevant trajectories into BrainAPI, then one attempt per smoked task without gold memory.

**Acceptance criteria:**
- [ ] Memory artifacts are imperative skills/facts, not file-size overfits.
- [ ] Task agent/harness id recorded separately from BrainAPI.

**Verification:**
- [ ] Ledger rows include memory-model, task-model, cost, full-pass bit.

**Dependencies:** Task 4

**Files likely touched:** `benchmarks/`

**Estimated scope:** M

## Task 6: n=15 one-shot ledger (only after smoke)

**Description:** Full FrontierMemory 1.0 pass. Wilson intervals. No rank claim vs Letta's Opus 73.3%.

**Acceptance criteria:**
- [ ] 15/15 tasks attempted or explicitly skipped with reason.
- [ ] Irrelevant-history failure note captured (MemDev-Bench lesson).

**Verification:**
- [ ] `benchmarks/runs/frontiermemory-v1.json`

**Dependencies:** Task 5

**Files likely touched:** `benchmarks/runs/`

**Estimated scope:** M (runtime, not files)

### Checkpoint: FrontierMemory

- [ ] Gold-memory smoke passed or access blocker documented.
- [ ] No LoCoMo 93 quoted as the headline.

### Phase 3: Hygiene (pruning / conflict / provenance)

## Task 7: Anti-persistence for Janitor abstractions

**Description:** Ensure Janitor inferred rules are not written as ENTITY/CONCEPT/EVENT facts. Trajectories and source-grounded nodes stay.

**Acceptance criteria:**
- [ ] Test: Janitor opinion-only output does not create a graph node.
- [ ] EVENT hubs still present on a one-session ingest.
- [ ] `INGEST_CONCEPT_SOFT_MERGE` remains false.

**Verification:**
- [ ] `poetry run pytest tests/test_janitor_hops.py tests/test_node_policy.py -q`

**Dependencies:** None (can parallelize with Phase 1)

**Files likely touched:** `src/core/agents/janitor_agent.py`, `src/core/saving/node_policy.py`, `tests/`

**Estimated scope:** S

## Task 8: Temporal conflict slice

**Description:** Retrieve current-truth on a tiny superseded-fact set (workstream 05). Write-time or index, not query LLM.

**Acceptance criteria:**
- [ ] Superseded fact is absent from `/retrieve/context` current facts.
- [ ] Paired McNemar only if an answer eval is run; else EvR/current-truth assertions.

**Verification:**
- [ ] Targeted pytest on retrieve current-truth.

**Dependencies:** Task 7 optional

**Files likely touched:** `src/services/api/controllers/retrieve.py`, `tests/test_context_retrieval.py`

**Estimated scope:** S

## Task 9: Provenance identity on compacted views

**Description:** Any BrainAPI-produced compacted fact list carries source chunk ids/hashes. No merge.

**Acceptance criteria:**
- [ ] Context payload includes provenance ids already used by FILTERED keep-gates, documented for agent prefixes.
- [ ] Test that dropping provenance in a fixture is rejected.

**Verification:**
- [ ] `poetry run pytest tests/test_context_max_facts_and_provenance.py -q`

**Dependencies:** None

**Files likely touched:** `src/services/api/controllers/retrieve.py`, `tests/`

**Estimated scope:** S

### Checkpoint: Hygiene

- [ ] Janitor cannot persist ungrounded abstractions.
- [ ] EVENT hubs not deleted as a "prune."

### Phase 4: Retrieve budgets

## Task 10: MemoryTax retrieve ledger fields

**Description:** Add reader-input tokens and retrieve p50/p95 to eval rows. Copy MemoryTax's *method*, not its n=1 conclusion.

**Acceptance criteria:**
- [ ] `benchmarks/runs/*-memorytax.json` schema documented.
- [ ] Image-only LoCoMo items labeled, not used to claim a tax win.

**Verification:**
- [ ] One existing answers.jsonl re-scored for tokens without re-ingest.

**Dependencies:** Task 3 preferred (same slice)

**Files likely touched:** `benchmarks/locomo/evaluate.py`, `benchmarks/locomo/metrics.py`

**Estimated scope:** S

## Task 11: Cache-engineering applicability note

**Description:** Record that 2610.28577 is KV-cache `drop`/`repos` for agent traces. Decide MCP-only vs skip.

**Acceptance criteria:**
- [ ] Written decision in this doc: skip | MCP spike | not applicable.
- [ ] No `/retrieve/context` cache-drop code.

**Verification:**
- [ ] Human review.

**Dependencies:** None

**Files likely touched:** this doc

**Estimated scope:** XS

### Phase 5: Retriever plugins

## Task 12: Search-surface rerank plugin (Cohere Rerank 5 or Nemotron-class)

**Description:** Register via `PluginContext.register_search_reranker`. `/retrieve/search` only.

**Acceptance criteria:**
- [ ] Manifest + hook test.
- [ ] ESCI/WANDS ledger row, not LoCoMo judge.
- [ ] Context API default unchanged.

**Verification:**
- [ ] Plugin tests + search eval smoke.

**Dependencies:** None (parallel)

**Files likely touched:** `src/core/plugins/`, `src/core/search/hooks.py`, `tests/test_plugin_*.py`

**Estimated scope:** M

## Task 13: Embedding plugin spike (EmbeddingGemma 2 or pplx-embed-v2-late)

**Description:** Index-time embedder option. Measure query latency on search. Non-regression EvR on a frozen LoCoMo brain.

**Acceptance criteria:**
- [ ] Off by default.
- [ ] Latency + nDCG recorded on searchbench.

**Verification:**
- [ ] Search ledger; LoCoMo EvR non-drop on frozen brain.

**Dependencies:** Task 12 optional

**Files likely touched:** embeddings adapter, plugin manifest

**Estimated scope:** M

### Checkpoint: Plugins

- [ ] No LLM rerank on `/retrieve/context`.
- [ ] Search metrics moved, LoCoMo EvR not used as the win condition.

### Phase 6: Competitor intel

## Task 14: Reconstruct MemCurrent protocol

**Description:** From public Databricks materials, fill n, baseline, attempts, cost of 2-hour index. If incomplete, mark 3× unusable.

**Acceptance criteria:**
- [ ] Protocol table in this doc or a sibling note.
- [ ] No 3× copied into product claims.

**Verification:**
- [ ] Human review.

**Dependencies:** None

**Files likely touched:** this doc or `docs/research/20`-style targets note

**Estimated scope:** S

## Task 15: Membase mapping

**Description:** Map Membase persistence features onto BrainAPI graph + object store. Gap list only.

**Acceptance criteria:**
- [ ] Gap list with file:line anchors on our side.
- [ ] No code port.

**Verification:**
- [ ] Human review.

**Dependencies:** Task 14 optional

**Files likely touched:** docs only

**Estimated scope:** S

### Checkpoint: Complete

- [ ] Slice ledger exists; product readout is `specific_non_local`, not overall LoCoMo.
- [ ] EVENT-preserving ingest cuts still in force; no merge.
- [ ] FrontierMemory not treated as the 30-day OKR.
- [ ] Maintainer has reviewed this plan.

## Parallelization

| Parallel-safe | Sequential |
| --- | --- |
| T7–T9 (hygiene) vs T1–T3 (naive RAG) | T2 after T1; T3 after T2 |
| T12–T13 (plugins) vs T1–T3 | T5 after T4; T6 after T5 |
| T14–T15 (intel) anytime | T10 after a retrieve eval exists |
| T11 anytime | Do not ingest on published brains in parallel with eval |

**Agents.** T1–T3 → `brainapi-naive-rag-gate`. T4–T6 → `brainapi-frontiermemory`. T7–T9 → `brainapi-memory-hygiene`. T10–T11 → `brainapi-memory-budget`. T12–T13 → `brainapi-retriever-plugins`. T14–T15 → `brainapi-competitor-intel`. Literature-only expansions → `workstream-researcher`.

## Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Quote Naive RAG / MemoryTax as if they retired GraphRAG | High | Cite n, runs, effect size; matched-budget gate first |
| FrontierMemory files unavailable | Med | Gold-smoke blocker is a valid stop |
| n=15 overread as a leaderboard win | Med | Wilson intervals; one attempt; no Letta-rank copy |
| Plugin rerank lands on context API | High | Agent constraint + Task 12 acceptance |
| Hygiene "prunes" EVENT hubs | High | EVENT label check; GraphRAG-LTM |
| CONCEPT merge re-enabled to clean graph | High | Explicit leave-off |
| Databricks 3× in decks | Med | Task 14 must run first |

## Leave-offs (unless the maintainer asks)

- CONCEPT merge / `INGEST_CONCEPT_SOFT_MERGE`
- Lightweight-as-default
- OCR for LoCoMo covers
- LLM loop on product `/retrieve/context`
- Mutating `kimilocf9a`/`kimilocf9c` or published BEAM brains
- Unsolicited commits
- Bemula unlearning (2610.18052) as a 30-day OKR
- Recsys MATE/MARI implementation
- Deploy/ADR flip of ingest default

## Open Questions

1. Next precision eval: FILTERED extras on a frozen brain, EVENT dates for year golds (Q1/26/49/72), or a tiny MemDerive-style derived-state set?
2. Are EVENT `OCCURRED_WITHIN` dates written as `2022` or only as session headers? That is ingest quality, not a RAG comparison.
3. Should Anti-Persistence apply to Architect-written CONCEPT descriptions as well as Janitor, or Janitor only?
4. Is Databricks MemCurrent in-scope as a customer comparison or only as intel?
