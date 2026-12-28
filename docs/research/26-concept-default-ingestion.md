# 26 — Concept-default ingestion (granularity without write-time merge)

Workstream: cheaper BrainAPI 2 ingestion that keeps event-centric precision but stops word-level entity explosion. Constraints in [`00-scope-and-constraints.md`](00-scope-and-constraints.md) and ADR-002 are binding. Do not mutate published LoCoMo/BEAM brains.

**v1 ships prompts + kinds only.** Destructive CONCEPT merge is a separately gated follow-on after a measured cost win.

---

## Diagnosis

The cost explosion is Scout over-tokenization feeding Architect/Janitor, not “GraphRAG is expensive.”

Accurate-path Scout/Architect prompts previously required:

> Nodes/Entities MUST be atomic and not composite (phrases)

That is word/phrase splitting, not atomic facts. Architect emits a triangle per node; Janitor loads a 2-hop snapshot around every new endpoint. Neighborhood size grows with the graph, so ingest tokens grow superlinearly.

`PIPELINE_MODE=lightweight` is an **A/B arm**, not the product default. Coarse Scout still had the atomic-phrase rule, and examples bury facts in properties (no event hubs).

## Policy

`INGEST_NODE_POLICY` is stored on the **brain record at creation** and is immutable. Env sets the default for *new* brains only (`atomic`). An ingest request must not override a pinned brain. Mixed atomic/concept vocabularies in one graph are worse than either policy.

Optional `ingest_pipeline_mode` may be pinned on a fresh A/B brain so lightweight and accurate can share one server.

## v1 data model

Write-time `node_kind` (property). Do not replace `type`.

| Kind | Meaning |
| --- | --- |
| ENTITY | Identity-bearing named referent (`PERSON`, `ORGANIZATION`, `PRODUCT`, named `PLACE`/`CITY`) |
| CONCEPT | Reusable category or phrase that is not a unique instance (`CEO`, `joint venture`, `meetings`) |
| EVENT | Unique action instance; hub of the MADE / TARGETED / OCCURRED_WITHIN triangle |
| PROPERTY | Never a node: amounts, units, emails, IDs, narrative description |

Identifiers and amounts stay on EVENT/ENTITY properties. Identifier-only queries must hit via passages/BM25, not graph node names.

Identity remains `stable_node_id(name, type[, happened_at for EVENT])`. Same CONCEPT surface form still collapses via the existing hash; near-synonyms stay distinct until v2.

## Cheap parallel lever

`JANITOR_HOP_TOP_K` (default 24) caps Janitor `get_2nd_degree_hops` by recency/top-k so neighborhood cost does not grow with graph size. Independent of node policy. `0` disables the cap.

## v2 (gated, default off)

`INGEST_CONCEPT_SOFT_MERGE=true` enables CONCEPT alias/soft-merge with a cache lock around concurrent page ingest. Never merge `EVENT` or named `ENTITY`. `/ingest/structured` `mode=deterministic` is exempt. Do not start v2 unless T1.4 passes.

## Quality and cost gates (fresh brains only)

Three new brains, same LoCoMo conv-26 sessions 1–5 source, same Architect batch/scratchpad:

1. **atomic** — current prompts
2. **concept-no-merge** — v1 policy
3. **lightweight** — existing cheap path

Ingest ship gate (v1):

- concept-no-merge median LLM tokens per 1k source chars **< atomic**
- escalate rate **≤ atomic**
- EVENT hubs present
- type-named placeholders = 0

If lightweight is cheaper **and** still has event hubs, stop and re-evaluate before building merge. If it is cheaper because it dropped hubs, that is not a win.

Retrieval: passage EvR must not drop vs atomic. Graph session EvR only if cross-run agreement ≥95%. Judge: CI + McNemar; non-significant is not equivalence. Do not quote single-run judge deltas.

Harness: [`benchmarks/scripts/run_concept_ingest_ab.py`](../../benchmarks/scripts/run_concept_ingest_ab.py). Ledger fields: `tokens_per_1k_source_chars`, `escalate_rate`, `scout_list_sizes`, `node_kind_histogram`.

## Literature (adapt, do not copy)

DEG-RAG, AutoSchemaKG, ATOM/Dense-X, LightRAG, HippoRAG 2, Zep/Graphiti, DIAL-KG. Reject ACE-GraphRAG (query-time LLM loops), write-time Leiden, A-MEM mutation of old memories, and treating Mem0’s +2% LoCoMo as a product win.

## Status

v1 implementation is in tree (`INGEST_NODE_POLICY` pinned per brain, concept prompts + kinds, Janitor `JANITOR_HOP_TOP_K`, gated `INGEST_CONCEPT_SOFT_MERGE` default off). Default remains `atomic`.

Live three-arm ledger: LoCoMo conv-26 sessions 1–5 on fresh brains `cab23a` / `cab23c` / `cab23l`. EVENT hubs are Neo4j labels filtered by `brain_id` (shared `NEO4J_SINGLE_DATABASE=neo4j`). File: [`benchmarks/runs/concept-ingest-ab.json`](../../benchmarks/runs/concept-ingest-ab.json).

| Arm | Tokens / 1k source chars | EVENT hubs | Nodes | Passage EvR (n=55) |
| --- | ---: | ---: | ---: | ---: |
| atomic (`cab23a`) | 2078.302 | 59 | 106 | 98 |
| concept-no-merge (`cab23c`) | 1649.926 | 10 | 28 | 98 |
| lightweight (`cab23l`) | 1368.715 | 9 | 17 | 98 |

Concept beats atomic on the cost ledger, escalate rate is 0 on all arms, type-named = 0, passage EvR does not drop.

Graph quality on the same brains (no re-ingest, `historical_limit=0`, n=55 questions / 17 `specific_non_local`):

| Arm | Graph EvR | specific_non_local graph EvR | Triangle hubs | Stuffed / incomplete |
| --- | ---: | ---: | ---: | ---: |
| atomic (`cab23a`) | 95 | 100 | 39/59 (word-level names) | 0 / 20 |
| concept-no-merge (`cab23c`) | 53 | 47 | 10/10 (clause-level names) | 0 / 0 |
| lightweight (`cab23l`) | 87 | 82 | 5/9 | 1 / 3 |

Concept hubs are well-formed MADE/TARGETED/OCCURRED_WITHIN triangles, but too few: product-slice `passage_only` is 9/17 vs 0/17 atomic. Lightweight is cheaper and not properties-only, but graph EvR still drops vs atomic (`lightweight_quality_drop=true`) and several hubs are junk (`Conversation between Caroline and Melanie`, `Family`, `Kids`).

Gate: `pass=false`, `graph_evr_ok=false`, `start_merge=false`. Do not flip the product default. Do not enable v2 merge. Next cut is concept EVENT recall (under-extraction), not merge.
