# ADR-001: Ingestion Structure

## Status

Accepted

## Date

2026-07-27

Amended 2026-10-20 for concept-granularity ingest policy (prompts + kinds, no write-time merge).

## Context

BrainAPI 2 persists memory as an event-centric knowledge graph plus lossless text chunks. Ingest must stay cheaper than a naive GraphRAG extract-everything loop while preserving:

- named people, organizations, products, and places
- unique action instances as EVENT hubs (Triangle of Attribution)
- append-only / invalidation semantics
- `/retrieve/context` with no query-time LLM loop

The original Scout/Architect prompts forced word-level “atomic” phrases. That exploded node count and made Janitor 2-hop snapshots grow with the graph. A bundled write-time merge on the same flag would mix vocabularies, race concurrent page ingest, and stick type errors permanently.

Published LoCoMo/BEAM brains must not be mutated (see ADR-002).

## Decision

**1. Event-centric write path (unchanged).** Scout extracts referents and events; Architect emits MADE / TARGETED / OCCURRED_WITHIN triangles; Janitor normalizes insertions. Passages (`TextChunk`) stay; the graph is complementary.

**2. Node policy is pinned per brain at creation.** `INGEST_NODE_POLICY` (`atomic` | `concept`) is stored on the brain record and is immutable. Env is the default for *new* brains only (`atomic`). Ingest requests cannot retag an existing brain. A/B uses fresh brains, not two flags on one graph.

**3. v1 concept policy is prompts + kinds only.** Drop the “not composite phrases” rule. Emit `node_kind` ∈ {entity, concept, event}. PROPERTY values (amounts, emails, IDs) are never nodes. A deterministic post-Scout classifier rejects type-named placeholders. No write-time merge in v1.

**4. Structured deterministic ingest is exempt.** `/ingest/structured` `mode=deterministic` stays byte-stable and LLM-free (ADR-002). CONCEPT soft-merge, when later enabled, must not touch this path.

**5. Janitor neighborhood cost is capped independently.** `JANITOR_HOP_TOP_K` bounds 2-hop snapshots by recency/top-k even if EVENT count stays monotonic.

**6. v2 CONCEPT alias/soft-merge is separately flagged and default off.** Only after v1 beats atomic on the ingest-cost ledger with EVENT hubs present. Alias table / synonym edges, not destructive union. Never merge EVENT or named ENTITY.

## Alternatives Considered

- **Treat `PIPELINE_MODE=lightweight` as the cost lever.** Rejected: coarse Scout still split phrases and buried facts in properties; product shape requires EVENT hubs.
- **Bundle granularity, taxonomy, and destructive write-time merge as one flag.** Rejected after adversarial review: irreversible races, mixed-policy brains, sticky type errors.
- **Post-hoc 40% prune (DEG-RAG token table).** Rejected: that table is retrieval tokens on noisy OpenIE graphs, not BrainAPI event hubs. Adapt at Scout first.
- **Query-time LLM context policies (ACE-GraphRAG).** Rejected: violates `/retrieve/context` no-LLM-loop budget.

## Consequences

- Default ingest remains `atomic` until a three-arm A/B (atomic vs concept-no-merge vs lightweight) on fresh LoCoMo conv-26 sessions 1–5 shows concept cheaper with EVENT hubs and non-dropping passage EvR.
- Identifier/amount queries are documented as passage/BM25, not graph.
- Near-synonym CONCEPT nodes (`LLM` vs `Large Language Models`) stay distinct until v2.
- Implementers must not enable `INGEST_CONCEPT_SOFT_MERGE` without the v1 cost win recorded in `docs/research/26-concept-default-ingestion.md`.
