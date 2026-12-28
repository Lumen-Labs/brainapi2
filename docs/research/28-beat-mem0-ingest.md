# 28 — Beat Mem0: ingest completeness and Milvus tenancy

Workstream: **ingestion / memory substrate**. Parent goal is Mem0 dashboard headlines ([`28-beat-mem0.md`](28-beat-mem0.md)); this document owns **why units die at embed-8192**, **how to finish them without dropping EVENT hubs**, and **how to run LME-500 + LoCoMo10 + BEAM-35 under Milvus’s 64-database cap**. Constraints in [`00-scope-and-constraints.md`](00-scope-and-constraints.md) and [`26-concept-default-ingestion.md`](26-concept-default-ingestion.md) are binding.

**Leave-offs:** CONCEPT merge; `PIPELINE_MODE=lightweight` as default; mutating published LoCoMo/BEAM brains; collapsing 500 LME questions into one *logical* brain. Char-split, session preamble, token cap, `embed_texts` shard, and no-retry 8192 landed after this note; remaining live work is throwaway completeness ingest + `MILVUS_SINGLE_DATABASE`.

**Binding 2026-10-23 product-track ingest (caller):**

| Slice | Completeness | Notes |
| --- | --- | --- |
| LongMemEval `66f24dbb` | **25/50** sessions | remainder `context_length 8192` |
| BEAM `100K/1` | **48/78** turns | 30 embed-8192 |
| LoCoMo `conv-26` | **19/19** | 474k LLM tokens |
| Combined ingest LLM | ~3.04M | those slices only |

You cannot beat Mem0 on LME/BEAM while half the haystack never enters the store. Missing units are construction loss, not retrieval miss ([2610.24671](https://arxiv.org/abs/2610.24671)).

---

## What this workstream does

Traced 2026-10-23 against this checkout (line numbers current; `01` is stale on `ingest_data`).

### 1. Harness POSTs one unchunked unit per session/turn

Clients talk HTTP only. There is **no client-side `chunk_text`**.

| Suite | Unit | Formatter | Brain id |
| --- | --- | --- | --- |
| LoCoMo | whole `session_N` | `format_session` (`benchmarks/locomo/dataset.py:103-117`) | `locomo{sample}` (`:12-16`); `--brain` only if one `--sample` (`ingest.py:111-112`) |
| LongMemEval | whole haystack session | `format_session` (`benchmarks/longmemeval/dataset.py:71-89`) then `iter_ingest_units` (`:92-115`) | `lme{alnum}` (`:19-23`); `--brain` only if one `--question-id` (`ingest.py:106-107`) |
| BEAM | whole *turn* (all messages in that turn) | `format_turn_text` (`benchmarks/beam/dataset.py:462-492`) | `beam{size}{convid}` (`dataset.py:16-23`); `--brain` only if one `--sample` (`ingest.py:133-134`) |

Each formatter writes `Session id: …` into the **text**, plus `source_timestamp`. The ingest body is `{data_type: text, text_data}` (`benchmarks/locomo/client.py:95-121`). There is **no first-class `session_id` field** on `IngestionTaskArgs` (`src/constants/tasks/ingestion.py:45-100`). `group_tracking` is a cost rollup key, not storage isolation.

Protocol isolation ([`09-longmemeval-protocol.md`](09-longmemeval-protocol.md)): **one logical brain per `question_id`**. LoCoMo/BEAM: one brain per conversation. That is 500 + 10 + 35 = **545 eval brains** before demo/search/product ids.

### 2. Product `ingest_data` persists + embeds, then enriches

```
POST /ingest/  →  ingest_data.apply_async
               →  source_text_from_payload
               →  save_and_embed_source_passages   # passage store
               →  enrich_kg_from_input(full source_text)  # Scout/Architect
```

`ingest_data` (`src/workers/tasks/ingestion.py:729-841`):

1. Binds brain-pinned node policy (`:753`).
2. Builds `source_text` from the payload (`:682-685`, `:783`).
3. **`save_and_embed_source_passages`** (`:688-726`, called `:785-789`) splits with `passage_embed_parts` (`src/utils/text_chunking.py:52-67` → `chunk_text` default **6000 chars**, `:1-49`), saves each part as a `TextChunk`, and `embed_text`s each part into the `"data"` store.
4. `enrich_kg_from_input(source_text, source_chunk_id=primary.id, source_timestamp=…)` (`:835-841`) still receives the **full** session/turn. Graph shape is not supposed to change.

**Before this session** the worker embedded the whole `source_text` as one vector (`01` recorded that at old `:574-592`). That is the defect the 2026-10-23 run hit. A char-split helper is now in tree (`tests/test_passage_embed.py`). Remaining holes are listed under guarantees.

### 3. Scout/Architect already chunk; they are not the 8192 gate

When `INGEST_ARCHITECT_PER_UNIT=true` (default, `src/config.py:687-688`):

- `chunk_text(input, max_chars=6000)` (`src/core/saving/auto_kg.py:285-286`).
- Scout per chunk (`:289-299`); Architect per (optionally dense-rechunked) part (`:313-347`).
- Dense rechunk cap `INGEST_ARCHITECT_DENSE_MAX_CHARS=4000` (`config.py:710-711`) — **Architect JSON extract**, not the embedding API.
- Prior context default `auto` → scratchpad ≤500 tokens (`auto_kg.py:327-339`). `raw` concatenates up to 4 prior **chunks** (`:77-84`, `_PRIOR_UNIT_WINDOW=4`) into the **LLM** prompt, not into `embed_text`.

If `INGEST_ARCHITECT_PER_UNIT=false`, Architect sees the entire payload (`:361-362`) — still LLM, not embed.

Janitor/create-relationship **batch** `embed_texts` of relationship name/description (`architect_agent.py:1143-1154`; `ArchitectAgentCreateRelationshipTool.py:464-476`). Node/rel persist embeds one name at a time (`ingestion_manager.py:60-67`, `:89`, `:138-140`). `node_embed_text` is `search_text` or `name` (`catalog_graph.py:177-187`) — short.

### 4. Embedding clients send raw text; OpenAI 400 is uncaught

No instruction prefix on Azure (`src/lib/embeddings/client.py:51-53`), OpenAI (`client_openai.py:57-59`), Bedrock Titan (`client_bedrock.py:20-21`), or Vertex (`client_vertex.py:20-26`).

OpenAI `embed_text` only wraps `RetryError`, `APIConnectionError`, `APITimeoutError` (`client_openai.py:72-81`). A 400 `Invalid 'input': maximum context length is 8192 tokens` is **`BadRequestError`**, not `EmbeddingError`. The adapter only catches `EmbeddingError`/`RetryError` (`src/adapters/embeddings.py:117-125`), so the exception reaches `ingest_data`’s `except Exception` (`ingestion.py:880-889`) and the task is `failed`. That matches the BEAM permanent pattern (`benchmarks/beam/ingest.py:27-33`).

Azure wraps `RequestException` as `EmbeddingError` (`client.py:120-125`); the adapter then retries **five** times (`embeddings.py:101-107`) and, on exhaustion, `ReturnEmptyVectorStrategy` yields `embeddings=[]` (`:56-63`). Inserting an empty vector into a 3072-dim Milvus collection then fails with a **dimension** error — the 8192 string can disappear.

Default embed model in examples is `text-embedding-3-large` (8192-token cap). Remote default provider is Azure (`config.py:566-573`). Titan v2 is also 8192. Vertex `text-embedding-005` is **2048** — a different failure mode if that provider was live.

### 5. Tenancy today

| Backend | Isolation | Share knob |
| --- | --- | --- |
| Neo4j | database-per-brain, **or** `NEO4J_SINGLE_DATABASE` remaps every `database_` (`src/lib/neo4j/client.py:68-75`) and stamps/filters `n.brain_id` (`:317-318`, `:1686-1697`) | **exists** — used by concept A/B (`26`) |
| Milvus | `db.create_database(brain_id)` then `db_name=brain_id` (`src/lib/milvus/client.py:98-156`). `search_vectors` has **no filter** (`:241-276`) | **none**. Community cap is **64 databases** (`03` §3) |
| pgvector | `brain_<id>` database, no `brain_id` column (`src/lib/postgresql/vectors.py:116-123`) | none; no 64 cap, but one pool per brain |

Harness does **not** share logical brains across LME questions. `--brain-prefix` in [`11`](11-architect-loop-efficiency-plan.md) was never implemented (`rg brain-prefix benchmarks/` is empty). `group_tracking` only rolls up cost (`locomo/ingest.py:258-282`).

### 6. What the workstream is trying to guarantee

1. Every harness unit that is a legal session/turn is persisted, embedded, and Scout/Architect-enriched (EVENT hubs + `session_id` in text + `source_timestamp`).
2. Passage embeddings never exceed the embedding model’s token window.
3. Logical brains stay isolated (LME question A cannot retrieve question B’s haystack).
4. Ingest LLM stays on the accurate + batch/scratchpad path — no lightweight default, no CONCEPT merge.

---

## Guarantees and where they break

Ranked by impact on **answer accuracy / multi-hop recall** (missing evidence first).

### G1. Passage embed of the full unit (binding 2026-10-23)

**Gap, not a trade-off.** Scout/Architect chunk at 6000 chars; until this session the `"data"` store did not. BEAM 30/78 and LME 25/50 died before enrichment.

**Measurement (this checkout, `cl100k_base`, LME `66f24dbb`):** 50 units, chars 130 / 10119 / 17781 (min/med/max), tokens **51 / 2169 / 3841**. **0 units >8192 tokens. 37 units >6000 chars.** LoCoMo conv-26: 19 units, max **1776** tokens (2 sessions >6000 chars) — matches 19/19 OK.

So **6000-char chunking is not why LME 66f exceeded 8192 under cl100k.** Hypotheses that remain (must be distinguished in P0):

| Hypothesis | Fits LME 66f max 3841 toks? | Fits BEAM 30/78? |
| --- | --- | --- |
| H1 Unchunked source >8192 | **No** for this question | **Unknown** (BEAM data not in `benchmarks/data/`; turns concatenate every message — `format_turn_text`) |
| H2 Extra embed instruction/prefix | Clients send raw text — **no prefix in this checkout** | same |
| H3 Architect schema/prior concat into **embed** | Concat is **LLM** (`auto_kg.py:77-84`, `:327-343`). Janitor `embed_texts` is names/descriptions | possible if Azure treats **batch sum** as 8192 |
| H4 `embed_texts` combined-token cap | LME dense sessions produce many rel descriptions in one `embed_texts` (`architect_agent.py:1150-1152`) | same |
| H5 Live stack ≠ this checkout, or non-cl100k tokenizer | **Open** | **Open** |
| H6 OpenAI 400 uncaught / Azure empty-vector insert | Explains *hard fail* vs skip | yes |

Char-split of passages is still the right product move: LongMemEval’s own indexing advice is **session decomposition** ([2410.10813](https://arxiv.org/abs/2410.10813)); 37/50 LME sessions are already >6k chars; BEAM turns can be huge; CJK can approach 1 token/char. It is **not sufficient** if H4/H5 is the live failure.

### G2. Char-split landed, provenance and session header did not

`save_and_embed_source_passages` stamps `passage_index` / `passage_count` (`ingestion.py:701-703`) and copies `meta_keys` **if the caller sent them**. Harness does not send `session_id` in `meta_keys`. Later parts from `chunk_text` **drop** the `Session id:` header except the first (floor-merge only, `text_chunking.py:46-48`; test at `tests/test_architect_escalation.py:285-300` *allows* later parts without the header).

`enrich_kg_from_input` is given `source_chunk_id=primary.id` only (`ingestion.py:835-838`). All EVENT/ENTITY provenance lists the **first** passage. Multi-hop / session EvR that joins graph → passage can point at the wrong blob.

**Deliberate (keep):** full `source_text` still goes to Scout/Architect — EVENT hubs and coreference survive. Do not split the Architect call per passage as the default (that would multiply LLM cost and break scratchpad coreference).

### G3. OpenAI 8192 is not `EmbeddingError`; Azure retries it

Hard fail (OpenAI) or five wasted retries then a dimension error (Azure). Neither splits the input. Adapter default is swallow-to-empty (`embeddings.py:77`).

### G4. Milvus 64 databases vs 545 eval brains

**Gap.** One Milvus database per `brain_id` (`milvus/client.py:119-121`). LME-S is 500 questions (`benchmarks/data/longmemeval_s_cleaned.json` loaded: 500). LoCoMo10 is 10. BEAM dashboard protocol is 35 convs (`28-beat-mem0.md`). Cap is 64.

**Not a valid workaround:** `--brain` stuffing many LME questions into one logical brain — CLI already refuses (`longmemeval/ingest.py:106-107`), and retrieve would mix haystacks (protocol break in `09`).

**Existing share (physical, not logical):**

- Neo4j: `NEO4J_SINGLE_DATABASE=neo4j` + `brain_id` property (`26` cab23a/c/l).
- Harness: one logical brain per sample/question; `--brain` for a **single** throwaway A/B id (`cab23c`, `architectbatchsmoke`).
- `group_tracking`: cost JSON across brains, not a shared vector DB.
- pgvector: unlimited-ish databases (connection-pool cost), used in `.env.example` (`VECTOR_DB=postgresql`); heavy deploy is Milvus (`deploy/env.heavy.example`).

### G5. Completing failed units raises ingest LLM (expected)

LoCoMo 19/19 already spent 474k LLM tokens. The 25 LME + 30 BEAM units never reached Architect. Fixing embed will **increase** the 3.04M number. That is completeness, not a regression. Do not “fix” it with lightweight or merge (`26` gate `start_merge=false`).

### G6. Unused semantic chunker

`src/core/chunking/text_chunker.py` (C++ coherence, max 2000) is still unreachable (`01` gap 6 / task 1.8). Not blocking 8192. Do not switch to it as the Mem0 unblock.

---

## Open questions for the maintainer

1. Which `EMBEDDINGS_PROVIDER` / model ran the 2026-10-23 product-track ingest, and was the live process this checkout or `~/.brainapi/source`?
2. After char-split, if throwaway LME `66f24dbb` still records embed-8192, do we treat **batch `embed_texts` combined tokens** as the next cause rather than source length?
3. Must LME-S keep **one logical brain per `question_id`**, with only the physical Milvus database shared (Neo4j-style)?
4. May `source_chunk_ids` on EVENT/ENTITY list **all** passage parts of the ingest unit, or only the first?
5. Is `VECTOR_DB=postgresql` an acceptable bench bypass of the 64-DB cap, or must `MILVUS_SINGLE_DATABASE` ship before LME-500?
6. Should every passage part repeat the session preamble (`Session id: …`) even when `session_id` is also in metadata?

---

## Frontier techniques

### Session decomposition (LongMemEval)

- **Mechanism:** Index memory as session- or fact-granular values, not one blob per haystack; add fact-augmented keys and time-aware query expansion ([2410.10813](https://arxiv.org/abs/2410.10813) abstract: “session decomposition for value granularity”).
- **Reported gain:** commercial assistants and long-context LLMs drop ~30% on sustained interactions; their optimizations “greatly improve both memory recall and downstream QA” on this benchmark (abstract; not a BrainAPI number).
- **Cost:** more vectors per session; write-time split; no extra LLM if we only split passages.
- **Fit:** LME 66f already has 37/50 sessions >6k chars. Passage split + keep one Architect call on full text matches the paper’s *indexing* advice without their query-time expansion LLM.
- **Verdict: adopt** for the `"data"` store. **Adapt** time metadata at retrieve (owned by `28-beat-mem0.md` Task 3). **Reject** stuffing 500 questions into one index.

### Atomic write units (ATOM)

- **Mechanism:** Split text into minimal self-contained facts, build atomic temporal KGs, merge in parallel ([2510.22590](https://arxiv.org/abs/2510.22590)).
- **Reported gain:** ~18% exhaustivity, ~33% stability, >90% construction-latency cut vs their baselines (abstract). Not LoCoMo/LME QA.
- **Cost:** more extract calls if facts replace sessions as Architect units.
- **Fit:** Use **passage-sized** units for embed only. Architect staying on full session + scratchpad preserves EVENT hubs (`26`, `11`).
- **Verdict: adapt** the “bound the write unit” idea to embed; **reject** replacing EVENT hubs with ATOM fact graphs.

### Dense-X propositions

- **Mechanism:** Index atomic propositions instead of passages ([2312.06648](https://arxiv.org/abs/2312.06648)).
- **Reported gain:** fine-grained units beat passage-level dense retrieval on their QA tasks (abstract).
- **Cost:** extra LLM to emit propositions; index size up.
- **Fit:** Would fight EVENT-hub ingest and raise the 3.04M token bill. Passage split already gives finer `"data"` vectors.
- **Verdict: reject** for this unblock. Revisit only if passage EvR stays low after completeness.

### Late chunking

- **Mechanism:** Run a long-context encoder on the full document, then pool token states into chunk vectors ([2409.04701](https://arxiv.org/abs/2409.04701)).
- **Reported gain:** better chunk embeddings vs independent chunk encode (abstract). Needs token-level encoder access.
- **Cost:** must hold the whole unit in the embedder context (the window we are overflowing); OpenAI `embeddings.create` does not return per-token states.
- **Fit:** `text-embedding-3-large` is a black-box pooled API.
- **Verdict: reject.** Wrong interface. Do **early** split so each `embed_text` is inside the window.

### Mem0 extract/consolidate

- **Mechanism:** Extract salient memories, optional graph; 2025 paper LoCoMo 66.88% / Mem0ᵍ 68.44% ([2504.19413](https://arxiv.org/abs/2504.19413)). Dashboard 92.5 / LME 94.4 is a **different** managed protocol (`28-mem0-dashboard-protocol.md`).
- **Reported gain:** +2% graph vs base; 91% lower p95 vs full-context (paper abstract). Dashboard numbers are not this paper.
- **Cost:** their ADD-only path is cheaper than Architect+EVENT hubs and drops the product differentiator (`26` rejects treating +2% as a win).
- **Verdict: reject** as ingest architecture. Use only as the **scoreboard to beat after completeness**.

### Zep / Graphiti non-lossy episode store

- **Mechanism:** Keep raw episodes plus a temporal KG ([2501.13956](https://arxiv.org/abs/2501.13956)).
- **Reported gain:** DMR 94.8% vs MemGPT 93.4%; LongMemEval up to +18.5% acc and −90% response latency vs their baselines (abstract; vendor, retrieval-side).
- **Fit:** BrainAPI already persists raw text chunks then graphs them (`01`). The bug was embedding the episode as one 8192-illegal vector.
- **Verdict: already-landed** as design; **adopt** “never drop the episode” as the completeness rule.

### Milvus partition-key multi-tenancy

- **Mechanism:** One database, collections with a `brain_id` partition/scalar, filter at search. Analog of `NEO4J_SINGLE_DATABASE`.
- **Reported gain:** not an arXiv result; Milvus product limit is 64 databases in Community.
- **Cost:** every search must pass `brain_id`; tests must prove no cross-brain hits (Neo4j already has `tests/test_graph_upsert_contract.py` shared-DB cases).
- **Verdict: adopt** as `MILVUS_SINGLE_DATABASE`. **Reject** one-logical-brain-for-all-LME.

---

## Implementation plan

Order by expected **completeness (hence recall) per implementation cost**. Do not mutate published brains. Char-split is **in tree**; do not re-implement it.

```mermaid
flowchart TD
  p0[P0: measure remaining 8192]
  p1[P1: token cap + batch shard + no-retry 400]
  p2[P2: session header + all chunk ids]
  p3[P3: MILVUS_SINGLE_DATABASE]
  p4[P4: throwaway completeness ingest]
  p0 --> p1 --> p2
  p3 --> p4
  p2 --> p4
```

### Phase 0 — Attribute remaining 8192 (no product change required)

#### Task 0.1 — Offline token ledger for the three slices — S

**Description:** For LME `66f24dbb`, LoCoMo conv-26, and BEAM `100K/1` (once local), record per-unit `chars`, `cl100k` tokens, `>8192`, `>6000 chars`, and `len(chunk_text(..., 6000))`. Do not ingest.

**Acceptance:**
- [ ] Table in this doc or a throwaway JSON under `benchmarks/runs/` (not `REPORTS.json`)
- [ ] BEAM `100K/1` filled or explicitly “dataset not local”

**Verification:**
```
PYTHONPATH=benchmarks poetry run python -c "from longmemeval.dataset import load_dataset, get_question, iter_ingest_units; from pathlib import Path; from locomo.dataset import load_dataset as L, get_sample, iter_ingest_units as IU"
```

**Depends:** none. **Files:** none (script-only).

LME `66f24dbb` already measured: max 3841 toks / 0 over 8192 / 37 over 6000 chars. LoCoMo conv-26: max 1776 toks / 0 over 8192.

#### Task 0.2 — Classify live 8192 errors by stage — S

**Description:** On a **throwaway** brain, ingest 2–3 known-long LME sessions with task status `stage` + `error` captured. Distinguish `stage=source` (passage embed) vs later (Architect `embed_texts`). Record `EMBEDDINGS_PROVIDER` and model.

**Acceptance:**
- [ ] Written: H1 vs H4 vs H5 for this environment
- [ ] OpenAI 400 vs Azure empty-vector vs Titan

**Verification:** inspect `GET /tasks/{id}` `stage`/`error`; do not resume onto published brains.

**Depends:** 0.1. **Checkpoint 0:** if H1 is gone after char-split and H4 is live, P1 batch-shard is the unblock, not smaller passages.

### Phase 1 — Token-safe embed (product)

#### Task 1.1 — Per-input token cap using `count_source_tokens` — S

**Description:** `passage_embed_parts` (and any future `embed_text` helper) must also split when `count_source_tokens(part)[0] >= EMBED_TOKEN_CAP` (default **7000**, margin under 8192; configurable). Keep char cap 6000. Use `src/core/saving/ingest_cost.py:30-41` (already `cl100k_base`). Do not change Architect unit size.

**Acceptance:**
- [x] Token-cap split covered by mocked tokenizer fixture (`tests/test_passage_embed.py`)
- [x] English LME-sized 3841-token session stays one part under the token cap (char cap still 6000)
- [x] `INGEST_CONCEPT_SOFT_MERGE` untouched; `PIPELINE_MODE` default accurate

**Verification:**
```
poetry run pytest tests/test_passage_embed.py tests/test_architect_escalation.py::test_chunk_text_merges_session_header_into_body -q
```

**Depends:** Checkpoint 0 (can start in parallel if H1 still possible for BEAM). **Files:** `text_chunking.py`, `ingest_cost.py` (import only), `tests/test_passage_embed.py`.

#### Task 1.2 — Shard `embed_texts` so batch **sum** < cap — S

**Description:** In the embeddings adapter (not each caller), split `embed_texts` into sub-batches whose `sum(count_source_tokens)` is `< EMBED_TOKEN_CAP`, and never retry `context_length` / `8192` errors. Wrap OpenAI `BadRequestError` (and Azure HTTP 400 body) as `EmbeddingError` **without** tenacity retry.

**Acceptance:**
- [x] `shard_embed_texts` splits when batch sum ≥ cap
- [x] `EmbeddingContextLengthError` is not retried
- [x] Architect/Janitor callers unchanged

**Verification:**
```
poetry run pytest tests/test_architecture_refactors.py tests/test_passage_embed.py -q
```

**Depends:** 1.1 optional. **Files:** `src/adapters/embeddings.py`, `src/lib/embeddings/client_openai.py`, `src/lib/embeddings/client.py`, new unit tests. **Scope:** S–M if Azure client included.

#### Task 1.3 — Fail loud on empty embeddings, do not insert — S

**Description:** `add_vectors` / `save_and_embed_source_passages` must not insert `embeddings=[]`. Surface the original 8192 string. Prefer split-and-retry once at the adapter; if still over cap, task `failed` with that error (harness already permanents it).

**Acceptance:**
- [ ] Test: empty vector is not passed to Milvus/pgvector
- [ ] Message still matches BEAM `_PERMANENT_ERROR_PATTERNS`

**Depends:** 1.2. **Files:** `ingestion.py` or adapter; tests.

**Checkpoint A:** throwaway LME 66f **new** units show 0 embed-8192. If not, stop and answer Q2 before more split work.

### Phase 2 — Preserve session_id and EVENT provenance

#### Task 2.1 — Repeat session preamble on every passage part — S

**Description:** Detect a leading preamble (lines matching `Session id:` / `Session time:` / `Conversation between` / `BEAM dialogue`) and prefix it on every `passage_embed_parts` piece, counting preamble toward the cap. Do not drop EVENT-hub Architect input (still full `source_text`).

**Acceptance:**
- [x] Every part contains `Session id: session_8.` (`test_later_parts_keep_session_preamble`)
- [x] No part exceeds char/token caps
- [x] Harness need not change

**Verification:**
```
poetry run pytest tests/test_passage_embed.py tests/test_architect_escalation.py::test_chunk_text_merges_session_header_into_body -q
```

**Depends:** 1.1. **Files:** `text_chunking.py`, tests.

#### Task 2.2 — Provenance lists all passage ids for the unit — S

**Description:** `enrich_kg_from_input` / `stamp_provenance` should receive every `TextChunk.id` from `save_and_embed_source_passages`, not only `primary`. Keep `source_timestamp` as today. Do not add CONCEPT merge.

**Acceptance:**
- [ ] Fixture: 2-part source → both ids on a persisted relationship’s `source_chunk_ids`
- [ ] `source_timestamp` still set from payload

**Verification:**
```
poetry run pytest tests/test_ingestion_identity.py tests/test_passage_embed.py -q
```

**Depends:** 2.1 optional. **Files:** `ingestion.py`, `auto_kg.py` and/or `identity.py`, tests.

**Checkpoint B:** graph still has EVENT hubs on a 1-session throwaway LoCoMo ingest; type-named placeholders = 0; no published brain touched.

### Phase 3 — Milvus physical share (logical brains unchanged)

#### Task 3.1 — `MILVUS_SINGLE_DATABASE` + `brain_id` stamp/filter — M

**Description:** Mirror Neo4j: env `MILVUS_SINGLE_DATABASE` (e.g. `default`). `_ensure_database` creates **that** database once. Collections stay `nodes|data|…`. Inserts include `brain_id`. `search_vectors` / `get_by_ids` / `remove_vectors` / `list_vectors` filter `brain_id == …` (partition key if the deployed Milvus version supports it; else scalar filter). Default off — existing per-DB brains keep working.

**Acceptance:**
- [ ] Two logical brains in one Milvus DB: search A never returns B
- [ ] `clear_brain_data` deletes only that `brain_id`
- [ ] Unit tests analogous to `tests/test_graph_upsert_contract.py::test_shared_database_stamps_and_filters_brain_id`
- [ ] LME still uses `brain_id_for(question_id)` — **500 logical ids**

**Verification:**
```
poetry run pytest tests/test_graph_upsert_contract.py tests/test_vector_similarity_contract.py -q
# plus new tests/test_milvus_shared_database.py
```

**Depends:** none (parallel with P1). **Files:** `src/lib/milvus/client.py`, `src/config.py`, tests, `deploy/env.heavy.example`.

#### Task 3.2 — Harness docs, not a shared logical brain — S

**Description:** Document: LME-500 = 500 logical brains + `MILVUS_SINGLE_DATABASE`; LoCoMo10 = 10; BEAM 35 = 35; `--brain` remains single-sample throwaway; do not implement “all LME on `lmeshared`”. Optional: `--brain-prefix` from `11` for A/B namespaces (still 500 logical ids).

**Acceptance:**
- [ ] `benchmarks/AGENTS.md` + `09` + this doc agree
- [ ] CLI still refuses `--brain` with multiple question ids

**Verification:** `rg -n "brain-prefix|MILVUS_SINGLE" benchmarks/ docs/research/09-longmemeval-protocol.md`

**Depends:** 3.1. **Files:** docs/harness help strings only.

**Checkpoint C:** `db.list_database()` stays ≪64 while logical brain count >64 on a throwaway pair.

### Phase 4 — Completeness ingest (runtime, throwaway ids)

#### Task 4.1 — LME `66f24dbb` 50/50 on a new brain — M (runtime)

**Description:** New id only (not a published LME brain). Resume after P1–P2. Target 50/50 completed, 0 permanent embed-8192. Keep accurate + batch/scratchpad. Write `group_cost.json`.

**Acceptance:**
- [ ] 50/50 `completed|partial_failed` with `partial` explained
- [ ] EVENT hubs present (`node_kind` EVENT or type EVENT)
- [ ] LLM tokens recorded (will exceed the 25-session subset; do not chase 3.04M)

**Verification:**
```
cd benchmarks && ./longmemeval.sh ingest --question-id 66f24dbb --brain <throwaway> --run lme-66f-embedfix --no-resume --concurrency 2
# then report ingest.jsonl counts
```

**Depends:** Checkpoint A, B. **Do not** use `--brain` on a published id.

#### Task 4.2 — BEAM `100K/1` 78/78 on a new brain — M (runtime)

**Same rules.** Prefer a new `beam100k1embedfix`, never `beam100k1clean` / `beam1m1clean`.

**Verification:**
```
cd benchmarks && ./beam.sh ingest --size 100K --sample 1 --brain <throwaway> --run beam-100k1-embedfix --no-resume --concurrency 2
```

**Depends:** Checkpoint A, B.

**Checkpoint D (ingest workstream done):** both slices ≥98% units in; 0 new embed-8192; EVENT hubs on; no merge; no lightweight default; published brains untouched. Quality vs Mem0 is `28-beat-mem0.md` Phases 2–3, not this doc.

---

## Risks

| Risk | How to detect |
| --- | --- |
| Quote LME 90% after 25/50 ingest as a retrieve miss | Completeness column on every report (`28-beat-mem0.md`) |
| Char-split without token cap; H4 still 8192 | Checkpoint 0/A: stage of error; Task 1.2 tests |
| Later passages lose `Session id:` → session EvR drop | Task 2.1 test; session-level EvR on throwaway vs last night’s 100% EvR LME 66f |
| Provenance only on part 0 → graph-to-passage join wrong | Task 2.2; inspect `source_chunk_ids` length |
| One logical LME brain for 500 questions → haystack leak | Q3; refuse `--brain` with many question ids; retrieve fixture two brains |
| Milvus filter forgotten on one search path → cross-tenant hit | Task 3.1 tests on every vector API method |
| Completeness raises 3.04M LLM tokens; someone “fixes” with lightweight | Token ledger next to completeness; `26` gate |
| Live TUI is `~/.brainapi/source`, so throwaway ingest does not exercise this checkout | `benchmarks/AGENTS.md` live-stack note; Task 0.2 records code identity |
| Late-chunking / proposition index fashion | Rejected above; do not open those PRs in this workstream |

---

## Ranking (gain / cost)

1. **P1 token cap + `embed_texts` shard + no-retry 400** — unblocks remaining 8192 if H1 is already false for LME. Small files.
2. **P2 preamble + all `source_chunk_ids`** — keeps EVENT/session EvR honest after split. Small files.
3. **P3 `MILVUS_SINGLE_DATABASE`** — unblocks LME-500 + LoCoMo10 + BEAM-35. Medium; must not collapse logical brains.
4. **P4 throwaway completeness ingest** — the actual 50/50 and 78/78. Runtime only.
5. Fashionable but not worth it here: late chunking, Dense-X propositions, Mem0 ADD-only, CONCEPT merge, lightweight default, `--brain` for all LME.
