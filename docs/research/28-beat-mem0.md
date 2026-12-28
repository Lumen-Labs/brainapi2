# 28 — Beat Mem0 dashboard headlines (product track)

**Date:** 2026-10-23 (LoCoMo beat recorded 2026-10-26)  
**Goal:** exceed Mem0’s published conversation-QA headlines **only after a matched protocol** — then keep reporting BrainAPI’s honest product stack (Kimi + different-family judge). Protocol reconstruction: [`28-mem0-dashboard-protocol.md`](28-mem0-dashboard-protocol.md). **Do not copy 92.5 / 94.4 / 64.1 / 48.6 into BrainAPI claims** unless a named BrainAPI run with per-item file is cited beside them. LoCoMo product beat: [`29-locomo-product-beat.md`](29-locomo-product-beat.md).

Leave-offs: CONCEPT merge, lightweight-as-default, LLM loop on `/retrieve/context`, mutating published LoCoMo/BEAM brains, unsolicited commits.

## Overview

Mem0’s screenshots are a **managed-platform, single-pass retrieve** eval, not the 2025 paper (66.88% / 68.44% LoCoMo). Dashboard **92.5 is UNUSABLE** apples-to-apples until one run names answerer, judge, temperature, and the per-item file ([`28-mem0-dashboard-protocol.md`](28-mem0-dashboard-protocol.md)). The only committed platform JSON is April gpt-5/Azure **91.56%** LoCoMo (1410/1540) and **93.4%** LME (467/500), not 92.5 / 94.4. Beating the screenshots is still a **measurement + ingest-completeness + retrieve-ranking** problem, not a reason to add query-time LLM.

This document is a plan. Claims below are labeled `idea` / `assumption` / `prediction` / `located-evidence` / `decision`.

## Architecture decisions

- Product `/retrieve/context` stays ADR-006 (no query LLM). SOTA harness extras stay off the product path unless a dual number is explicitly reported.
- Compare at **equal constraints**: retrieval token budget, answerer, judge family, judge prompt. Do not quote a Kimi+Nova slice against an unnamed platform stack. Paper-era Mem0 in `08` (66.88/68.44, gpt-4o-mini, T=0) remains the only protocol-complete Mem0 LoCoMo row.
- Headline for BEAM is **mean of 10 ability scores** (Mem0 64.1), with pass rate reported beside it (Mem0 70.1% at 1M).
- Ingest completeness before quality iteration: units that fail embed-8192 are missing evidence, not a retrieval miss.
- CONCEPT merge stays off. EVENT hubs stay.

## Located evidence: Mem0 protocol

Access date 2026-10-23. Sources: [blog](https://mem0.ai/blog/mem0-the-token-efficient-memory-algorithm) (16 Apr 2026, updated 28 Sep 2026), [docs](https://docs.mem0.ai/core-concepts/memory-evaluation), [memory-benchmarks README](https://github.com/mem0ai/memory-benchmarks).

| Field | Located | Unknown / conflict |
| --- | --- | --- |
| LoCoMo overall | README 92.5 = **1425/1540** top_200; top_50 = 91.8%. Committed JSON **1410/1540 = 91.56%** (gpt-5/Azure, 2026-04-06). Cats 1–4 only; cat 5 adversarial excluded. “5 categories” is UI chrome. | **No per-item file for 1425/1540.** Answerer of the 92.5 snapshot unknown (library: gpt-4o; code default: gpt-5). Temperature unknown. |
| LoCoMo categories | Dashboard: cat4 SH 94.6, cat1 MH 95.4, cat3 OD 82.3, cat2 T 92.5. JSON April: 92.27 / 93.26 / 76.04 / 92.83. | Bars do **not** question-weight to 92.5 (~93.5%). Docs table 91.2/91.3/72.7/92.0 is **avg across top_10–200**. |
| LoCoMo judge | LLM J, not F1. Harness prompt: 1-of-N lists CORRECT, extra detail CORRECT, dates ±14 days CORRECT. | Whether 92.5 used `--with-evidence` unknown (`with_evidence: false` on April JSON). |
| LongMemEval | README 94.4 = 472/500 top_200; top_50 **94.8**. Committed JSON **467/500 = 93.4%** gpt-5. | **S vs M vs oracle unknown** (issue #19). May temporal update: KU 96.2→93.6, assistant 100→98.2. |
| BEAM 1M | Avg score **0.641**; pass **70.1% (491/700)**; 35 chats × 10 abilities. Screenshot omitted temporal **61.8**. | Do not quote 64.1 as a LoCoMo-like %. |
| BEAM 10M | Avg **0.486**; pass **50.5% (101/200)**; 10 chats | Weakest: temporal 16.3, EO 20.2, multi-session 26.1, contradiction 32.5 |
| Mean tokens | **Retrieve / query** (~6.7–7.0k), top_200 | Not ingest. JSON has **no** token fields. Latency also published (LoCoMo p50 0.88s). |
| Retrieve | Single-pass, no agent loop, top_k=200 | Semantic + BM25 lemmas + entity boost + write-time temporal score |
| Extraction | ADD-only; agent turns first-class; entity linking | Platform extractor unnamed. OSS LME GPT-5 extract+judge = **91.0%**, not 94.4 |

**Critical issues (threaten a naive “we are 2.4pp behind” reading)**

1. **Indirectness.** Last-night BrainAPI product was conv-26 n=152 (90.1%), LME n=1 (0% judge), BEAM 100K/1 n=20 (69.1%). Mem0 headlines are full-suite. Slice closeness is not a beat.
2. **Judge confounding.** Dashboard answerer/judge of 92.5 is **unknown** (gpt-4o vs gpt-5 vs unnamed). Our last night used Kimi + Nova Micro. Absolute % not comparable (`00-scope`). Their LoCoMo prompt marks extra detail CORRECT; a strict judge will sit below 92.5 on the same predictions.
3. **File vs dashboard.** Committed platform JSON is 91.56 / 93.4, not 92.5 / 94.4. Category bars, cutoff averages, and overall J are three aggregations.
4. **Cloud vs OSS.** 94.4 LME is platform. OSS GPT-5 is 91.0. LME corpus S/M/oracle for 94.4 is unanswered.
5. **top_k is not monotone.** LME overall 94.8 at top_50 vs 94.4 at top_200. Copying k=200 blindly can add noise.
6. **Noise floor.** Doc `00`: n=152 identical-config spread ~3.3pp. A 2.4pp LoCoMo conv-26 gap is unresolvable without McNemar on a frozen brain or full-10 power.

**What we may conclude:** Mem0’s product-shaped protocol (one retrieve, one answer, ~7k tokens) is the right comparison class for ADR-006. Their remaining open problems (contradiction, 10M temporal/EO/multi-session) are the same as ours.

## Located evidence: BrainAPI (current)

| Arm | Scope | Score | Completeness | Notes |
| --- | --- | ---: | --- | --- |
| `locomobeat10-eval10` (2026-10-26) | LoCoMo-10 product n=1540 | **Mem0 95.26%** (1467/1540); Nova-micro **93.05%** (1433/1540) | 272/272 ingest; 0 eval errors | Kimi-K3 answer + Nova-micro judge T=0. Per-item `protocol_judge_mem0.jsonl`. Beats dashboard 92.5 on a named protocol. See [`29-locomo-product-beat.md`](29-locomo-product-beat.md). |
| `locomo-conv26-kimi` (2026-10-23, not ledger) | conv-26 n=152 product | **90.1%** [84.4–93.9] | 19/19 | EvR 97.3 / graph 87.3 / pass 83.3. Cats 87.5 / 83.8 / 100 / 92.9 |
| `locomo-compose-sota-conv26-v4d` | conv-26 SOTA | **95.4%** | 19/19 | Harness SC+gap-fill; not product |
| `sota-locomo10-batch-compose` | full-10 SOTA | **81.0%** n=1540 | 272/272 | Full-10 product/SOTA is the LoCoMo measurement; do not pair with dashboard 92.5 |
| `lme-66f-full-kimi` | 1 question | 0% judge, 100% EvR | **25/50** sessions | Gold “yellow dress”; pred added earrings |
| `beam-100k1-kimi` | 100K/1 n=20 | **69.1%** | **48/78** turns | contradiction 25, KU 25, temporal 25 |
| `beam-1m-1-product-v3c-compose` | 1M/1 n=20 | **78.97%** | 622/625 | Already **above** Mem0 64.1 **on one chat**; not 35 chats |
| `locomobeat10-eval5` (in flight, 2026-10-24) | LoCoMo-10 product, Kimi+Nova **strict** | conv-26 **87.5%** (133/152); overall 84.7% n=177 | 272/272 ingest | vs last-night 90.1% McNemar: 13 losses / 9 gains. Date-in-question pin (Oct 13 → session_17) landed for next bounce; 7k pack had dropped that session. Dual instrument: `locomo rejudge --protocol mem0`. |

**Binding defect (verified in code, 2026-10-23):** `ingest_data` used to embed the **entire** `source_text` as one vector before Scout/Architect `chunk_text(..., 6000)`. Detail: [`28-beat-mem0-ingest.md`](28-beat-mem0-ingest.md). LME `66f24dbb` max is **3841 cl100k tokens** (0 over 8192, 37 over 6000 chars), so remaining 8192s after char-split are **batch `embed_texts` combined tokens, uncaught OpenAI 400, or a live stack that is not this checkout** — not source length for that question.

Recency scorer and LoCoMo `1:56 pm on 8 May, 2023` date formats **were fixed**. Passage channel still has **no** `_is_currently_valid` filter (triples only).

## Independent ideas (pre-literature)

| ID | Type | Statement | Disconfirmer |
| --- | --- | --- | --- |
| I1 | idea | Split passage persist+embed at ≤6000 chars (CJK-safe under 8192). Completeness → LME 50/50, BEAM 78/78 on throwaway brains. | Failures remain after split (then it is Architect/schema concat, not source embed) |
| I2 | idea | Full LoCoMo10 **product** with Kimi+Nova is the LoCoMo measurement, not conv-26 90.1 vs 92.5. A matched-protocol arm (named answerer/judge/prompt/top-k) is required before claiming a beat. | Full-10 product exceeds the **committed** 1410/1540 file under a documented judge, or a named matched-protocol arm exceeds 1425/1540 |
| I3 | idea | Write-time temporal metadata + retrieve additive score (no LLM) moves LoCoMo cat2, LME temporal, BEAM temporal/EO. | EvR already 97% and temporal still flat after scoring |
| I4 | idea | Rank current-truth on the **passage** channel; return both facts as meta (doc `00`). Helps LME KU + BEAM contradiction without DELETE. | McNemar ns on KU/contradiction slices |
| I5 | idea | Entity-boost already exists in graph retrieve; if it does not fire on context path, wire it (Mem0’s third signal). | Ablation: entity boost off == on |
| I6 | idea | Matched retrieve budget: pack toward ~7k reader tokens with session diversify, not raw k=200. LME top_50 > top_200 is a warning. | Token ledger ≥ Mem0 with lower EvR |
| I7 | idea | LME 0% with 100% EvR is **judge extra-clause**, not retrieve. Tighten answer prompt “only the asked attribute”; keep Nova. | Pred exact-match still judged wrong |
| I8 | idea | Assistant turns must be ingested (Mem0 +51.8 on SS-assistant). | LME SS-assistant still low after I1 |
| I9 | assumption | BEAM 1M/10M need **many conversations**, not a better 100K/1 prompt. | 35-chat 1M still <64.1 after completeness |
| I10 | decision | Do not enable CONCEPT merge or retrieve LLM to chase Mem0. | Maintainer override |

## Paper lookup

### Retrieval summary

- Query: Mem0 protocol + levers for contradiction / temporal / long-unit ingest.
- Scope: targeted IDs + bounded keyword search.
- Databases: Mem0 blog/docs/GitHub (WebFetch); arXiv MCP `search_papers` / `get_abstract` (2026-10-23).
- arXiv ~3s rate limit honored by sequential MCP calls.

### Results

| ID | Title | Role vs this goal | Verdict |
| --- | --- | --- | --- |
| [2504.19413](https://arxiv.org/abs/2504.19413) | Mem0 (2025 paper) | 66–68% LoCoMo; **not** the 92.5 dashboard | **located-evidence** for paper≠dashboard |
| [2410.10813](https://arxiv.org/abs/2410.10813) | LongMemEval | Session decomposition, fact-augmented keys, **time-aware query expansion** | **adapt** write-time time metadata + retrieve score (no LLM) |
| [2510.27246](https://arxiv.org/abs/2510.27246) | BEAM / LIGHT | 1M/10M; LIGHT = episodic + working + scratchpad | **adapt** episodic=EVENT hubs; **reject** scratchpad LLM on context API |
| [2610.11920](https://arxiv.org/abs/2610.11920) | QGMem | Event units + query-local graph token | **adapt** EVENT-focus retrieve; **reject** graph-token LLM on context API |
| [2605.20926](https://arxiv.org/abs/2605.20926) | MemConflict | Conflict as query-conditioned fitness; answer≠retrieve | **adopt** as contradiction/KU diagnostic |
| [2606.06240](https://arxiv.org/abs/2606.06240) | TOKI | Bitemporal contradiction algebra; last-writer-wins is a heuristic | **adapt** ranking, not silent overwrite |
| [2610.24671](https://arxiv.org/abs/2610.24671) | Explicit vs raw-history | Construction vs retrieval loss | **adopt** diagnostic on LME/BEAM misses after I1 |
| [2509.21212](https://arxiv.org/abs/2509.21212) | SGMem | Raw+structured | **already-landed** dual channel |
| [2608.13334](https://arxiv.org/abs/2608.13334) | RippleMem | Associative set recall | **adapt** later if multi-session EvR stalls |
| [2610.00872](https://arxiv.org/abs/2610.00872) | MemFit | Cheap writes vs LLM organize | **reject-for-now** (Architect already being cut) |
| [2605.12493](https://arxiv.org/abs/2605.12493) | LongMemEval-V2 | Different construct (web agents) | **reject-for-this-OKR** |

**Search limits:** keyword `ti:BEAM AND memory` hit beam-search decoding papers; BEAM memory bench resolved by known ID `2510.27246`. MemConflict title search missed until `get_abstract` on the ID from doc `14`. Absence from a bounded search ≠ novelty.

**Post-check:** I1 is implementation, not a paper. I3 support-located in LongMemEval + Mem0 temporal layer. I4 support-located in MemConflict/TOKI (do not DELETE). I6 support-located by Mem0’s own top_50 vs top_200 split. QGMem graph-token remains forbidden on context API (`00`).

## Adversarial review

- **Gold-fitting** full-10 after peeking at Mem0 category bars — freeze harness; McNemar vs last product arm.
- **Raising top_k to 200** can look like a beat while blowing the 7k token story Mem0 advertises. Ledger reader tokens.
- **Switching judge to gpt-4o** to match Mem0 inflates absolute % (`00`). Optional *matched-protocol* arm, never the only number.
- **I1 can hide remaining 8192** if Architect later concatenates schema into embed. Test embed inputs after Scout too if failures persist.
- Consensus of ideas is not validation.

## Task list

### Phase 0 — Protocol honesty

## Task 0.1: Dual scorecard

**Description:** For every suite, report (a) BrainAPI product Kimi+Nova greedy and (b) optional matched Mem0 harness only when answerer, judge, temperature, and prompt are **named**. Never mix them in one headline. Protocol fields live in [`28-mem0-dashboard-protocol.md`](28-mem0-dashboard-protocol.md).

**Acceptance criteria:**
- [x] Protocol reconstruction written; 92.5 marked UNUSABLE until snapshot fields exist
- [ ] BrainAPI scorecard with n, judge family, top-k/budget, completeness
- [ ] Mem0 rows distinguish dashboard 1425/1540, committed JSON 1410/1540, and paper 66.88/68.44

**Verification:** human review of the table  
**Dependencies:** None  
**Scope:** XS

### Phase 1 — Ingest completeness (binding)

## Task 1: Embed-safe passage split

**Description:** Persist and embed source text in ≤6000-char parts so OpenAI 8192 never sees a whole LME/BEAM session. Graph enrichment still receives full `source_text`. Keep `session_id` on every part.

**Acceptance criteria:**
- [x] `passage_embed_parts` never returns a string longer than 6000
- [x] `save_and_embed_source_passages` writes N vectors for long input
- [x] Later parts keep `Session id:` / `Session time:` preamble; `session_id` stamped on metadata
- [x] Token cap (7000 cl100k) splits CJK-heavy parts; `embed_texts` shards so batch sum < cap
- [x] OpenAI/Azure 8192 is `EmbeddingContextLengthError`, not retried 5×, not inserted as `[]`
- [ ] Throwaway LME 66f and BEAM 100K/1 resume: embed-8192 count → 0 on *new* units (do not mutate published brains)

**Verification:**
```
poetry run pytest tests/test_passage_embed.py tests/test_architecture_refactors.py -q
```

**Dependencies:** None  
**Files:** `src/utils/text_chunking.py`, `src/workers/tasks/ingestion.py`, `src/adapters/embeddings.py`, `src/lib/embeddings/client.py`, `src/lib/embeddings/client_openai.py`, tests  
**Scope:** S

Ingest tenancy (LME-500): keep **one logical brain per question**; share physical Milvus via `MILVUS_SINGLE_DATABASE` (Neo4j analog). Do not dump 500 haystacks into one logical brain. See ingest plan Task P3.

### Checkpoint A — after Task 1

- [ ] Tests green
- [ ] New LME/BEAM ingest on throwaway brains has 0 embed-8192 permanents
- [ ] Do not claim benchmark beats yet

## Task 2: Completeness re-ingest (throwaway)

**Description:** New brains only. Finish LME question 66f (50/50) and BEAM 100K/1 (78/78), then a 5-question LME slice and 1M/1 if slots exist (Milvus 64).

**Acceptance criteria:**
- [ ] Completeness ≥98% units
- [ ] group_tracking cost JSON written
- [ ] Product evaluate on those brains; McNemar vs last-night kimi arms where question IDs overlap

**Dependencies:** Task 1  
**Scope:** M (runtime)

### Phase 2 — Retrieve ranking (no LLM)

Detail and file:line map: [`28-beat-mem0-retrieval.md`](28-beat-mem0-retrieval.md). Order is G1 → G2 → G3. Do not A/B last-night 69.1% (48/78 ingest). Graph EvR stays diagnostic until the ≥95% identical-config gate.

## Task 3: Passage current-truth / recency (G1)

**Description:** Facts already hide `invalid_at`/`deprecated`. Passages still return the superseded sentence. Apply the same current-vs-history **policy** to passages (`2606.01435` assembly, not its ns LME `max(timestamp)` result). Default payload is current-truth; superseded copies stay in `historical_context` / `temporal_conflicts`. No DELETE, no CONCEPT merge.

**Acceptance criteria:**
- [ ] Pytest: superseded passage not ranked above current when history-mode is off
- [ ] History-mode still returns the old sentence labelled
- [ ] `_HISTORY_MODE_RE` does not open history for KU wording (`now`, `updated to`) ahead of `have i`
- [ ] BEAM contradiction / LME KU slice McNemar **or** taxonomy after completeness ingest
- [ ] Context API still 0 LLM calls

**Dependencies:** Task 1 (code can land in parallel; measure after Task 2)  
**Scope:** M

## Task 4: Passage session MMR + generic time-quantile queries (G2)

**Description:** Fact MMR already diversifies hub+session. Passages are pure RRF. Add session MMR under `max_passages` and replace gold-fitted BEAM aspect strings with generic early/mid/late probes. Trigger on ordering/history regex so KU slots are not stolen. Schema `max_passages` stays 8 until a reader-token ledger exists; product eval may keep 16 (last-night EvR arm).

**Acceptance criteria:**
- [ ] No `gunicorn` / `DeepL` / budget-tracker literals in product retrieve
- [ ] Frozen-brain passage EvR on mid/late sessions moves **or** taxonomy shows unused evidence
- [ ] Reader-token field on the eval row

**Dependencies:** Task 3 optional  
**Scope:** M

## Task 5: De-fit FILTERED keep-gates; pack restriction-complete hits first (G3)

**Description:** EvR 97.3 vs judge 90.1 is present-but-unused. Delete conv-26 aliases (`dad→horseback`, destress block list). Pack restriction-complete hits first. LME extra-clause (earrings) is **answer-prompt FILTERED** (I7), not a retrieve A/B on n=1.

**Acceptance criteria:**
- [ ] Aliases gone; tests no longer encode gold chat strings
- [ ] Conv-26 McNemar vs frozen product arm: net change inside noise floor **or** documented
- [ ] No LLM rerank; QGMem graph token stays off context

**Dependencies:** Task 1  
**Scope:** S–M

### Checkpoint B

- [ ] Frozen-brain McNemar for any claimed pp
- [ ] Reader tokens next to accuracy
- [ ] Completeness ≥98% on throwaway LME/BEAM

### Phase 3 — Suite scale (the actual beat)

## Task 6: LoCoMo full-10 product

**Description:** Ten throwaway brains (or existing `locomof10c*` **evaluate-only** if ingest matches product). Kimi+Nova. Score cats 1–4 only (n=1540), same as Mem0. Do not treat dashboard 92.5 as the gate until a matched-protocol arm exists; the reproducible vendor file is **1410/1540**.

**Acceptance criteria:**
- [x] n=1540 or explicit skip list — `locomobeat10-eval10` n=1540 cats 1–4, 0 errors
- [x] Wilson CI; McNemar vs `sota-locomo10-batch-compose` only if same questions/judge — otherwise do not pair — product 93.05% [91.7%, 94.2%]; Mem0 protocol 95.26%; not paired with SOTA 81.0%
- [x] Category table mapped cat1=MH, cat2=T, cat3=OD, cat4=SH — see [`29-locomo-product-beat.md`](29-locomo-product-beat.md)

**Dependencies:** Checkpoint B  
**Scope:** L runtime (keep tasks sequential)

## Task 7: LongMemEval-S 500

**Description:** One **logical** brain per `question_id` (`lmebeat{alnum}`), shared **physical** Milvus via `MILVUS_SINGLE_DATABASE=brainapi_shared` (do not dump 500 haystacks into one logical brain). Product track: Kimi-K3 answer + Nova-micro yes/no judge, official LongMemEval prompts, variant S. After BEAM 1M 35-chat completeness. Track SS-assistant and KU.

**Acceptance criteria:**
- [ ] n=500, 0 eval errors, per-item file — throwaway `lmebeat*`
- [ ] Per-type table (SS-user, multi-session, SS-pref, temporal, KU, SS-assistant, abstention)
- [x] Judge extra-clause policy documented (Task I7) — `ANSWER_SYSTEM` FILTERED LISTS / single attribute in `benchmarks/longmemeval/prompts.py`
- [ ] Named Kimi+Nova product accuracy exceeds Mem0 dashboard 94.4 (472/500); do not quote slices against 94.4

**Dependencies:** Tasks 1–2  
**Scope:** L runtime

## Task 8: BEAM 1M 35 chats / 10M 10 chats

**Description:** Match Mem0 n (700 / 200). Headline = mean of 10 abilities. Contradiction, temporal, EO, multi-session are the work.

**Acceptance criteria:**
- [ ] 1M mean ability > 64.1 **or** pass rate > 70.1% at matched reader tokens, with n=700
- [ ] 10M mean > 48.6 at n=200
- [ ] Do not wipe `beam1m1clean` / published brains; new IDs

**Dependencies:** Tasks 1, 3–5  
**Scope:** XL runtime — split per size bucket

### Checkpoint: Complete

- [ ] Full-suite (or labeled subset) numbers exceed Mem0 headlines **on a named protocol**
- [ ] Completeness, reader tokens, judge family, n all printed
- [ ] No merge, no retrieve LLM, no published-brain mutation

## Parallelization

| Parallel-safe | Sequential |
| --- | --- |
| Task 0.1 vs Task 1 | Task 2 after Task 1 |
| Task 3 vs Task 4 vs Task 5 after frozen brains exist | Task 6–8 after completeness |
| Literature/intel anytime | Do not ingest published brains in parallel with eval |

Agents: T1 ingest workstream ([`28-beat-mem0-ingest.md`](28-beat-mem0-ingest.md)); T3–5 retrieval ([`28-beat-mem0-retrieval.md`](28-beat-mem0-retrieval.md)); T6 `brainapi-locomo-quality`; T8 `beam-quality-iterator`; protocol quotes [`28-mem0-dashboard-protocol.md`](28-mem0-dashboard-protocol.md).

## Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Quote 90.1% vs 92.5 as if same n/judge | High | Task 0.1 scorecard |
| Embed split stores fragments that break session EvR | Med | Keep session_id; EvR is session-level |
| k=200 token blowup | Med | 7k reader cap + diversify |
| Milvus 64 blocks 500 LME brains | High | One brain per question is forbidden; share |
| Full-10 still ~81% | High | Then the gap is generation/composition (harness), not I1 |
| Judge extra-clause on LME | Med | I7 prompt; do not loosen judge to gold-fit |

## Open questions

**Resolved from `00` + protocol intel (do not re-ask):**

1. Passage current-truth: default `/retrieve/context` is current-truth-only (`00:87`); return both as meta / historical (`00:110`). Re-rank and omit from the default payload; do not DELETE.
2. `source_timestamp` on chunk metadata: yes on **new** brains only.
3. Mem0 92.5/94.4/64.1/48.6: proprietary 2026 stack, **UNUSABLE** until snapshot fields exist (`28-mem0-dashboard-protocol.md`). Beat target for LoCoMo is a named protocol, not the screenshot integer. Reproducible vendor file is 1410/1540.
4. BEAM claim n: Mem0 700Q / 200Q. Per-chat n=20 is a slice.
5. LME earrings: answer-prompt FILTERED / judge extra-clause (I7), n=1.
6. Graph EvR 87.3: diagnostic-only until ≥95% identical-config session-set gate (`00:68`).
7. Recency on context: extend fact `happened_at` `1/(1+days)` to passages. Search-event 365-day half-life stays on `/retrieve/search`. Never use `inserted_at` as event time.

**Still open:**

1. Matched gpt-5 or gpt-4o arm — run it, or only product Kimi+Nova?
2. Evaluate-only on `locomof10c*` / `beam1m1clean` vs fresh throwaway re-ingest after Task 1?
3. LME 500: **one logical brain per question_id**; physical Milvus may be shared (`MILVUS_SINGLE_DATABASE`). Not one logical brain for all S.
4. Schema `max_passages` 8 vs eval 16 — wait for reader-token ledger.
5. Delete fitted aliases even if conv-26 judge ticks inside the noise floor? Plan says yes (Task 5).
6. Which embed provider/model ran 2026-10-23, and was the live process this checkout or `~/.brainapi/source`?
7. `source_chunk_ids` on EVENT/ENTITY: all passage parts vs first only?
