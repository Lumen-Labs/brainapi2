# 28 — Beat Mem0 headlines on product `/retrieve/context`

Workstream: **retrieval**. Plan-only. No product code in this delivery. CONCEPT merge stays off. No query-time LLM on `/retrieve/context` (ADR-006). Do not mutate published eval brains (`kimilocf9a`/`kimilocf9c`, `locomoconv26*`, `beam1m1clean`, `beam10m1clean`, etc.).

**Date:** 2026-10-23.
**Owner:** workstream-researcher (retrieval).
**Binding:** [`00-scope-and-constraints.md`](00-scope-and-constraints.md), ADR-006, McNemar + EvR, n=152 noise floor ~5–7 pp.

**Mem0 dashboard targets (not the 2025 paper table):** LoCoMo 92.5 (1540Q), LongMemEval 94.4 (500Q), BEAM 1M 64.1 (700Q), BEAM 10M 48.6 (200Q). Those integers are **UNUSABLE** apples-to-apples until snapshot fields exist — [`28-mem0-dashboard-protocol.md`](28-mem0-dashboard-protocol.md). Cross-stack judge/answer models are not matched. Absolute % is not a protocol claim; paired McNemar vs a frozen BrainAPI product arm is. Master task list: [`28-beat-mem0.md`](28-beat-mem0.md).

**Last-night product Kimi+Nova (throwaway brains, not ledger):**

| Suite | n | Judge | EvR | Notes |
| --- | ---: | ---: | ---: | --- |
| LoCoMo conv-26 | 152 | 90.1% [84.4–93.9] | 97.3 (graph 87.3, passages 83.3) | Cats 1=87.5 n=32, 2=83.8 n=37, 3=100 n=13, 4=92.9 n=70. F1 0.501 |
| LME | 1 | 0% | 100% | Gold `a yellow dress`; pred added earrings |
| BEAM 100K/1 | 20 | 69.1% | — | Abilities: abstention 100, contradiction 25, event_ordering 81.2, info_extract 100, instruction 100, knowledge_update 25, multi_session 75, preference 100, summarization 60, temporal 25. **48/78 turns ingested (30 embed-8192)** |

Prior better numbers exist and must stay labelled: BEAM 1M product compose **78.97%** n=20 ([`14-beam-1m-65-plan.md`](14-beam-1m-65-plan.md)); LoCoMo SOTA conv-26 **95.4%** (harness, not product); full LoCoMo10 SOTA **81.0%** n=1540 ([`08-sota-locomo-protocol.md`](08-sota-locomo-protocol.md)). Last-night 69.1% is **not** a retrieve regression vs 78.97%: different size, incomplete ingest, throwaway brain.

Independent ideas evaluated below (I1–I5) are **not findings**.

---

## What this workstream does

Product `/retrieve/context` is a **one-shot, no-LLM** assembler of two evidence channels (passages + event-hub facts) plus optional historical copies. The answering LLM lives in the **harness**, not in this path (`get_context` docstring at `src/services/api/controllers/retrieve.py:2192-2197`).

### 1. Entry

`POST /retrieve/context` → `get_context` (`retrieve.py:2187`) → `_build_context` (`:2212`). spaCy elements (`:2216-2217`) produce query variants (`_collect_query_variants`, `:1704-1739`): full question, content tokens, ≤5 noun chunks, enumeration probes, event-focus terms, and (if ordering regex) hardcoded aspect queries (`:1747-1786`).

Schema defaults (`src/services/api/constants/requests.py:477-489`): `historical_limit=10`, `max_facts=40`, `max_passages=8`, `use_ppr=True`, `sufficiency_retry=False`, `cross_event_bridges=3`. Harness `evaluate` defaults match those (`benchmarks/locomo/evaluate.py:353-355`). Last-night 90.1% used a larger budget than the schema (EvR 97.3 matches the old config-B passage-recall regime in `00:69`, which was `max_passages=16`).

### 2. Graph facts (event hubs)

Per variant, `_collect_facts_for_variant` (`:2233-2309`):

1. ANN seed nodes (`_seed_nodes_for_text`, `:1970`).
2. Extra EVENT lexical seeds from restriction terms (`_seed_event_nodes_for_terms`, `:1172-1208`; cap 8, distance hardcoded `0.02`).
3. `graph_adapter.get_event_centric_neighbors` — two relationship hops, same `flow_key` (still intra-hub; cross-hub is the later bridge expand).
4. Drop candidates unless `_fact_predicates_allowed` (`:1693-1701`). Default is **current-truth-only**: both legs pass `_is_currently_valid` (`:1675-1681` — `invalid_at` or `deprecated`). History mode (`_wants_historical_facts`, `:1684-1690`) keeps superseded edges and prefixes `[superseded]`.
5. Score = min seed distance over `{n,m,b}`; optional `event_focus` stamp + `_cap_event_focus_facts` (`:1211-1223`).

Variants merge (`_merge_variant_candidate_lists`, `:1665`), then `_expand_cross_event_bridges` (`:269-450`) pulls write-time hub-adjacency neighbors and tags novel-session bridges. Dedupe by `(r.uuid, r2.uuid)` (`:1647-1662`). Optional PPR (`:2434-2466`) reorders by `-max(ppr)` over the event's three nodes; adjacency now respects current-truth (`_build_adjacency_from_seeds`, `:1843-1895`).

Ranking mix (`_relevance_score`, `:1270-1287`): 0.45 distance + 0.25 PPR + 0.20 hub-completeness + **0.10 recency** (`_fact_recency_score`, `:913-930`, `1/(1+days)` on node `happened_at`) + topic boost + restriction overlap. Then `_keep_focus_matching_facts` (`:1138-1169`) and MMR diversify by **hub + session** under `max_facts` (`_diversify_facts`, `:1467-1529`), with reserved novel-session bridge slots.

LLM `filter_relevant_facts` still only runs if a deep-tier caller supplies `fact_filter_adapter` (`:2547-2561`). Context API leaves it unset.

### 3. Passages (hybrid, temporally blind)

`_retrieve_passages` (`:2111-2184`) fuses dense ANN (`collect_dense_passages`, `src/core/search/hybrid.py:104-132`) with BM25 (`collect_bm25_passages`, `hybrid.py:135-159`) via RRF (`fuse_passage_lists`, `hybrid.py:319-345`). `_collect_passages` (`retrieve.py:2311-2353`) runs several query strings (question + focus terms + variants, budget 6/8), RRF-fuses lists, then:

- `_pin_focus_term_passages` (`:1085-1104`) fronts one hit per focus term.
- `_keep_focus_containing_passages` (`:1118-1135`) drops passages that lack keep-terms (falls back to full list if nothing matches).

There is **no recency term, no `invalid_at` filter, no session MMR** on this channel. `hybrid.py:21-23` strips `inserted_at` from extras even if a caller wanted it. Ingest writes `source_timestamp` onto **graph** nodes/edges (`src/workers/tasks/ingestion.py:541-546`) but stores chunk metadata as `payload.meta_keys` only (`:744-747`) — conversation harnesses pass `source_timestamp` as a top-level ingest field, not `meta_keys` (`benchmarks/locomo/client.py:117-118`). Passage time therefore lives in **the chunk text** for LoCoMo (`Session time: …` / `Session id: …` at `benchmarks/locomo/dataset.py:123-134`), not in a typed column.

`graph_channels.recency_weight` (365-day half-life, `src/core/search/graph_channels.py:230-246`) and `collect_event_hits` (`:500-538`) apply recency only on **`/retrieve/search`**, not on context.

### 4. Historical context (duplicate retrieve)

`_get_historical_context` (`retrieve.py:2355-2392`) calls `_retrieve_passages` again on the same question. Prior measurement (`02-retrieval-multihop.md:58`) found 80–91.5% of `historical_context` byte-identical to `source_passages`. After focus keep-terms, historical rows that fail the needle are dropped (`:2582-2592`); that filter does **not** add missing mid/late sessions.

### 5. Event-focus / FILTERED keep-gates (already on the path)

Restriction terms come from regexes over purpose/audience/activity wording (`question_restriction_terms`, `:975-1018`). Aliases (`_EVENT_FOCUS_TERM_ALIASES`, `:88-97`) map `dad→horseback`, `destress→pottery/running`, `transgender→poetry/conference`, `children→mentoring/speech/school`. Destress questions replace keep-terms with `["destress", "like therapy"]` and block `painting`/`violin` (`:1046-1058`). Tests encode those fixtures (`tests/test_context_retrieval.py:149-219`). This is a **query-time working-memory gate**, not a graph-token.

BEAM ordering injects two **gold-fitted** aspect queries for the budget-tracker chat (`_ORDERING_ASPECT_QUERIES_BUDGET`, `:1747-1751`) or translation chat (`:1752-1757`).

### 6. Sufficiency retry

Lexical overlap &lt; 35% or blob &lt; 80 chars (`_context_looks_insufficient`, `:1912-1949`) triggers a serial second round (`:2604-2678`). Retry re-diversifies facts **without** re-applying `_keep_focus_matching_facts`. Default `sufficiency_retry=False`.

### 7. Render

`text_context` = `[topic]` lines + `[passage]` lines + fact lines (`:2682-2689`). Response also carries `triples`, `historical_context`, `source_passages`, `graph_session_ids`, `temporal_conflicts` (multi-`happened_at` per entity, `:1532-1571`), `paths`, `topics`.

---

## Guarantees and where they break

**Intended guarantee:** given a question, `/retrieve/context` returns a compact, current-truth-default set of passages + 5-node event facts that covers the sessions needed to answer (including mid/late BEAM sessions and restriction-satisfying list items), with superseded assertions labelled or omitted — without a query-time LLM.

Ranked by impact on **answer accuracy** and **multi-hop / temporal recall**. Gap vs deliberate trade-off.

| ID | Break | Class | Why it matters vs Mem0 headlines |
| --- | --- | --- | --- |
| **G1** | Current-truth filter is graph-only | **Gap** (already ruled in `00:94-95`) | Passages return the verbatim superseded sentence next to a correctly hidden edge. Last-night BEAM `knowledge_update=25`, `contradiction=25`, `temporal=25` sit on this seam. LME knowledge-update is the same class. Recency on facts is 10% of `_relevance_score`; passages have 0%. |
| **G2** | Passage channel has no session diversify | **Gap** | Fact MMR diversifies hubs/sessions (`:1467-1529`). Passages are pure RRF + focus pin. BEAM event_ordering / temporal at 1M/10M fail when early-session chunks dominate the `max_passages=8` budget. Last-night EO 81.2 on 100K/1 with **incomplete ingest** is not a 1M signal. Prior 1M compose 78.97% already needed aspect queries + session stamps (`14`). |
| **G3** | FILTERED / present-but-unused | **Gap + gold-fit trade-off** | Last-night LoCoMo EvR 97.3 vs judge 90.1 and F1 0.501: evidence is present, list/extra-item use is not. LME 1Q gold `a yellow dress` with earrings is **extra-item overgeneration** at 100% EvR (n=1, not a score). Keep-gates exist but aliases are conv-26-fitted (`dad→horseback`, destress block list). Product FILTERED currently lives in the **answer prompt** (`benchmarks/locomo/prompts.py`) more than in retrieve ranking. |
| **G4** | Event-focus aliases and BEAM aspect queries are gold-fitted | **Trade-off that will not transfer** | `_EVENT_FOCUS_TERM_ALIASES` and `_ORDERING_ASPECT_QUERIES_*` encode specific chats. Helps conv-26 / 100K/1; will not beat Mem0 on 1540Q / 700Q. QGMem-style event focus is already here; the fitted table is the defect. |
| **G5** | Two recency functions, neither on passages | **Gap** | Facts: `1/(1+days)` on `happened_at` (`retrieve.py:913-930`). Search events: 365-day half-life (`graph_channels.py:230-246`). Dossier `_recency_score` (`entity_info.py:48-65`) is unused on context after dossier deletion. `inserted_at` is ingest wall-clock, not document time (`00:87`: `valid_at` = document/ingest time; event time = `happened_at`). |
| **G6** | Historical context duplicates passages | **Gap (cost)** | Second retrieve of the same query. Burns latency and reader tokens; does not add mid/late sessions. Conflicts with MemoryTax-style reader-budget honesty (`2610.29823` method only). |
| **G7** | Protocol mismatch vs Mem0 dashboard | **Measurement gap** | Mem0 LoCoMo 92.5 is **1540Q**; last-night is conv-26 n=152 (CI width swallows the 2.4 pp gap; `00:64-68`). Mem0 BEAM 1M 64.1 is **700Q**; BrainAPI 1M headline is n=20. LME 94.4 is **500Q**; we have n=1. Incomplete ingest (48/78) confounds last-night BEAM. |
| **G8** | Graph EvR 87.3 last-night vs old ~39–42% cross-run agreement | **Measurement caveat** | `00:68` said graph EvR is not trustworthy until ≥95% identical session-sets across identical-config runs. Last-night graph 87.3 is a point estimate; do not A/B on it until the stability gate is re-checked on that brain. Passage EvR remains the retrieve signal. |
| **G9** | Sufficiency retry skips focus keep on facts | **Gap if retry is turned on** | Default off. If enabled, retry can re-inject restriction-failing hobbies. |

Deliberate (keep): no LLM rerank/decompose on context; intra-hub 2-hop + 1-bridge; PPR on; CONCEPT merge off; published brains frozen.

---

## Open questions for the maintainer

1. For current-truth on the **passage** channel without `invalid_at` on chunks, is “prefer latest parsed session among competing hits, drop older copies of the same claim when history-mode is off” an accepted breaking change (`00:87`), or must we only re-rank (never drop)?
2. May new (non-published) brains copy `source_timestamp` into chunk metadata at ingest, while published brains stay on text-parsed `Session time:` / `happened_at` join?
3. Should schema `max_passages` stay 8, or move to 16 to match the EvR-97.3 product arm — knowing reader tokens, not ANN, dominate MemoryTax?
4. Last-night LME earrings-on-dress: is extra jewelry a **retrieve packing** bug (unrelated accessories in top-k) or an **answer-prompt FILTERED** bug (gold is dress-only)?
5. Confirm Mem0 dashboard LoCoMo 92.5 / LME 94.4 / BEAM 64.1 / 48.6 are the 2026 proprietary stack, **not** paper `2504.19413` (66.88% / 68.44% on LoCoMo). What answer/judge models and k may we treat as the comparison bar?
6. Is the product BEAM claim per-chat n=20 (current harness) or Mem0’s 700Q/200Q protocol? n=20 cannot resolve a 64.1 target.
7. May we delete conv-26-fitted aliases (`dad→horseback`, destress block list, BEAM budget-tracker aspect strings) from product retrieve even if conv-26 judge moves &lt; noise floor?
8. `_HISTORY_MODE_RE` matches `have i|did i`, which last-night BEAM used to open history for contradiction probes (`tests/test_beam_history_mode.py:60-65`). Should LME/BEAM knowledge-update (“now”, “updated to”) **win** over `have i` so current-truth stays default?
9. Unify recency: `1/(1+days)` on facts vs 365-day half-life on search events — which formula is product, and must both channels share it?
10. Graph EvR last-night 87.3: do we re-run the ≥95% identical-config session-set gate on that throwaway brain before any graph A/B, or freeze graph EvR as diagnostic-only for this plan?

---

## Frontier techniques

Each subsection: mechanism, arXiv ID (verified 2026-10-23), reported gain, cost, fit, verdict.

### 1. Post-retrieval assembly / deterministic freshness (no LLM freshness judge)

**Mechanism.** `2606.01435` (current title: *Reliable Post-Retrieval Assembly for Agent Memory*; same ID previously cited in `00:97` as *Don't Ask the LLM to Track Freshness*) splits evidence extraction from policy execution (current-value vs history). On MemoryAgentBench FactConsolidation at 262K, structured assembly beats entangled generate-from-memories; whole-pipeline +10.8 pp single-hop average, +21 pp at 262K. **Caveat already in `00:97-99`:** the strong result is `max(serial)` with monotone serials. The paper’s LongMemEval `max(timestamp)` port is 26/45 vs 29/45 (McNemar p=0.45) — no significant win. Cite for **latency / no-LLM query path** and for **separating “what is in the store” from “what the caller asked (current vs history)”**, not as proof that `max(timestamp)` lifts LME.

**Cost.** Deterministic; microseconds on already-retrieved k.

**Fit.** Graph channel already has the policy (`_is_currently_valid` + history regex). Passage channel does not. LoCoMo/BEAM chunks already embed session time in text (`dataset.py:123-134`), so published brains can be ranked without re-ingest.

**Verdict: adapt.** Apply current-truth / recency **policy** to passages the same way facts are gated. Do not claim LME +10 from `max(timestamp)`.

### 2. QGMem query-aware event working memory (no graph token)

**Mechanism.** `2610.11920` (QGMem): event-indexed atomic units + dynamic traces (current vs superseded) + hybrid lexical/semantic/event-attribute RRF + query-aware rerank into compact working memory + **local graph encoded as a graph token** into the LLM. Reported (Qwen3-8B): LoCoMo LLM-judge **82.77%** (+8.30 vs strongest baseline in their table), LongMemEval-S **62.14%** (+5.72); Fact-SH/MH 78.10% / 12.50%; BEAM-100K/500K overall 35.31% / 38.91% (exceeding Mem0 in **that** table by 3.70 / 5.41); BEAM-10M **29.81%**; Recall@10 89.08%, nDCG@10 **82.50%**, Sufficiency@10 97.11%; ~598 retrieved-context tokens.

**Cost.** Their graph token is extra model machinery at query time. Hybrid RRF + event-attribute retrieval is cheap.

**Fit.** BrainAPI already has EVENT hubs, hybrid RRF, restriction keep-gates, and `_seed_event_nodes_for_terms`. The graph token **violates ADR-006** on `/retrieve/context` (`27-rnd-brief-oct-2026.md:48,79`). QGMem LoCoMo 82.77% is **below** last-night product 90.1% (different reader). Their BEAM numbers are also below Mem0 dashboard 64.1 — do not copy the graph token to chase Mem0.

**Verdict: adapt event-focus + traces; reject graph token on context.** De-fit aliases; fuse EVENT-attribute hits with passage RRF; keep local `paths` out of default `text_context` (`00:109`).

### 3. Write-time conflict vs retrieve ranking (MOSAIC / TOKI / MemConflict)

**Mechanism.**

- `2607.16211` (MOSAIC): entity-typed graph + **save-time** conflict detection vs graph neighbors; hash-accelerated dual-path retrieve (no LLM classifier). LoCoMo 89.35% in their setup; 66% injected-conflict detection (4.7× best baseline 14%); search 0.58 s/q.
- `2606.06240` (TOKI): contradiction resolution as **write-time concurrency control**; bitemporal operators; losing fact kept as audit row. One LoCoMo slice: audit-row defence moves 0.86; ablating typed memory removes 0.49 on 1,444 answerable questions. Cross-system comparison **underpowered; no superiority claim**.
- `2605.20926` (MemConflict): diagnostic — dynamic/static/conditional conflicts; answer correctness diverges from retrieval ranking; failures = missing support **and** unused retrieved memories.

**Cost.** MOSAIC conflict check is write-time (ingest workstream). Retrieve-only labelling of superseded passages is cheap.

**Fit.** BrainAPI already stamps `invalid_at` / `deprecated` at ingest (`ingestion.py` supersession path; `00:56-57` ruled incorrect actor-leg deprecation a **bug**, no backfill). Retrieve already hides those edges. The remaining hole is **passages of the old sentence** (G1) and **present-but-unused** (MemConflict’s second failure class, G3). Full TOKI algebra is a substrate rewrite, not a retrieve task.

**Verdict: adapt retrieve-side labelling of superseded passages + keep write-time invalidation as ingest/hygiene (`27` Task 8). Reject TOKI rewrite and MOSAIC’s LoCoMo 89.35 as a target (different reader; we already score higher on conv-26).** Do not re-enable the buggy actor-leg deprecation.

### 4. Session / segment diversify (SeCom, LIGHT/BEAM, existing MMR)

**Mechanism.** `2502.05589` (SeCom): memory **granularity** matters; turn vs session vs summary each fail differently; segment-level banks + compression denoising. BEAM paper `2510.27246` (LIGHT): episodic + working + scratchpad; even 1M-context models drop as dialogues lengthen; LIGHT +3.5–12.69 pp over strongest baselines depending on backbone. BrainAPI fact MMR already implements hub+session coverage (`07` Task B.1, landed).

**Cost.** MMR over ≤24 passages is microseconds. Extra passage queries for ordering already exist (gold-fitted).

**Fit.** Apply the **same** session+time diversify to passages, triggered by history/ordering regex so current-truth KU slots are not stolen (`14` adversarial note). Replace hardcoded budget-tracker strings with **generic** early/mid/late or time-quantile probes.

**Verdict: adapt passage-side session MMR + generic time-quantile queries. Reject LIGHT scratchpad LLM on context.**

### 5. Explicit memory vs raw-history RAG (negative control, not the OKR)

**Mechanism.** `2610.24671`: six explicit-memory systems vs raw-history RAG on LongMemEval-S and BEAM-100K; only localized gains; construction often drops gold (oracle retrieval exposes it). `2610.30755` (Raw-RAG): naive dense+rerank over raw history ranks first in 6/7 settings by 0.13–5.53 pp; higher evidence coverage can offset lower utilization.

**Cost.** Matched-budget Raw-RAG is an eval arm, not product code.

**Fit.** `27` already **rejects** beating naive RAG on LoCoMo as the product OKR. FILTERED / specific_non_local is the product slice (`27:17-18`). Last-night passage EvR 83.3 vs combined 97.3 means the **graph is carrying sessions passages miss** — the opposite of construction-loss-only.

**Verdict: reject as product score. Keep as `local_context` negative control via `locomo slice-report`.**

### 6. Mem0 / HyperMem (comparison hygiene)

- `2504.19413` (Mem0 paper): LoCoMo 66.88% / graph 68.44% (gpt-4o-mini family). **Not** the 2026 dashboard 92.5. Extract-consolidate-retrieve; query path is still retrieve+LLM answer, not an LLM-in-the-index loop on their published API, but construction is LLM-heavy.
- `2604.08256` (HyperMem): LoCoMo 92.73% with GPT-4.1-mini + CoT and GPT-4o-mini judge mean-of-3; topic→episode→fact; BM25∪dense RRF. Hierarchical retrieve is admissible (BrainAPI already has topic hyperedges, `retrieve.py:2517-2543`); CoT is harness-only.

**Verdict: do not chase paper-Mem0 68%. Dashboard 92.5 is a different stack — Q5. HyperMem coarse-to-fine is already-landed; CoT stays SOTA harness.**

### Rejected for this workstream

| Technique | ID | Why |
| --- | --- | --- |
| QGMem graph token into the reader | `2610.11920` | ADR-006 |
| Query-time LLM rerank / IRCoT / ReAct | APEX-MEM `2604.14362` | ADR-006 |
| CONCEPT write-time merge | — | Maintainer lock |
| Leiden communities on context | `07` reject list | Non-reproducible |
| `max(timestamp)` as LME accuracy proof | `2606.01435` LME n=45 ns | Wrong citation |
| Plugin CE rerank on context | `27` I5 | Search surface only |
| Mutating published eval brains to backfill metadata | `00` / `26` | Frozen |

### Independent ideas (evaluated, not findings)

| ID | Idea (from the brief) | Evaluation |
| --- | --- | --- |
| I1 | Recency / current-truth on **PASSAGE** channel | **Highest retrieve-only leverage.** Matches G1. Literature: `2606.01435` policy split; QGMem traces. Implement as rank/filter using parsed `Session time:` / joined `happened_at`, not ingest mutation. |
| I2 | Contradiction write-time vs retrieve | **Split.** Write-time invalidation is ingest/hygiene (MOSAIC/TOKI). Retrieve must **stop serving the old passage as current** (G1). Do not put a contradiction LLM on context. |
| I3 | Session diversify for BEAM EO/temporal at 1M/10M | **High on BEAM, gated on complete ingest.** Facts already diversify; passages do not. Generic time-quantiles, not `_ORDERING_ASPECT_QUERIES_BUDGET`. Last-night 48/78 ingest is a confound — do not tune on 69.1%. |
| I4 | FILTERED list / present-but-unused | **High on LoCoMo cat1 and LME extra-item.** Keep-gates exist but are gold-fitted. `2606.01435` says assembly/policy ≠ retrieval. Measure with taxonomy `present_but_unused` (`benchmarks/locomo/taxonomy.py:38-67`) and `needle_*` on `specific_non_local` (`benchmarks/locomo/slices.py`). |
| I5 | QGMem-style event focus without LLM | **Already partially landed.** Keep EVENT lexical seeds + restriction overlap; delete fitted alias table; optional RRF of EVENT-attribute list into passage fusion (`hybrid.fuse_passage_lists` extra lists). No graph token. |

Rank by expected **accuracy or recall gain per implementation cost** (directional; n=152 cannot resolve &lt;5–7 pp judge):

1. I1 passage current-truth/recency (S, unit-testable, no re-ingest) — BEAM KU/contradiction/temporal, LME KU.
2. I3 passage session MMR + generic time-quantiles (S) — BEAM EO at 1M/10M once ingest is complete.
3. I4 de-fit FILTERED keep-gates + pack restriction-satisfying items first (S/M) — LoCoMo cat1 lists, LME extra-item.
4. I5 de-fit event aliases + EVENT-attribute extra list in RRF (S) — transfer to full-10.
5. I2 retrieve labelling of superseded passages (S, depends on I1) — contradiction/KU. Write-time MOSAIC-style neighbor check is **ingest**, out of this workstream except a pytest that retrieve honors `invalid_at` on **both** channels.

Fashionable but not worth it here: QGMem graph token, HyperMem CoT, plugin rerank on context, Raw-RAG as the headline.

---

## Implementation plan

Constraints on every task: ADR-006; no CONCEPT merge; no published-brain mutation; McNemar + passage EvR; last-night numbers are not a ledger baseline — freeze a **new** product arm on a frozen brain before claiming deltas.

### Phase 0 — Freeze measurement (do this before any retrieve change)

#### Task 0.1 — Protocol freeze sheet (S)

**Description:** Write the comparison contract into this doc’s checkpoint: product profile only; brains frozen; flags explicit (`max_passages`, `max_facts`, `historical_limit`, `use_ppr`, `cross_event_bridges`); Mem0 dashboard numbers labelled non-matched. Record last-night as throwaway.

**Acceptance:**
- [ ] One table: BrainAPI product arm ids vs Mem0 dashboard (n, models, k).
- [ ] Explicit “will not quote last-night 69.1% / LME n=1 as baseline.”

**Verification:** `test -f docs/research/28-beat-mem0-retrieval.md` and human review of Phase 0 table.

**Dependencies:** none. **Files:** this doc only. **Scope:** S.

#### Task 0.2 — Slice + taxonomy on the next product run (S)

**Description:** Every LoCoMo product evaluate emits `slice-report` (`local_context` vs `specific_non_local`, `needle_graph_only` / `needle_passage_only`) and failure taxonomy (`present_but_unused` vs `missing_evidence`). BEAM reports ability means with ingest completeness (`n_ingested / n_units`).

**Acceptance:**
- [ ] `PYTHONPATH=benchmarks poetry run python -m locomo slice-report --run <id>` produces the four slices.
- [ ] Taxonomy counts for wrong rows; LME extra-item tagged separately from retrieval miss.
- [ ] BEAM run refused as a retrieve A/B if ingest completeness &lt; 95%.

**Verification:**
```bash
PYTHONPATH=benchmarks poetry run python -m locomo slice-report --help
PYTHONPATH=benchmarks poetry run python -m locomo compare --help
```

**Dependencies:** 0.1. **Files:** harness only if slice-report is missing a flag; prefer existing CLI. **Scope:** S.

#### Task 0.3 — Graph EvR stability gate (S)

**Description:** Two identical-config product retrieves on the frozen LoCoMo brain; compare `graph_session_ids` sets. Passage EvR is the A/B metric until agreement ≥95% (`00:107-108`).

**Acceptance:**
- [ ] Agreement % recorded. If &lt;95%, graph EvR is diagnostic-only for this plan.

**Verification:** `poetry run pytest tests/test_context_fact_order_determinism.py -q`

**Dependencies:** 0.1. **Scope:** S.

**Checkpoint 0.** Frozen brain + flags; last-night discarded as baseline; BEAM incomplete ingest cannot enter an A/B.

---

### Phase 1 — Passage current-truth and recency (I1, G1, G5)

#### Task 1.1 — Parse session time / session id from passage text (S)

**Description:** Shared helper (prefer `graph_channels._parse_when` / `retrieve._session_ids_from_text`) that reads `Session time:` / `Session id:` / `session_N` / `bN_tM` from chunk body. No ingest change. Do not use `inserted_at`.

**Acceptance:**
- [ ] Unit tests: LoCoMo `format_turn_unit` text yields date + `session_*`; BEAM `b3_t2` → `session_b3_t2` (already in `tests/test_beam_history_mode.py:91-96`).
- [ ] Unparseable → recency weight 1.0 (neutral), never crash.

**Verification:** `poetry run pytest tests/test_beam_history_mode.py tests/test_context_retrieval.py -q`

**Dependencies:** Checkpoint 0. **Files:** `src/core/search/hybrid.py` or `graph_channels.py`, tests. **Scope:** S.

#### Task 1.2 — Recency blend on passage ranking (S)

**Description:** After RRF, blend a recency weight into passage scores when history-mode is **off**. Use one formula (answer Q9; until then copy `graph_channels.recency_weight` so search and context agree). History-mode / ordering queries leave recency **neutral or inverted** (older sessions must survive).

**Acceptance:**
- [ ] Fixture: two passages, same RRF rank, different `Session time:`; current-truth query orders newer first.
- [ ] Ordering query does not drop the older session.
- [ ] `_EXTRAS_SKIP` still excludes `inserted_at` from extras (document time ≠ insert wall-clock).

**Verification:** `poetry run pytest tests/test_context_retrieval.py -k recency -q`

**Dependencies:** 1.1. **Files:** `retrieve.py` `_retrieve_passages` / `_collect_passages`, `hybrid.py`. **Scope:** S.

#### Task 1.3 — Current-truth policy on passages (M)

**Description:** When `_wants_historical_facts` is false, demote (Q1: demote vs drop) passages that (a) align to an invalidated edge via `source_chunk_ids` on curated facts, or (b) duplicate an older session’s assertion when a newer session hit exists for the same keep-terms. History-mode keeps both and can prefix `[superseded]` like facts (`:2290-2293`). Tighten `_CURRENT_TRUTH_RE` vs `_HISTORY_MODE_RE` so `have i` does not override `now`/`updated to` (Q8).

**Acceptance:**
- [ ] Pytest: invalidated fact’s source passage is absent from `source_passages` in current mode, present (labelled) in history mode.
- [ ] `tests/test_beam_history_mode.py` knowledge-update queries stay current-only; contradiction probes still want history.
- [ ] No published brain rewritten.

**Verification:**
```bash
poetry run pytest tests/test_beam_history_mode.py tests/test_event_hub_invalidation.py tests/test_context_retrieval.py -q
```

**Dependencies:** 1.1, 1.2, Q1/Q8. **Files:** `retrieve.py`, tests. **Scope:** M.

**Checkpoint 1.** Unit tests green. Optional product smoke: LoCoMo cat2 + a 5-item LME knowledge-update fixture (throwaway brain). Passage EvR must not drop vs frozen arm. Do **not** claim judge +X at n=152.

---

### Phase 2 — Passage session diversify for BEAM EO/temporal (I3, G2, G4)

#### Task 2.1 — Session MMR on passages (S)

**Description:** Mirror `_diversify_facts` session penalty on `passage_hits` under `max_passages`. Relevance = fused score (+ recency from 1.2). Redundancy = shared `session_*`. Trigger extra diversity when `_is_ordering_question` or `_wants_historical_facts`; milder λ on current-truth so KU does not lose the latest session (`14` I5 risk).

**Acceptance:**
- [ ] Fixture with 8 hits from session_1 and 2 from session_60: ordering query’s top `max_passages=8` includes ≥1 late session.
- [ ] Current-truth query still prefers the latest session (Phase 1).
- [ ] Deterministic order (tie-break by chunk id).

**Verification:** `poetry run pytest tests/test_phase_b_event_graphrag.py tests/test_context_retrieval.py -k diversify -q`

**Dependencies:** 1.1. **Files:** `retrieve.py`. **Scope:** S.

#### Task 2.2 — Replace gold-fitted ordering aspect queries (S)

**Description:** Delete `_ORDERING_ASPECT_QUERIES_BUDGET` / `_TRANSLATION` strings. Generic probes: earliest-tercile / mid / latest session-time language, or “early planning” / “later changes” **without** product names. Keep `_is_ordering_question` trigger.

**Acceptance:**
- [ ] `retrieve.py` no longer contains `gunicorn`, `DeepL`, `franc`, `Flask`.
- [ ] Ordering questions still add ≥2 extra passage queries.
- [ ] Prompt-audit unchanged (harness).

**Verification:** `rg -n "gunicorn|DeepL|franc" src/services/api/controllers/retrieve.py` exits 1; `poetry run pytest tests/test_beam_history_mode.py tests/test_context_retrieval.py -q`

**Dependencies:** 2.1. **Files:** `retrieve.py`, tests. **Scope:** S.

#### Task 2.3 — Dedup historical_context against source_passages (S)

**Description:** Fill `historical_context` from already-retrieved passages (novel sessions first) instead of a second `_retrieve_passages` call (`G6`). Fallback to `get_last_text_chunks` only if empty.

**Acceptance:**
- [ ] No second embed+ANN for the same question in `profile_stages` (`historical.context` queries=0 or reuse).
- [ ] Byte-identical dup rate vs `source_passages` drops on a fixture.

**Verification:** `poetry run pytest tests/test_context_retrieval.py tests/test_context_no_dossier.py -q`

**Dependencies:** 2.1. **Files:** `retrieve.py`. **Scope:** S.

**Checkpoint 2.** BEAM evaluate-only on a **complete** frozen 100K/1 brain (not last-night 48/78). Ability means: event_ordering / temporal / knowledge_update / contradiction vs that brain’s prior product arm. Escalate to 1M/10M only after ingest completeness ≥95% on those brains (`14` Checkpoint B pattern). n=20 judge is exploratory; EvR/session coverage is the gate.

```bash
# evaluate-only; never wipe beam1m1clean / beam10m1clean
./beam.sh evaluate --size 100K --sample 1 --brain <frozen> --run beam-100k-1-ret28
```

---

### Phase 3 — FILTERED lists / present-but-unused (I4, G3, G4)

#### Task 3.1 — De-fit event-focus alias table (S)

**Description:** Keep synonym-class aliases that are language (`bought/got/purchased`). Remove instance aliases (`dad→horseback`, `destress→pottery`, `transgender→poetry`, `children→mentoring`). Remove destress special-case keep/block lists (`:1046-1058`). Restriction overlap stays.

**Acceptance:**
- [ ] `_EVENT_FOCUS_TERM_ALIASES` has no LoCoMo proper-noun outcomes.
- [ ] Tests in `tests/test_context_retrieval.py` rewritten to generic restriction (e.g. “events to help children” keeps child-facing, drops unrelated) **without** gold activity names in retrieve.py.
- [ ] Answer-prompt FILTERED rules remain the reader policy (`prompts.py`); retrieve only ranks/packs.

**Verification:**
```bash
poetry run pytest tests/test_context_retrieval.py tests/test_locomo_answer_prompt.py -q
rg -n "horseback|like therapy" src/services/api/controllers/retrieve.py
```

**Dependencies:** Q7. **Files:** `retrieve.py`, tests. **Scope:** S.

#### Task 3.2 — Pack restriction-satisfying passages first (S)

**Description:** After keep-gate, stable-partition: hits matching **all** restriction terms, then any-term, then the rest up to `max_passages`. Prevents “gold present at rank 12, unused.” Do not drop the rest if matching is empty (current `_keep_focus_containing_passages` fallback).

**Acceptance:**
- [ ] Fixture: gold sentence with restriction terms is in top 3 when it exists in the fused list.
- [ ] Extra-item distractor (earrings vs dress) ranks below the restriction-complete hit.

**Verification:** `poetry run pytest tests/test_context_retrieval.py -k focus -q`

**Dependencies:** 3.1. **Files:** `retrieve.py`. **Scope:** S.

#### Task 3.3 — Retry path must re-apply focus keep (S)

**Description:** Sufficiency retry (`:2648-2650`) currently diversifies without `_keep_focus_matching_facts`. Re-apply the same keep/pack as the main path.

**Acceptance:**
- [ ] Test with `sufficiency_retry=True`: restriction-failing facts do not re-enter `max_facts`.

**Verification:** `poetry run pytest tests/test_context_retrieval.py tests/test_context_defaults_and_fact_filter.py -q`

**Dependencies:** 3.1. **Files:** `retrieve.py`. **Scope:** S.

**Checkpoint 3.** LoCoMo product evaluate on **frozen** conv-26 (no re-ingest). Report: passage EvR, `specific_non_local` needle attribution, taxonomy `present_but_unused` count, paired McNemar vs frozen arm, cat1/cat2. Judge delta inside 5–7 pp is **inconclusive**. F1 0.501 last-night is a list-overlap clue — report F1 but do not optimize it in retrieve.

```bash
PYTHONPATH=benchmarks poetry run python -m locomo evaluate --sample conv-26 --brain <frozen> --run locomo-conv26-ret28-p3
PYTHONPATH=benchmarks poetry run python -m locomo compare --a <frozen-arm> --b locomo-conv26-ret28-p3
PYTHONPATH=benchmarks poetry run python -m locomo slice-report --run locomo-conv26-ret28-p3
```

---

### Phase 4 — QGMem-style event focus without LLM (I5)

#### Task 4.1 — EVENT-attribute extra list into passage RRF (S)

**Description:** `_seed_event_nodes_for_terms` already lexical-searches EVENT nodes. Use those events’ `source_chunk_ids` as `extra_id_lists` in `fuse_passage_lists` (`hybrid.py:327-345`) so event-attribute hits can enter the passage ranking without an LLM and without the 0.02 fake distance leak into ANN score.

**Acceptance:**
- [ ] When an EVENT name matches a restriction term, its provenance chunk appears in fused ids even if dense rank was poor.
- [ ] Fake `_EVENT_FOCUS_SEED_DISTANCE = 0.02` is not used as a passage score.

**Verification:** `poetry run pytest tests/test_context_retrieval.py tests/test_phase_b_event_graphrag.py -q`

**Dependencies:** 3.1 (de-fitted terms). **Files:** `retrieve.py`, maybe `hybrid.py`. **Scope:** S.

#### Task 4.2 — Cap event-focus without gold activity lists (S)

**Description:** Keep `_cap_event_focus_facts` completeness ranking; drop any remaining activity-name block lists. Restriction overlap + hub completeness is the cap.

**Acceptance:**
- [ ] No activity gold strings in `retrieve.py`.
- [ ] Completeness still prefers spine+context legs (`tests/test_phase_b_event_graphrag.py`).

**Verification:** `poetry run pytest tests/test_phase_b_event_graphrag.py tests/test_phase_c_hub_bridges.py -q`

**Dependencies:** 3.1, 4.1. **Scope:** S.

**Checkpoint 4.** Same frozen LoCoMo arm as Checkpoint 3 plus a **throwaway** LME 20Q knowledge-update / single-session slice (not 500Q). EvR 100% + extra-item wrongs → answer-prompt FILTERED (out of retrieve); EvR miss → Task 4.1 failed. Do not enable CONCEPT merge to “fix” earrings.

---

### Phase 5 — Scale eval vs Mem0 headlines (measurement, not more retrieve knobs)

#### Task 5.1 — Product LoCoMo10 greedy (M, runtime)

**Description:** Full non-adversarial LoCoMo10 product profile on existing `locomof10c*` (or equivalent frozen) brains. **No re-ingest.** This is the only n that can be set next to Mem0 92.5 / 1540Q. SOTA 81.0% is harness SC+gap-fill — report product separately.

**Acceptance:**
- [ ] n=1540 (or documented skip), product greedy, Wilson CI, McNemar vs prior product if one exists.
- [ ] Slice-report + taxonomy.
- [ ] Manifest: models, k, p50 retrieve.

**Verification:** `./locomo.sh evaluate` + `compare` + `slice-report`; ledger only if `status=ok` (`benchmarks/AGENTS.md`).

**Dependencies:** Checkpoints 1–4 preferred so we do not burn 1540Q on gold-fitted aliases. **Scope:** M (runtime).

#### Task 5.2 — LongMemEval-S product (M, runtime)

**Description:** Protocol `09-longmemeval-protocol.md`. n=500 is the Mem0 94.4 bar. Do not quote n=1. Per-type breakdown especially `knowledge-update`.

**Acceptance:**
- [ ] Official LME judge prompts; session recall secondary.
- [ ] Extra-item vs miss split on knowledge-update.

**Verification:** `./longmemeval.sh evaluate --variant s` then `report`.

**Dependencies:** Phase 1 (current-truth on passages). **Scope:** M (runtime). New LME brains are allowed; do not mutate LoCoMo/BEAM published brains.

#### Task 5.3 — BEAM 1M / 10M product only on complete ingest (M, runtime)

**Description:** Evaluate-only on `beam1m1clean` / `beam10m1clean` if ingest completeness ≥95%. Do not start 10M ingest from this plan. n=20 remains underpowered vs Mem0 700Q/200Q (Q6). Report ability means, especially EO/temporal/KU/contradiction.

**Acceptance:**
- [ ] Completeness in report.
- [ ] No wipe of live eval brains.

**Verification:** `./beam.sh evaluate --size 1M --sample 1 --brain beam1m1clean --skip-ingest`

**Dependencies:** Checkpoint 2, ingest completeness. **Scope:** M (runtime).

**Checkpoint 5.** Three product numbers with n, CI, flags, completeness. Compare to Mem0 dashboard **only** with the mismatch table from 0.1. If LoCoMo10 product is still ~81% greedy, the remaining gap is **generation/FILTERED at the reader**, not another retrieve LLM.

---

### Dependency graph

```
0.1 → 0.2 / 0.3
         ↓
   1.1 → 1.2 → 1.3     → Checkpoint 1
         ↓
   2.1 → 2.2 / 2.3     → Checkpoint 2 (complete BEAM 100K)
         ↓
   3.1 → 3.2 / 3.3     → Checkpoint 3 (frozen LoCoMo conv-26)
         ↓
   4.1 → 4.2           → Checkpoint 4 (LME 20Q diagnostic)
         ↓
   5.1 / 5.2 / 5.3     → Checkpoint 5 (Mem0-scale n)
```

Phase 1 and 2.1 can overlap after 1.1. Phase 5.2 needs Phase 1; 5.3 needs Checkpoint 2; 5.1 should wait for de-fit (3.1) so full-10 does not inherit conv-26 aliases.

---

## Risks

| Risk | Impact | Detection |
| --- | --- | --- |
| Recency on passages hurts LoCoMo cat2 event **localization** (older session is the gold) | High | Cat2 passage EvR; history-mode / `when did` must not apply current-truth drop (`00:89` — cat2 is localization, not supersession) |
| Session diversify steals KU slots from the latest fact | High | BEAM knowledge_update mean; keep milder λ on current-truth |
| De-fitting aliases drops conv-26 judge inside noise, misread as a regression | Medium | McNemar + refuse &lt;5–7 pp claims; EvR/taxonomy |
| Tuning on last-night 69.1% / 48/78 ingest | High | Checkpoint 0 completeness gate |
| Graph EvR A/B before stability gate | High | Task 0.3 |
| Copying `source_timestamp` into metadata on published brains | High | Forbidden; Task 1.1 is text-parse only |
| Re-introducing actor-leg supersession bug | High | `tests/test_event_hub_invalidation.py` |
| Sufficiency retry or max_passages=16 blows p50 past 1 s | Medium | `profile_stages`; ADR-006 wins vs a few-point judge wiggle |
| Reader still adds earrings / extra list items | Medium | Taxonomy present_but_unused at 100% EvR → stop retrieve work; harness FILTERED only |
| Quoting Mem0 92.5 as if paper `2504.19413` | High | Task 0.1 mismatch table |
| CONCEPT merge or retrieve LLM smuggled as “just a rerank” | High | Code review: no `llm_adapter` on context; `INGEST_CONCEPT_SOFT_MERGE` false |

---

## What this plan will not do

- Enable CONCEPT merge or lightweight-as-default.
- Put an LLM (rerank, decompose, contradiction judge, graph token) on `/retrieve/context`.
- Mutate published eval brains or backfill `invalid_at` on them.
- Treat last-night throwaway numbers, n=1 LME, or incomplete BEAM ingest as ledger baselines.
- Claim Mem0-beating from a single conv-26 run.
