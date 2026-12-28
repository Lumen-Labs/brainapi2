# 28 — Mem0 dashboard protocol reconstruction (Oct 2026)

**Access date:** 2026-10-23.  
**Status:** vendor-intel reconstruction. **Do not copy 92.5 / 94.4 / 64.1 / 48.6 into BrainAPI claims.**

The October 2026 product dashboard at [mem0.ai/research](https://mem0.ai/research) is **not** the 2025 paper. [arXiv 2504.19413](https://arxiv.org/abs/2504.19413) remains a single version (`2504.19413v1`, 2025-04-28). No 2026 Mem0 paper was found on arXiv under `au:Chhikara AND ti:Mem0`. The dashboard numbers come from product pages, blogs, docs, and `mem0ai/memory-benchmarks`.

**Verdict.** Dashboard LoCoMo **92.5 is UNUSABLE** for apples-to-apples until the 92.5 run’s answer model, judge model, temperature, judge prompt revision, and per-item file are the same objects. Conflicting public files already exist for the same headline.

This is conversation-QA (LoCoMo / LongMemEval / BEAM), not FrontierMemory / MemDev-Bench. Conversation-QA comparison belongs to `brainapi-naive-rag-gate` / `brainapi-locomo-quality`. Do not treat these scores as a SWE-Bench-style pass-rate multiple.

---

## Headline numbers (as published Oct 2026)

Source of the screenshot set: product research page. Matching copy also appears in the April 2026 algorithm post (updated 2026-09-28), the May 2026 temporal-reasoning post (updated 2026-09-28), [docs.mem0.ai memory-evaluation](https://docs.mem0.ai/core-concepts/memory-evaluation), [github.com/mem0ai/mem0](https://github.com/mem0ai/mem0) README, and [github.com/mem0ai/memory-benchmarks](https://github.com/mem0ai/memory-benchmarks) README.

| Suite | Dashboard score | Mean tokens | n (as labeled) |
| --- | ---: | ---: | --- |
| LoCoMo | **92.5** | 6,956 | 1,540 questions, “5 categories” |
| LongMemEval | **94.4** | 6,787 | 500 questions, 6 categories |
| BEAM 1M | **64.1** | 6,719 | 700 questions, 35 conversations |
| BEAM 10M | **48.6** | 6,914 | 200 questions, 10 conversations |

Shared constraints stated on those pages: managed **Mem0 platform** (not OSS), **single-pass** retrieval (one retrieve, one answer, no agentic loops), **top_200** budget, “same production-representative model stack” (**unnamed**), ±1 point “due to judge inconsistency.”

---

## Protocol reconstruction table

Fields left **unknown** are not filled by inference. “Harness default” is not the same as “dashboard run.”

| Field | LoCoMo 92.5 | LongMemEval 94.4 | BEAM 1M 64.1 | BEAM 10M 48.6 |
| --- | --- | --- | --- | --- |
| **Usable vs BrainAPI?** | **UNUSABLE** | **UNUSABLE** | **UNUSABLE** as a % comparable to LoCoMo J | **UNUSABLE** as a % comparable to LoCoMo J |
| **n** | 1,540 scored (cats 1–4). 282+321+96+841. Harness excludes cat 5 (446 adversarial). Dashboard label “5 categories” is a UI count, not five scored groups. | 500. Type counts 70+56+30+78+133+133. | 700 (70×10 abilities). 35 chats at 1M in upstream BEAM. | 200 (20×10). 10 chats at 10M in upstream BEAM. |
| **Corpus** | LoCoMo-10, 10 dialogues, cats 1–4. | **Unknown S vs M vs oracle.** Harness default file is `longmemeval_s_cleaned.json`. GitHub issue [#19](https://github.com/mem0ai/memory-benchmarks/issues/19) (open, 2026-07-07) asks which variant the published score used; unanswered. | BEAM 1M bucket. | BEAM 10M bucket. |
| **Memory contents** | Platform v3: ADD-only extracted NL facts + entity graph + temporal metadata. Exact memories for the 92.5 run **not published**. | Same class of store. Exact memories **not published**. | Same. | Same. |
| **Who writes memory** | Platform extraction LLM. Product pages do not name it. OSS harness default for *self-hosted* extraction is `gpt-4o-mini`; that is **not** claimed for the platform score. | Same unknown platform extractor. | Same. | Same. |
| **Answer model** | **Conflict.** Oct 2026 library page says “gpt-4o answerer and judge by harness default.” Current `benchmarks/locomo/run.py` defaults `--answerer-model gpt-5`. Committed platform JSON is `gpt-5` / Azure but scores **91.56%**, not 92.5. Product copy: unnamed “production-representative model stack.” | Committed platform JSON: `generation_model: gpt-5` at **93.4%**, not 94.4. Dashboard 94.4 run: **unknown**. | **Unknown.** Same unnamed stack. | **Unknown.** |
| **Judge** | **LLM-judge, not F1.** Harness: binary CORRECT/WRONG J-score, cats 1–4. 92.5 arithmetic is 1425/1540 in the eval README. Judge prompt is lenient (partial credit, 14-day date window). Whether 92.5 used `--with-evidence` is **unknown** (committed April file has `with_evidence: false`). | LLM yes/no-style PASS/FAIL in committed JSON. Official LongMemEval prompts vs Mem0 prompts: **not compared here**. 94.4 = 472/500 in README. | LLM judge. Headline **64.1 is average score (0.641), not pass rate.** Pass rate at top_200 is **70.1% (491/700)**. | Headline **48.6 is average score (0.486).** Pass rate **50.5% (101/200)**. |
| **Temperature** | **Unknown for 92.5.** Harness `generate()` default is `temperature=0`, but gpt-5/o-series **omit** the parameter (API default 1). 2025 paper was T=0 with gpt-4o-mini. | Same unknown. Committed April JSON used gpt-5. | Unknown. | Unknown. |
| **Attempts / runs** | Single published point. ±1 judge CI only. Not 10-run ±1σ like the paper. | Single point. | Single point. | Single point. n=200 sampling margin is large (~±7 pp at 48.6%, vendor’s own library page). |
| **Mean tokens: retrieve vs ingest?** | **Retrieve-time / per query / per retrieval call.** Explicitly contrasted with the paper’s *per-conversation* store size (~26k full-context). Ingest tokens are **not** this number. Tokenizer, whether the figure is answerer `prompt_tokens` only, and whether judge tokens are included: **unknown**. Committed LoCoMo JSON has **no** token fields. | Same: retrieve-time, 6,787. | Same: 6,719. | Same: 6,914. |
| **top-k** | Stated top_200 for the 92.5 headline. README also lists top_50 = 91.8% (1414/1540). Category table in README is **avg across top_10/20/50/200** (91.2 / 91.3 / 72.7 / 92.0) — **not** the dashboard bars. | top_200 = 94.4 (472/500); top_50 = 94.8 (474/500). Deeper retrieval is not monotonically better (multi-session 93.2% @50 vs 88.0% @200). | top_200. | top_200. |
| **Category mapping vs LoCoMo 1–4** | Dashboard Single hop 94.6 → **cat 4** (841). Multi-hop 95.4 → **cat 1** (282). Open-domain 82.3 → **cat 3** (96). Temporal 92.5 → **cat 2** (321). Chart label “Open-domain Temporal” is two adjacent series, not a fifth type. **Cat 5 adversarial excluded.** | Not LoCoMo cats. Six LME types as in the screenshot. | Ten BEAM abilities. Screenshot omitted **temporal_reasoning 61.8** (docs/README include it). | Ten abilities including Temporal 16.3. |
| **Blog vs paper vs dashboard URL** | Paper: 66.88 / 68.44 J, gpt-4o-mini family, T=0, 10 runs. Dashboard: [mem0.ai/research](https://mem0.ai/research). Algorithm post: [mem0.ai/blog/mem0-the-token-efficient-memory-algorithm](https://mem0.ai/blog/mem0-the-token-efficient-memory-algorithm) (2026-04-16, updated 2026-09-28). Temporal update: [mem0.ai/blog/the-token-efficient-memory-algorithm-now-has-temporal-reasoning](https://mem0.ai/blog/the-token-efficient-memory-algorithm-now-has-temporal-reasoning) (2026-05-14, updated 2026-09-28). Docs: [docs.mem0.ai/core-concepts/memory-evaluation](https://docs.mem0.ai/core-concepts/memory-evaluation). Eval repo: [github.com/mem0ai/memory-benchmarks](https://github.com/mem0ai/memory-benchmarks). | Same URLs. 09-longmemeval-protocol.md already listed “Mem0 (2026 blog) ~94.4.” | Same. Caption: “The only benchmark at production context scale.” | Same. Caption: weakest at 10M are temporal and event ordering. |
| **Checked-in result file** | `results/platform/locomo_results.json` timestamp `20260406_170942`, project `locomo-v3-run`, **gpt-5 / gpt-5 / Azure**, 1410/1540 = **91.56%**, cats 93.26 / 92.83 / 76.04 / 92.27. **This is the April 91.6 run, not 92.5.** No 1425/1540 file found. | `results/platform/longmemeval_results.json` timestamp `20260406_101243`, project `longmem-v3`, **gpt-5**, 467/500 = **93.4%**. **This is the April 93.4 run, not 94.4.** | README tables only for 64.1 / 70.1. Per-item JSON exists (`beam_1m_results.json`); metadata not re-parsed in this note beyond README. | Same. |

---

## What 92.5 is (and is not)

**Is:** vendor LLM-as-judge accuracy on LoCoMo cats 1–4, platform v3, top_200, single-pass, reported as 1425/1540 on the eval README. Not F1/BLEU.

**Is not:** the 2025 paper (66.88 / 68.44). Not a question-weighted mean of the dashboard bars 94.6 / 95.4 / 82.3 / 92.5 (those integers sum near 1440/1540 ≈ 93.5%, not 92.5). Not the committed `locomo_results.json`. Not an OSS SDK number (pages say proprietary platform optimizations).

**Old vs new algorithm (same vendor, still not the paper):**

| Source | LoCoMo | LongMemEval |
| --- | ---: | ---: |
| Paper 2504.19413 (2025) | 66.88 / 68.44 J | not the dashboard suite |
| Changelog / May post “April algorithm” | 91.6 | 93.4 |
| Committed platform JSON (2026-04-06) | 91.56 (1410/1540) | 93.4 (467/500) |
| Dashboard / README after May temporal update | **92.5 (1425/1540)** | **94.4 (472/500)** |
| May post “April → updated” | 91.6 → 92.5 | 93.4 → 94.4 |

April blog body was later updated (2026-09-28) to show 92.5 as “new algorithm” vs old 71.4, with caption “Biggest gains on temporal (+29.3) and multi-hop (+25.2).” The May post instead attributes +0.9 LoCoMo / +1.0 LongMemEval to Temporal Reasoning + Memory Decay on top of April 91.6 / 93.4. **Do not treat +29.3 as a BrainAPI delta.** It is a vendor old-algorithm vs new-algorithm gap under their judge.

OSS LongMemEval with GPT-5 answerer/judge and GPT-5 extraction is **91.0%**, not 94.4. That gap is stated as platform vs OSS.

---

## LoCoMo category map (harness, not dashboard chrome)

From `benchmarks/locomo/prompts.py`:

| LoCoMo cat | Name | n | Dashboard bar (May/blog) | Committed JSON 2026-04-06 |
| ---: | --- | ---: | ---: | ---: |
| 1 | multi-hop | 282 | 95.4 | 93.26 (263/282) |
| 2 | temporal | 321 | 92.5 | 92.83 (298/321) |
| 3 | open-domain | 96 | 82.3 | 76.04 (73/96) |
| 4 | single-hop | 841 | 94.6 | 92.27 (776/841) |
| 5 | adversarial | 446 | excluded | excluded |

Judge prompt (same file): 1-of-N list items counts CORRECT; paraphrases CORRECT; extra detail CORRECT; dates within 14 days CORRECT. That is a different grader than a strict gold-lemma judge. BrainAPI SOTA LoCoMo is also LLM-judge, but **not this prompt**.

---

## LongMemEval dashboard vs committed file

| Type | Dashboard / README top_200 | Committed JSON 2026-04-06 |
| --- | ---: | ---: |
| Overall | 94.4 (472/500) | 93.4 (467/500) |
| single-session-user | 98.6 (69/70) | 97.14 (68/70) |
| single-session-assistant | 98.2 (55/56) | 100.0 (56/56) |
| single-session-preference | 96.7 (29/30) | 96.67 (29/30) |
| knowledge-update | 93.6 (73/78) | 96.15 (75/78) |
| temporal-reasoning | 97.0 (129/133) | 93.23 (124/133) |
| multi-session | 88.0 (117/133) | 86.47 (115/133) |

May post: knowledge-update **regressed** 96.2 → 93.6 and assistant 100 → 98.2 when temporal reasoning shipped. Dashboard 94.4 is that later point, not the JSON in the repo.

Abstention is not a separate published row. Whether `_abs` items sit inside the 500 is **unknown** from the dashboard; the six-type counts already sum to 500.

---

## BEAM (do not quote 64.1 as a LoCoMo-like accuracy)

| Bucket | Dashboard overall | README pass rate | README avg score | Mean tokens |
| --- | ---: | ---: | ---: | ---: |
| 1M | 64.1 | 70.1% (491/700) | **0.641** | 6,719 |
| 10M | 48.6 | 50.5% (101/200) | **0.486** | 6,914 |

1M bars on the screenshot (avg score ×100): Preference 88.3, Instruction 85.2, Info extract 70.0, Knowledge update 65.0, Multi-session 65.2, Summarization 63.5, Event ordering 53.6, Abstention 52.5, Contradiction 35.7. Docs add **temporal_reasoning 61.8**.

10M bars match the screenshot: Preference 90.4, Instruction 82.5, Info extract 56.3, Knowledge update 75.0, Multi-session 26.1, Summarization 46.9, Temporal 16.3, Event ordering 20.2, Abstention 40.0, Contradiction 32.5.

Conversation counts (35 / 10) match upstream BEAM dataset stats, not Mem0’s README line “100 conversations per size bucket” (that line is the full BEAM mix).

---

## Mean tokens

Every suite sits in a ~6,719–6,956 band. Vendor text calls this **average tokens per query / per retrieval call**, vs full-context 25,000+. GitHub mem0 README also lists retrieve p50 latency (LoCoMo 0.88s, LME 1.09s, BEAM 1M 1.00s, BEAM 10M 1.05s).

This is **not** ingest cost and **not** comparable to BrainAPI ingest multipliers. A MemoryTax-style retrieve ledger is the right BrainAPI analogue (`brainapi-memory-budget`), not this headline.

---

## Unknown (do not invent)

- Answer + judge model **of the 92.5 / 94.4 snapshot** (gpt-4o vs gpt-5 vs unnamed stack).
- Temperature of that snapshot.
- Platform extraction model and embedder for that snapshot.
- LongMemEval **S vs M vs oracle** for 94.4 (harness default is S; issue #19 unanswered).
- Whether judge saw evidence (`--with-evidence`).
- Tokenizer and exact token formula (memories only vs full answerer prompt vs +judge).
- Number of independent runs for 92.5 (paper used 10; dashboard is a point).
- Per-item file for 1425/1540 and 472/500 (not the 2026-04-06 JSON).
- How dashboard category percents are aggregated (they do not question-weight to 92.5).
- Whether OSS can reproduce 92.5 (pages say no).

---

## BrainAPI mapping

| Mem0 surface | BrainAPI surface | What to do |
| --- | --- | --- |
| LoCoMo 92.5 J, cats 1–4, platform, ~7k retrieve tokens | `benchmarks/locomo/` full-10, dual product/SOTA profiles | Do not put 92.5 in `08` or `13` as a peer. Need matched answerer, matched judge prompt, matched top-k, paired McNemar. |
| LongMemEval 94.4 | `benchmarks/longmemeval/` | Keep `09`’s “~94.4 proprietary stack” caveat; add S/M unknown + April JSON 93.4 vs dashboard 94.4. |
| BEAM 1M/10M | `benchmarks/beam/` | Quote pass rate and avg score separately. 10M temporal/event-ordering weakness is the honest vendor admission. |
| ADD-only facts + entity boost | graph facts + passages | Architecture comparison only; not a score. |
| Coding-agent / trajectory memory | FrontierMemory | Out of scope here (`brainapi-frontiermemory`). |

Paper-era Mem0 in `08` (**66.88 / 68.44**, gpt-4o-mini, T=0) stays the **only** protocol-complete Mem0 LoCoMo row. Dashboard 92.5 does not replace it until the unknown fields above are filled from a single run artifact.

---

## Sources

- [Mem0 Research dashboard](https://mem0.ai/research)
- [Introducing The Token-Efficient Memory Algorithm](https://mem0.ai/blog/mem0-the-token-efficient-memory-algorithm) (2026-04-16, updated 2026-09-28)
- [The Token-Efficient Memory Algorithm Now Has Temporal Reasoning](https://mem0.ai/blog/the-token-efficient-memory-algorithm-now-has-temporal-reasoning) (2026-05-14, updated 2026-09-28)
- [State of AI Agent Memory 2026](https://mem0.ai/blog/state-of-ai-agent-memory-2026) (2026-04-01, updated 2026-10-10)
- [How to Read Memory Benchmarks](https://mem0.ai/library/agent-memory/how-to-read-memory-benchmarks) (2026-10-08)
- [Memory Evaluation docs](https://docs.mem0.ai/core-concepts/memory-evaluation)
- [mem0ai/memory-benchmarks](https://github.com/mem0ai/memory-benchmarks) README, `benchmarks/locomo/run.py`, `benchmarks/locomo/prompts.py`, `benchmarks/common/llm_client.py`, `benchmarks/longmemeval/run.py`
- [results/platform/locomo_results.json](https://github.com/mem0ai/memory-benchmarks/blob/main/results/platform/locomo_results.json) (2026-04-06, 91.56%, gpt-5/Azure)
- [results/platform/longmemeval_results.json](https://github.com/mem0ai/memory-benchmarks/blob/main/results/platform/longmemeval_results.json) (2026-04-06, 93.4%, gpt-5)
- [mem0ai/mem0 README](https://github.com/mem0ai/mem0)
- [arXiv 2504.19413v1](https://arxiv.org/abs/2504.19413) (2025-04-28); no later Mem0 paper found 2026-10-23
- [memory-benchmarks#19](https://github.com/mem0ai/memory-benchmarks/issues/19) (LongMemEval S/M/oracle unanswered)
- Upstream BEAM chat counts: [mohammadtavakoli78/BEAM](https://github.com/mohammadtavakoli78/BEAM) (1M: 35 chats, 10M: 10 chats)
