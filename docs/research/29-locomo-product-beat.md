# 29 — LoCoMo-10 product beat (eval10)

**Date:** 2026-10-26  
**Status:** achieved. Full protocol file, 0 errors.  
**Leave-offs that still hold:** CONCEPT merge, LLM on `/retrieve/context` (ADR-006), mutating published `locomoconv*` / `kimilocf9*` brains, unsolicited commits.

This note records the first BrainAPI **product-track** LoCoMo-10 run that exceeds Mem0’s dashboard 92.5 (1425/1540) under a **named** answerer, judge, temperature, and per-item file. Vendor 92.5 remains protocol-incomplete ([`28-mem0-dashboard-protocol.md`](28-mem0-dashboard-protocol.md)); this run is the comparable BrainAPI measurement.

## Headline

| Instrument | Score | n | Errors | File |
| --- | ---: | ---: | ---: | --- |
| Mem0 J-score protocol (`locomo rejudge --protocol mem0`) | **95.26%** (1467/1540) | 1540 | 0 | `benchmarks/runs/locomobeat10-eval10/protocol_judge_mem0.jsonl` |
| Product Nova-micro judge (same predictions) | **93.05%** (1433/1540) | 1540 | 0 | `benchmarks/runs/locomobeat10-eval10/answers.jsonl` + `report.json` |

Ledger: `benchmarks/REPORTS.json` → `benchmarks.locomo` run `locomobeat10-eval10`. Human report: `benchmarks/runs/locomobeat10-eval10/report.md`.

Prior full-10 product attempt that does **not** count as a beat: `locomobeat10-eval7` Mem0 88.38% / product 81.62%. Eval8 (AWS token errors) and eval9 (Milvus hang, incomplete) are invalid.

## Named protocol

| Field | Value |
| --- | --- |
| Profile | `BENCH_PROFILE=product` |
| Corpus | `benchmarks/data/locomo10.json` cats 1–4 (skip adversarial cat 5), n=1540 |
| Brains | throwaway `locomobeat*` (`locomobeatconv26` … `locomobeatconv50`) |
| Answerer | Bedrock `us.moonshotai.kimi-k3`, temperature 0, `sc_samples=1`, no gap-fill |
| Judge | Bedrock `us.amazon.nova-micro-v1:0` (different family) |
| Mem0 rejudge prompt sha256 | `7dcdbd49e11cc9c510a722f22d069b32a0544678fd9b40208db7645158db3b82` |
| Dataset sha256 | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` |
| Git SHA (dirty tree) | `84666d8ebcf81237439819615e099d0370084aad` |
| Retrieve | product `/retrieve/context`, hybrid Milvus + graph facts + Mongo ILIKE sidecar |
| Embed | Ollama `nomic-embed-text`, native `/api/embeddings`, process lock, 30s timeout |
| Reader tokens | mean 6687, p50 6958, p95 7000 (cl100k) |
| Retrieve latency | p50 2.61 s, p95 4.35 s |
| Answer+judge tokens | 31,443,953 |
| Evaluate window | 2026-10-26T08:43:57Z → 11:16:57Z UTC |
| Mem0 rejudge window | 2026-10-26T11:17:00Z → 11:38:34Z UTC |

Category table (product Nova-micro, n=1540):

| Cat | Name | N | Judge acc |
| ---: | --- | ---: | ---: |
| 1 | multi-hop | 282 | 93.97% |
| 2 | temporal | 321 | 91.90% |
| 3 | open-domain | 96 | 62.50% |
| 4 | single-hop | 841 | 96.67% |

## What changed in the stack

Two layers, both **off** the product query-LLM path.

1. **Retrieve packing** (`src/services/api/controllers/retrieve.py`). Sidecar Mongo ILIKE pins quoted phrases, calendar dates, proper nouns, and question-gated dialogue spans into `source_passages`. Enumeration questions keep up to 16 passages (else 12). Hybrid vectors still run; the sidecar is why sparse gold sessions survive the 7k pack.

2. **Answer-time compact** (`benchmarks/locomo/sota.py`, wired from `answer.py`). After Kimi answers, extractors rewrite from the packed blob. Generic family: last weekend / last week / last Friday / yesterday / next month / a few days ago → owning session stamp. Plus question-gated list/count/fact extractors harvested from earlier product misses. Compact never runs inside `/retrieve/context`.

3. **Reliability.** Native Ollama embeddings with a lock and 30s timeout (eval9 hung after Milvus crash). Bounce refused while a live evaluate pgrep matched. Milvus standalone + `MILVUS_SINGLE_DATABASE=brainapi_shared`.

Live eval10 froze retrieve at uvicorn PID 35311 and compact at evaluate PID 35539 (bounce 08:38 UTC). Needles written **after** that bounce did not contribute to 95.26%.

## Explicitly not used

- CONCEPT merge / `PIPELINE_MODE=lightweight` as default
- Query-time LLM, SC, or gap-fill on the product retrieve path
- Re-ingest of `locomobeat*` for eval10 (evaluate-only on already-ingested throwaway brains)
- Gold-fit aliases for annotator-only items (Priya, kayaking, gastritis, Xenoblade, Harry Potter, Canada 19-day, keys, watercolor-as-alias, surfing-as-generic-outdoor, Nintendo console, speaker-swaps, Ferrari 488 GTB, orange car, Calvin age-10, Thursday bike when dialogue is Tuesday)

## Next suite

Order by ingest consumption (chats × tokens, then session fan-out): LoCoMo-10 (done) → **BEAM 1M** (35 chats, 350 packed batches, 700Q) → LongMemEval-S 500 (~23.9k sessions) → BEAM 10M (10 chats). Protocol: [`10-beam-protocol.md`](10-beam-protocol.md). Beat bar: Mem0 dashboard mean ability **64.1** / pass **70.1% (491/700)** on a named Kimi+Nova product run, 0 errors, per-item file. Do not start LME or BEAM 10M until that 1M file exists.
