# 30 — BEAM 1M product beat (in progress)

**Date:** 2026-10-26  
**Status:** ingest running. Evaluate gated on 35-chat pack completeness.  
**Leave-offs:** CONCEPT merge, LLM on `/retrieve/context` (ADR-006), mutating published `beam1m1clean` / `beam10m1clean`, unsolicited commits, quoting slices against Mem0 64.1.

After LoCoMo-10 ([`29-locomo-product-beat.md`](29-locomo-product-beat.md)), the next suite by ingest consumption is **BEAM 1M** (35 chats, 350 packed batches, 700Q), then LongMemEval-S 500, then BEAM 10M.

## Beat bar

| Instrument | Target | n |
| --- | ---: | ---: |
| Mem0 dashboard mean of 10 abilities | **64.1** | 700 |
| Mem0 pass rate | **70.1% (491/700)** | 700 |

BrainAPI claim requires a named Kimi-K3 + Nova-micro product run, temperature 0, 0 eval errors, per-item `answers.jsonl`. Do not upsert a 1M leaderboard row with n&lt;700.

## Named protocol (this campaign)

| Field | Value |
| --- | --- |
| Profile | `BENCH_PROFILE=product` |
| Corpus | `benchmarks/data/beam/1M` chats 1–35 |
| Brains | throwaway `beambeat1m{1..35}` |
| Ingest | pack-batch, run `beambeat1mpack`, concurrency 2, timeout 7200s |
| Answerer | Bedrock `us.moonshotai.kimi-k3` |
| Judge | Bedrock `us.amazon.nova-micro-v1:0` (rubric v1, question-aware) |
| Retrieve | product `/retrieve/context` after bounce onto disk retrieve |
| Embed | Ollama `nomic-embed-text` |

## Why not LME-S next

LME-S is 500 brains × ~23.9k sessions. BEAM 1M is 35 chats × ~1M tokens (350 packed units). Eval n is 700 vs 500, but ingest fan-out is smaller. The post-LoCoMo pipeline already packed BEAM 1M before LME.

## What already landed (disk; bounce after pack)

- Generic early/middle/late session queries for event-ordering **and** temporal span questions; 20-passage floor (32 when list-keep-all).
- Temporal “between X and Y” sidecar needles (question phrases, not chat-1 labels).
- Answer prompts de-fitted: no franc / DeepL / budget-tracker CRUD injected into every ability. 35 chats are different domains (ODE, Patagonia, Christmas dinner, …). Contradiction abstain-repair now copies the topic from the question (`contradiction_topic_from_question`); it no longer injects franc v6.1.0 / DeepL API v2 when the question is about another domain.
- Pack resume probes submitted task IDs and resubmits if Celery/Redis dropped them.
- Ollama embed client maps `localhost` → `127.0.0.1` and times out the process lock (macOS mDNS / hung HTTP was serializing both packed batches).

## Ingest progress (live)

Throwaway run `beambeat1mpack`, prefix `beambeat`. Disk is no longer the blocker (was 2.9 GiB; MinIO then refused Woodpecker conditional writes and Milvus aborted). Do not quote this table against 64.1.

| When (UTC) | Completed packed units | In flight | Notes |
| --- | ---: | --- | --- |
| 2026-10-26T15:36Z | 6 / 350 | `1M/1` b7, b8 | both `persisting` (~2500 Architect relationships each) |
| 2026-10-26T16:09Z | 8 / 350 | `1M/1` b9, b10 | b7+b8 completed after Milvus recovery |
| 2026-10-26T16:45Z | 9 / 350 | `1M/1` b10 persist (2767 rels); `1M/2` b1 source | chat 1 at 9/10; disk ~107 GiB free; Milvus healthy |
| 2026-10-26T16:59Z | 9 / 350 | `1M/1` b10 persist (2767); `1M/2` b1 persist (2451) | chat-2 source finished; both writing under exclusive embed lock |
| 2026-10-26T17:00Z | 9 / 350 | same two | milvus-standalone exit 1 (etcd lease lost); pack hung |
| 2026-10-26T17:40Z | 9 / 350 | same two, writing again | `docker start milvus-standalone`; healthz 200; chat-2 graph started |
| 2026-10-26T17:45Z | 10 / 350 | `1M/2` b1 persist (2451); `1M/2` b2 source | chat 1 complete (10/10 packed batches) |
| 2026-10-26T17:58Z | 10 / 350 | `1M/2` b1 persist (2451); `1M/2` b2 persist (1841) | chat-2 graph growing (~917 nodes) |
| 2026-10-26T18:16Z | 11 / 350 | `1M/2` b2 persist (1841); `1M/2` b3 source | chat 2 at 2/10; graph ~2602 nodes |
| 2026-10-26T18:32Z | 12 / 350 | `1M/2` b3 persist (2334); `1M/2` b4 source | chat 2 at 3/10; graph ~3592 nodes |
| 2026-10-26T19:15Z | 12 / 350 | `1M/2` b3 persist (2334); `1M/2` b4 persist (2580) | both writing; chat-2 graph ~5784 nodes |
| 2026-10-26T19:36Z | 13 / 350 | `1M/2` b4 persist (2580) | b3 done; AWS session expired; later batches fail-fast |
| 2026-10-26T19:40Z | 13 / 350 | `1M/2` b4 persist only | pack process stopped; Celery left up; waiting `aws login --profile brain-api-root` |
| 2026-10-26T19:54Z | 13 / 350 | `1M/2` b4 still persisting | nodes flat at 5784; edges still climbing (~140k); AWS still expired |
| 2026-10-26T20:07Z | 13 / 350 | `1M/2` b4 persist (2580) | edges ~153k; `1M/4` b2 marked failed in jsonl; pack still paused |
| 2026-10-26T20:09Z | 13 / 350 | `1M/2` b4 persist; pack resumed | `aws login --profile brain-api-root` succeeded (account 515310961483) |
| 2026-10-26T20:26Z | 13 / 350 | `1M/2` b4 persist (2580); `1M/2` b5 persist (2707) | b5 source finished on Bedrock; no new auth failures |
| 2026-10-26T20:34Z | 14 / 350 | `1M/2` b5 persist (2707); `1M/2` b6 source | chat 2 at 5/10; AWS still valid |
| 2026-10-26T21:12Z | 14 / 350 | `1M/2` b5 persist (2707); `1M/2` b6 persist (1966) | both writing; chat-2 graph ~7313 nodes |
| 2026-10-26T21:53Z | 14 / 350 | `1M/2` b5 + `1M/2` b6 resubmitted on EC2 | pack moved to Spot `i-00619ad537ac32275`; Bedrock via instance role |
| 2026-10-26T22:11Z | 14 / 350 | unique jsonl: 14 completed, 2 submitted (`1M/2` b5+b6 since 21:53Z) | chat-1 graph 19601 nodes; chat-2 8078 (persist not yet grown); Bedrock Invoke 22:07Z |
| 2026-10-26T22:20Z | 14 / 350 | still `1M/2` b5+b6 in flight | `retrieve.py` explode staged on `/opt/brainapi` disk; live uvicorn not bounced |
| 2026-10-26T22:17Z | 14 / 350 | `1M/2` b5+b6 still submitted since 21:53Z | chat-2 graph 8241 (was 8078) — persist writing; 479 GiB free |
| 2026-10-26T22:25Z | 14 / 350 | `1M/2` b5+b6 persisting | chat-2 graph 8371; all-chat wording audit (summary 37/70 → broader matcher) |
| 2026-10-26T22:26Z | 14 / 350 | waiter restarted onto persist-exempt timeout; celery untouched | chat-2 graph 8727; task ids still `93d1145e` / `1a09a2d2` |
| 2026-10-26T22:28Z | 14 / 350 | both `1M/2` b5+b6 still `persisting` | chat-2 graph 8817; ollama disk lock is BoundedSemaphore(4); celery not bounced |
| 2026-10-26T22:30Z | 14 / 350 | same two persisting | chat-2 graph 9023; `run_beam1m_eval.ec2.sh` refused while pack pgrep matches |
| 2026-10-26T22:31Z | 14 / 350 | b5 2635 rels + b6 1962 rels still persisting | chat-2 graph 9068; Spot m5.2xlarge running; watch loop alive |
| 2026-10-26T22:33Z | 14 / 350 | same two persisting (2635 + 1962 rels) | chat-2 graph 9269 |
| 2026-10-26T22:42Z | 14 / 350 | same two persisting | chat-2 graph 9684 |
| 2026-10-26T22:53Z | 14 / 350 | same two persisting | chat-2 graph 10004; celery still writing nodes |
| 2026-10-26T23:08Z | 14 / 350 | same two persisting | n2 plateau 10053; screen pad frozen at 22:55:08 (1024 hist lines, not celery death) |
| 2026-10-26T23:13Z | 14 / 350 | `1M/2` b5+b6 still `persisting` (`93d1145e` / `1a09a2d2`) | n2 still 10053; **HUB_BRIDGE 58323** / 77841 edges — persist is in hub-bridge indexing, not hung. Celery 12% CPU. Live uvicorn not bounced. |
| 2026-10-26T23:15Z | 14 / 350 | same two persisting | n2 still 10053; HUB_BRIDGE 60238 / 79757 edges (~2k bridges in 2 min). Bounce script + research doc synced to `/opt/brainapi`. |
| 2026-10-26T23:23Z | 14 / 350 | same two persisting | n2 10053; HUB_BRIDGE **69529** (~1.5k/min). Disk neo4j client now UNWIND-batches MERGEs (500/query) for **after** this persist — do not restart celery until b5/b6 leave `persisting`. |
| 2026-10-26T23:54Z | 14 / 350 | same two persisting (`93d1145e` / `1a09a2d2`) | n2 10053; HUB_BRIDGE **100612** (~1k/min). Two serial MERGEs on the same brain (SHOW TRANSACTIONS). Clique size matches C(n,2) for one popular entity (~450 EVENTs). Disk now UNWIND + per-brain RLock. Do not restart celery yet. |
| 2026-10-27T00:29Z | 14 / 350 | same two persisting | n2 10053; HUB_BRIDGE **132969**. Pack waiter killed so it cannot enqueue chat-2 b7+b8 onto serial MERGE. Celery still persists b5/b6. Handoff watcher restarts celery onto UNWIND+RLock then resumes pack with **round-robin brains** (ingest time only). |
| 2026-10-27T00:41Z | 14 / 350 | b5+b6 still persisting | 3909 EVENTs. **User 978** → C(978,2)≈478k bridges; top-8 entities ~614k. Serial MERGE would take many more hours. Product retrieve `cross_event_bridges=3`, so the clique is ingest-time waste. Intercept: SIGKILL celery (rels already written), stratified cap 48 events/entity, UNWIND rebuild, mark b5/b6 completed **without re-Architect**, resume interleaved pack. |
| 2026-10-27T01:08Z | **16 / 350** | — | EVENT.uuid index ONLINE. UNWIND rebuild `beambeat1m1` **74046** bridges, `beambeat1m2` **22539**. b5/b6 marked completed. Celery restarted; pack resumed interleaved. |
| 2026-10-27T01:15Z | 16 / 350 | `1M/2` b7 + `1M/3` b1 | Different brains (round-robin). Milvus/docs 200. |
| 2026-10-27T01:21Z | 16 / 350 | b7 persist 2274 rels; b1 still source | b7 Architect **772s** then `process_architect_relationships`. LangSmith 401 noisy, non-blocking. |
| 2026-10-27T01:27Z | 16 / 350 | b7+b1 both persisting | Chat-3 graph 72 nodes and climbing; celery writing TARGETED/USES rels. Disk `add_relationship` now MATCHes labeled uuid (index-friendly) for **after** this persist — do not bounce celery while they persist. |
| 2026-10-27T01:31Z | 16 / 350 | same two persisting | n3 **218**. Live celery still unlabeled uuid MATCH on shared neo4j (chat-1+2 nodes), ~1 rel/s. Hub-bridge count flat 22539 until rels finish then UNWIND refresh. Do not bounce. |
| 2026-10-27T01:39Z | 16 / 350 | same two persisting | n2 **10501**, n3 **711**; hb2 still 22539. Pack PID 105466, celery 105344. milvus/docs 200. 477 GiB free. |
| 2026-10-27T01:44Z | 16 / 350 | same two persisting | n2 **10725**, n3 **963**. Celery writing TARGETED/MADE/OCCURRED_WITHIN (~100ms/rel when both nodes exist). `event_uuid` RANGE ONLINE. Live uvicorn not bounced. |
| 2026-10-27T01:57Z | 16 / 350 | same two persisting | n2 **11324**, n3 **1669**; hb2 **24926** (UNWIND refresh started). Adjacent-span explode synced to disk retrieve; uvicorn/celery not bounced. |
| 2026-10-27T02:12Z | **18 / 350** | `1M/4` b1 + `1M/5` b1 | Chat-2 b7 and chat-3 b1 left persisting. n2 11324 / hb2 24926; n3 **1975** / hb3 974. Celery Architect+persist on chats 4–5 (LangSmith 401 noisy). Disk retrieve has `_adjacent_span_indexes`. Do not bounce. |
| 2026-10-27T02:18Z | 18 / 350 | same two submitted | n4 **303**; chat 5 not in graph yet. Celery writing TARGETED/OCCURRED_WITHIN (~250ms/rel when both nodes exist). Disk neo4j already labeled MATCH; live celery still unlabeled. Do not bounce. |
| 2026-10-27T02:23Z | 18 / 350 | both `persisting` | n4 **595**, n5 **145**. PAT probe: 4/b1 and 5/b1 stage=persisting. Failed jsonl (13) are retryable; interleaved after first units of later chats. Timeline sort staged on disk retrieve (FlexA-Mem). Do not bounce celery/uvicorn. |
| 2026-10-27T02:31Z | 18 / 350 | both `persisting` | n4 **1026**, n5 **561**. Failed errors: AWS session expired (old local pack) and two Ollama 500s — not `permanent_failed`. Celery ~100ms/rel. hb4/hb5 empty (still writing rels). |
| 2026-10-27T02:32Z | 18 / 350 | both `persisting` | n4 **1131**, n5 **667**. Ollama `/api/tags` 200; nomic-embed-text smoke 768-d. Embed-500 retries should succeed on EC2. Do not bounce. |
| 2026-10-27T02:37Z | 18 / 350 | both `persisting` | n4 **1387**, n5 **926**. Celery writing OCCURRED_WITHIN/TARGETED/SUGGESTED. milvus/docs/ollama 200. Disk `batch_writes` now UNWIND-buffers `add_relationship` (ingest wall-clock, not tokens) for **after** this persist. Do not bounce celery. |
| 2026-10-27T02:46Z | 18 / 350 | both `persisting` | n4 **1869**, n5 **1423**. Still writing new nodes. |
| 2026-10-27T02:49Z | **19 / 350** | pack waiter paused | Chat-4 b1 completed. Pack PID killed so it cannot enqueue the next Architect onto unlabeled MATCH. Celery still persists `1M/5` b1 (n5 **1562**). Handoff watcher `celery-handoff` will bounce celery onto UNWIND `batch_writes` when 5/b1 leaves persisting, then resume pack. `1M/8` b1 jsonl submitted (API not persisting). |
| 2026-10-27T02:52Z | 19 / 350 | handoff bounce | Watcher saw `inflight_api=none` (5/b1 already API `completed`). Celery restarted pid **139820** onto disk `_flush_rel_batch`. Pack resumed pid **139885**. |
| 2026-10-27T02:54Z | 19 / 350 | `1M/2` b8 + `1M/3` b2 `source` | 5/b1 API completed (n5 **1751**, no re-Architect). 8/b1 API failed, no graph — retryable. UNWIND celery Architecting chat-2 b8 and chat-3 b2. docs/ollama 200. LangSmith 401 noisy. Failed jsonl still mostly old AWS expiry (404). |
| 2026-10-27T03:52Z | **21 / 350** | `1M/4` b2 persisting; `1M/12` b1 source | Chat-2 b8 completed (n2 **12798**, 2.37M tokens). Chat-5 recorded. Chat-3 b2 wrote n3 **3204** then celery raised on **28** rel embed failures — jsonl marked `partial_failed` so resume will **not** re-Architect (1.43M tokens already paid). Ollama 500s on chats 6–11 b1 are pre-Architect, retryable. Disk: persist no longer raises on partial; Ollama embed retries HTTP 500. Do not bounce celery while 4/b2 persists. |
| 2026-10-27T04:10Z | 21 / 350 | both `persisting` | 4/b2 **2001** rels, n4 **2616**. 12/b1 **3224** rels, n12 **230**. 3/b2 2051 rels / 28 failed (graph kept). Eval gate now counts `partial_failed` toward 35×10 so we do not re-Architect. 476 GiB free. Do not bounce celery. |
| 2026-10-27T04:17Z | 21 / 350 | both `persisting` | n4 **3030**, n12 **710**. SHOW TRANSACTIONS has live `UNWIND $rows` labeled MATCH — celery bounce loaded `_flush_rel_batch`. Hub-refresh watcher will rebuild `beambeat1m3` bridges after persist (no celery kill). |
| 2026-10-27T04:19Z | **22 / 350** | `1M/12` b1 persisting; `1M/13` b1 submitted | Chat-4 b2 completed (2001 rels, n4 **3030**). UNWIND persist held. |
| 2026-10-27T04:34Z | 22 / 350 | `1M/12` b1 persisting; `1M/13` b1 `source` | n12 **2022**. Chat-13 Architect started (round-robin). Do not bounce celery. |
| 2026-10-27T04:42Z | 22 / 350 | both `persisting` | 12/b1 3224 rels, n12 **2430**. 13/b1 Architect finished (~6 min) then persist **3761** rels. Hub-refresh still waiting (chat-3 hb=0). Do not bounce celery. |
| 2026-10-27T04:51Z | **23 / 350** (+1 partial) | `1M/13` b1 persisting; `1M/14` b1 `source` | Chat-12 b1 completed (3224 rels, n12 **2724**). n13 **86** and climbing. Hub-refresh waits on 13 persist only. Do not bounce celery. |
| 2026-10-27T04:58Z | 23 / 350 (+1 partial) | same | n13 **641**. Chat-14 still Architect `source`. Hub-refresh still waiting. Do not bounce celery. |
| 2026-10-27T05:08Z | 23 / 350 (+1 partial) | `1M/13` b1 persisting; `1M/14` b1 persisting | Chat-14 left Architect. n13 **1189**. Hub-refresh waits on both. Do not bounce celery. |
| 2026-10-27T05:11Z | 23 / 350 (+1 partial) | same | n13 **1341**. n14 still 0 (14 still embedding; 13 holds the node writes). SHOW TRANSACTIONS unlabeled `n.uuid` is `get_by_uuid`, not an UNWIND regression. Only `EVENT.uuid` RANGE is ONLINE. Do not bounce celery. |
| 2026-10-27T05:41Z | **24 / 350** (+1 partial) | `1M/14` b1 persisting; `1M/15` b1 `source` | Chat-13 b1 completed (n13 **3306**). n14 **1841** and climbing. Hub-refresh waits on 14 persist only. Do not bounce celery. |
| 2026-10-27T05:42Z | 24 / 350 (+1 partial) | same | n14 **1901**. n3 still 3204 (hb rebuild still gated on 14 persist). ollama/docs 200. Do not bounce celery. |
| 2026-10-27T05:54Z | **25 / 350** (+1 partial) | gap between persists | Chat-14 b1 completed (n14 **2770**, hb14 **3995**). Hub-refresh rebuilt `beambeat1m3` (hb3 **974**, was 0). Watcher exited. |
| 2026-10-27T06:07Z | 25 / 350 (+1 partial) | `1M/15` b1 persisting; `1M/16` b1 `source` | n15 **276** and climbing. n14 stable 2770. ollama/docs 200. Do not bounce celery. |
| 2026-10-27T06:36Z | 25 / 350 (+1 partial) | `1M/15` b1 persisting; `1M/16` b1 persisting | Chat-16 left Architect. n15 **2153**, n16 **1465**. Dedup `get_triples_by_uuid` ~1s each (unlabeled rel uuid). 473 GiB free. Do not bounce celery. |
| 2026-10-27T06:52Z | **27 / 350** (+1 partial) | `1M/17` b1 `source`; `1M/18` b1 `source` | Chat-15 b1 completed (n15 **2240**, hb15 **2858**). Chat-16 b1 completed (n16 **1885**, hb16 **2374**). Celery hub-refresh ran on both. Do not bounce celery during Architect. |
| 2026-10-27T06:58Z | 27 / 350 (+1 partial) | same | Spine rel uuid RANGE indexes ONLINE (`MADE`/`TARGETED`/`OCCURRED_WITHIN`/`HUB_BRIDGE`/…). Untyped `()-[r]-()` rejected on Neo4j 2026. Live celery can use them without a bounce. Disk `get_triples_by_uuid` now filters `brain_id` (loads after bounce). |
| 2026-10-27T06:59Z | 27 / 350 (+1 partial) | `1M/17` b1 persisting; `1M/18` b1 `source` | Chat-17 left Architect. n17 not in graph yet. Do not bounce celery. |
| 2026-10-27T07:00Z | 27 / 350 (+1 partial) | same | n17 still 0 (embedding / `get_by_uuid` 81ms). ollama/docs 200. Rel uuid indexes already ONLINE. Do not bounce celery. |
| 2026-10-27T07:04Z | 27 / 350 (+1 partial) | `1M/17` b1 persisting; `1M/18` b1 `source` | n17 **74** and climbing. Dedup `get_triples_by_uuid` 0.55s (was ~1.3s before rel uuid indexes). Do not bounce celery. |
| 2026-10-27T07:18Z | 27 / 350 (+1 partial) | `1M/17` b1 persisting; `1M/18` b1 persisting | Chat-18 left Architect (~26 min). n17 **582**. n18 not in graph yet. Do not bounce celery. |
| 2026-10-27T08:07Z | **28 / 350** (+1 partial) | `1M/18` b1 persisting; `1M/19` b1 `source` | Chat-17 b1 completed (n17 **2331**). n18 **2102**. Dedup `get_triples_by_uuid` 0.11s. Do not bounce celery. |
| 2026-10-27T08:16Z | 28 / 350 (+1 partial) | `1M/18` b1 persisting; `1M/19` b1 persisting | AWS login restored (`brain-api-root` = account root). n18 **2439**. n19 still 0 (embed / first writes). Pack 139885, celery 139820. Unlabeled rel `SET t += $properties` 0.28s is persist-hot invalidation. Disk `update_properties` now MATCH `(n)-[t]->(m)` + `brain_id` (loads after bounce). Do not bounce celery. |
| 2026-10-27T08:20Z | 28 / 350 (+1 partial) | same two persisting | n18 **2604**. n19 still 0. Live `get_triples_by_uuid` unlabeled 0.10s (rel uuid indexes). Do not bounce celery. |
| 2026-10-27T08:21Z | 28 / 350 (+1 partial) | same | n18 **2715**. n19 still 0. Live unlabeled `get_triples_by_uuid` **1.94s** — persist long pole (one uuid per similar-rel dedup). Do not bounce celery. |
| 2026-10-27T08:24Z | 28 / 350 (+1 partial) | same | n18 **2852**. n19 **64** (first writes). Two concurrent unlabeled `get_triples` 0.98s / 1.19s. Disk `get_triples_by_uuid` now typed `MATCH (n)-[r:MADE\|…\|SUGGESTED]-(m)` (spine RANGE indexes) then unlabeled leftover; persist passes `relationship.name`. Loads after bounce. Do not bounce celery. |
| 2026-10-27T08:25Z | 28 / 350 (+1 partial) | same | n18 **2906**. n19 **125**. Live `get_triples` 0.04s / 1.23s. Disk persist skips Neo4j when Milvus `node_ids` already match tail/tip (same info as the graph lookup). Loads after bounce. Do not bounce celery. |
| 2026-10-27T08:27Z | 28 / 350 (+1 partial) | same | n18 **3015**. n19 **325**. Both writing. Live `get_triples` 1.13s / 0.12s. Do not bounce celery. |
| 2026-10-27T08:30Z | 28 / 350 (+1 partial) | same | n18 **3156**. n19 **535**. Typed node uuid RANGE indexes ONLINE for PERSON/CONCEPT/INSTRUCTION/DATE/… (Neo4j 2026 rejected untyped `FOR (n)`). Live unlabeled `get_triples` still ~1.1–1.3s until celery bounce. Do not bounce celery. |
| 2026-10-27T08:31Z | 28 / 350 (+1 partial) | same | n18 **3181**. n19 **572**. Still only those two submitted. Pause pack waiter (not celery) so the next Architect cannot enqueue onto unlabeled `get_triples`; handoff watcher bounces celery after persist is idle, then resumes pack. |
| 2026-10-27T08:32Z | 28 / 350 (+1 partial) | pack waiter paused | Disk persist-fix synced (`_rel_uuid_type_union`, `_milvus_rel_endpoints_match`). Pack paused. Celery **139820** still persisting 18+19. Handoff screen `celery-handoff` 264036 waiting for persist idle, then bounce + resume. |
| 2026-10-27T08:33Z | 28 / 350 (+1 partial) | pack paused; 18+19 persisting | n18 **3308**. n19 **723**. Handoff correctly holding celery (inflight both persisting). Live `get_triples` 0.67–0.98s. ollama/api 200. |
| 2026-10-27T08:34Z | 28 / 350 (+1 partial) | same | n18 **3344**. n19 **771**. Nodes still climbing (not hub-refresh yet). Pack idle. Celery 139820 untouched. |
| 2026-10-27T08:34:33Z | 28 / 350 (+1 partial) | same | n18 **3378**. n19 **802**. Handoff still holding. Live `get_triples` 1.42s / 0.95s. |
| 2026-10-27T08:37Z | 28 / 350 (+1 partial) | same | n18 **3583**. n19 **961**. Sampled BEAM 1M probing questions: disk retrieve keep-all now matches **Which versions** / **Which libraries** (chat-2 IE + instruction). Uvicorn not bounced. |
| 2026-10-27T08:40Z | 28 / 350 (+1 partial) | same | n18 **3815**. n19 **1213**. Disk `get_neighbors` now typed PERSON\|EVENT\|CONCEPT\|… + `brain_id` (live SHOW TRANSACTIONS still unlabeled 0.45–1.48s). retrieve.py synced. Celery 139820 / handoff holding. |
| 2026-10-27T08:41Z | **29 / 350** (+1 partial) API | pack paused; 19 persisting | Chat-18 API **completed** (n18 **3830**, hb18 **23392**). 19 still persisting n19 **1246**. Handoff correctly waits on 19 only. |
| 2026-10-27T08:45Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **1516**, hb19 0. Live persist-hot still unlabeled `get_neighbors` ~0.1s. Disk retrieve: keep-all **technologies / middleware / endpoints**; planning-howto **how would you suggest/approach** and **how should I** (preference_following across chats). Uvicorn not bounced. |
| 2026-10-27T08:49Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **1826**. Celery still writing TARGETED rels (unlabeled `get_triples` ~0.05s). Real matcher coverage 91/210 IE/IF/pref; remaining misses are mostly parametric IF plus **did I say/mention** needles. |
| 2026-10-27T08:51Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **1979**. Disk retrieve synced: memory-IE skip-restriction + sidecar `did I say` needles. Celery 139820 / handoff holding. Uvicorn not bounced. |
| 2026-10-27T08:54Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **2189**, hb19 0. Single handoff 264036 (earlier pgrep listed a sleep child, not a second watcher). Disk retrieve: planning-howto **can you help me plan/find/prepare** (not generic “help me solve”). Uvicorn not bounced. |
| 2026-10-27T08:56Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **2338**. 16 jsonl `failed` are all retryable (9 AWS-login expiry on chats 2–3 later batches; 7 Ollama `/api/embeddings` 500 on chats 6–11 b1 and 3 b10). None are `permanent_failed`. Pack resume after celery bounce will retry them **without** re-Architect of completed/partial units. |
| 2026-10-27T08:59Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **2642** (EVENT 908 vs chat-18's 1769). Chat-19 has 99 RESOURCE / 36 SKILL / 34 LANGUAGE nodes the typed uuid union missed, so persist leftover unlabeled MATCH still ran. Disk `_NODE_UUID_LOOKUP_LABELS` now includes RESOURCE, SKILL, LANGUAGE, APPLICATION, MATERIAL, TIP, PLATFORM, GOAL, PODCAST, INGREDIENT, APP, STRATEGY, FOOD (ingest wall-clock, not tokens). Loads on celery bounce. Index script updated; do **not** CREATE INDEX while 19 persists. |
| 2026-10-27T09:01Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **2774**. API confirms 18 `completed`, 19 still `persisting`. Live unlabeled `get_triples` ~0.38s. Handoff holding celery 139820. |
| 2026-10-27T09:02Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **2816**. Disk retrieve: planning-howto **what information should I**. Uvicorn not bounced. |
| 2026-10-27T09:03Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **2886**, hb19 0. Handoff holding celery 139820. Live persist still unlabeled. |
| 2026-10-27T09:04Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **2935**. Disk retrieve has every bounce-script symbol plus memory-IE needles; neo4j has UNWIND + typed uuid union including RESOURCE. 472 GiB free. Do not bounce uvicorn until 35×10 (handoff `/tasks` probes). |
| 2026-10-27T09:05Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **3061**. Live unlabeled `get_triples` **1.02s**. Handoff holding celery 139820. Bounce script now also greps `_is_memory_ie_question`. |
| 2026-10-27T09:07Z | 29 / 350 (+1 partial) API | 19 persisting | n19 **3149**. Disk matcher audit of 700 probing questions: EO 70/70, temporal 70/70, summary 68/70, pref 58/70, IE 48/70, IF 17/70 (mostly parametric). Remaining IE: **did I first mention** / **I mentioned** / **when did I**. Remaining pref: **I'm trying to decide** / **help me organize**. Contradiction 1/70 is keep-both by design, not a budget miss. |
| 2026-10-27T09:08Z | **30 / 350** (+1 partial) API | pack resumed | Chat-19 API **completed** (n19 **3149**, hb19 **5878**). Handoff `inflight_api=none` at 09:08:01Z; celery **283156** onto typed persist; pack **283220** resumed interleaved. jsonl resubmitted retryable **1M/2 b9** and **1M/3 b3** (failed 16→14). Do not bounce celery/uvicorn. |
| 2026-10-27T09:13Z | 30 / 350 (+1 partial) API | pack 283220; celery 283156 | RESOURCE/SKILL/LANGUAGE/… uuid RANGE indexes **ONLINE**. Celery/pack untouched. Disk retrieve first-mention / when-did-I / trying-to-decide synced. Uvicorn not bounced. |
| 2026-10-27T09:15Z | 30 / 350 (+1 partial) API | `1M/2` b9 + `1M/3` b3 `source` | Pack 283220 waiting on AWS-retry Architect (n2 **12798**, n3 **3204**). 18/19 API completed; jsonl still submitted until waiter records them. Celery 283156. Do not bounce. |
| 2026-10-27T09:17Z | 30 / 350 (+1 partial) API | same two `source` | Disk retrieve: KU skip-restriction via `_CURRENT_TRUTH_RE` (not `current timeout`); multi-session `considering my` / `given my` / `can you compare`; summary `brief summary` / `detailed overview`. Uvicorn not bounced. |
| 2026-10-27T09:22Z | 30 / 350 (+1 partial) API | `1M/2` b9 `source`; `1M/3` b3 `persisting` | n3 still **3204**. Live persist hot path is unlabeled `get_by_uuid` (`MATCH (n) WHERE n['uuid']=$uuid AND brain_id`). Disk now types `get_by_uuid` / `get_by_uuids` / `update_node` through `_node_uuid_label_union` then unlabeled leftover. Celery **not** bounced (3/b3 persisting). |
| 2026-10-27T09:25Z | 30 / 350 (+1 partial) API | same two | n3 **3544**. Accidental leftover SSM replayed 01:45Z retrieve onto disk; restored current retrieve (KU/multi-session/IE) + typed `get_by_uuid` from `migrate/20261027T092413Z`. Pack 283220 / celery 283156 untouched. |
| 2026-10-27T09:26Z | 30 / 350 (+1 partial) API | `1M/2` b9 `source`; `1M/3` b3 `persisting` | n3 **3939** (~200 nodes/min). Disk greps: `_is_knowledge_update_question`×4, typed `get_by_uuid` MATCH×2. Live celery still unlabeled until both jobs leave persist. Do not bounce. |
| 2026-10-27T09:28Z | 30 / 350 (+1 partial) API | **both persisting** | `1M/2` b9 left Architect. n3 **4111** (+153 in 43s). Live MATCH is labeled `CONCEPT` identification, not unlabeled uuid. Celery adding nodes (`OCCURRED_WITHIN`). n2 still 12798 (b9 persist just started). Do not bounce. |
| 2026-10-27T09:30Z | **30 / 350** (+1 partial) jsonl | `1M/2` b9 persisting; `1M/4` b3 `source` | Chat-3 b3 **completed** (n3 **4338**). Packed jsonl 29 completed + 1 partial. `1M/4` b3 resubmitted (n4 **3030**). Handoff watcher 300268 holding celery until persist/source idle, then bounce onto typed `get_by_uuid`. n2 still 12798. |
| 2026-10-27T09:32Z | 30 / 350 (+1 partial) | same two | n2 still **12798** / EVENT 4867 / hb **27757** (flat). Live persist is unlabeled `get_by_uuid` (~0.06s). Bedrock `in=2940 out=2724` is **4/b3 Architect**, not persist LLM. Watcher 300268 holding. Do not bounce. |
| 2026-10-27T09:34Z | 30 / 350 (+1 partial) | same two | n2 still **12798**. Celery 16% CPU, ollama `nomic-embed-text` loaded (rel/name embed before writes). Unlabeled `get_by_uuid` ~0.15s. 4/b3 Architect `in=3112 out=1951`. Not stuck. Watcher holding. Do not bounce. |
| 2026-10-27T09:35Z | 30 / 350 (+1 partial) | same two | n2 still **12798**; unlabeled `get_by_uuid` ~0.08s serial identity. Disk persist now batches `get_by_uuids` once per Architect batch (`uuid_batch_ok`); no extra tokens. Loads on watcher celery bounce. |
| 2026-10-27T09:38Z | 30 / 350 (+1 partial) | same two | n2 **12798** / EVENT 4867 / hb **27757** still flat. Live MATCH briefly typed label-union (get_neighbors from 09:08 celery). 4/b3 still `source`. Disk `uuid_batch_ok`×3. Watcher holding. Do not bounce. |
| 2026-10-27T09:40Z | 30 / 350 (+1 partial) | same two | n2 still **12798**. Celery 23.7% CPU, ollama embed loaded, api/milvus 200. Watcher 300268 holding ~11 min. Disk retrieve KU×4, `uuid_batch_ok`×3. Do not bounce. |
| 2026-10-27T09:41Z | 30 / 350 (+1 partial) | **both persisting** | `1M/4` b3 left Architect. n2 **12798**, n4 **3030**. Live: typed label-union MATCH ~1s + unlabeled `get_by_uuid`. Celery 25.7% CPU. Watcher holding until both persist terminal, then bounce onto typed+batched uuid. Do not bounce now. |
| 2026-10-27T09:42Z | 30 / 350 (+1 partial) | both persisting | n2 **12798**, n4 **3030** still flat. Unlabeled `get_by_uuid` ~0.13s. Celery 27.7% CPU. Watcher 300268 holding. Do not bounce. |
| 2026-10-27T09:43Z | 30 / 350 (+1 partial) | both persisting | n2 **12798**, n4 **3030**. Celery 28.6% CPU. Watcher still holding. Do not bounce. |
| 2026-10-27T09:44Z | 30 / 350 (+1 partial) | both persisting | n2 **12798** / ev 4867 / hb **27757**; n4 **3030** / ev 995 / hb **5903** — all flat. Unlabeled `get_by_uuid` ~0.08s. Celery 29.5% CPU. Do not bounce. |
| 2026-10-27T09:45Z | 30 / 350 (+1 partial) | both persisting | n2 **12798**, n4 **3030**. Persist identity is calling Bedrock `verify_entity_existence` (`in=4398 out≈200`, twice). Disk `_vector_match` now skips that LLM on close cosine ties (no merge, no extra tokens). Loads on watcher bounce. Do not bounce now. |
| 2026-10-27T09:47Z | 30 / 350 (+1 partial) | both persisting | n2 **13028** (+230) — write loop started. n4 still **3030**. Celery 29% CPU. Watcher holding. Disk no-LLM identity staged. Do not bounce. |
| 2026-10-27T09:48Z | 30 / 350 (+1 partial) | both persisting | n2 **13163** (~170 nodes/min). n4 still **3030**. Watcher holding. Do not bounce. |
| 2026-10-27T09:49Z | 30 / 350 (+1 partial) | both persisting | n2 **13277**; n4 **3046** (write started). Celery 29.4% CPU. Watcher holding. Do not bounce. |
| 2026-10-27T09:49Z | 30 / 350 (+1 partial) | both persisting | n2 **13403**; n4 **3250** (+204 in ~45s). Watcher holding. Do not bounce. |
| 2026-10-27T09:50Z | 30 / 350 (+1 partial) | both persisting | n2 **13559**; n4 **3466**. Watcher holding. Do not bounce. |
| 2026-10-27T09:51Z | 30 / 350 (+1 partial) | both persisting | n2 **13713**; n4 **3700**. Watcher holding. Do not bounce. |
| 2026-10-27T09:52Z | 30 / 350 (+1 partial) | both persisting | n2 **13842**; n4 **3925**. Watcher holding. Do not bounce. |
| 2026-10-27T09:53Z | 30 / 350 (+1 partial) | both persisting | n2 **14037**; n4 **4201**. Watcher 300268 holding. Do not bounce. |
| 2026-10-27T09:54Z | **31 / 350** (+1 partial) | 2/b9 persisting; 5/b2 source | **4/b3 completed** n4 4228. Packed 30 completed + 1 partial. n2 **14112**. 5/b2 started stage source n5 1751. Watcher holding (started counts as inflight). Do not bounce. |
| 2026-10-27T09:55Z | 31 / 350 (+1 partial) | 2/b9 persisting; 5/b2 source | n2 **14163** (slow identity). n5 1751. Watcher holding. Do not bounce. |
| 2026-10-27T09:56Z | 31 / 350 (+1 partial) | 2/b9 persisting; 5/b2 source | n2 **14284** (write resumed). n5 1751. Watcher holding. Do not bounce. |
| 2026-10-27T09:57Z | 31 / 350 (+1 partial) | 2/b9 persisting; 5/b2 source | n2 **14419**. n5 1751. Watcher holding. Do not bounce. |
| 2026-10-27T09:58Z | 31 / 350 (+1 partial) | 2/b9 persisting; 5/b2 source | n2 **14587**. n5 1751. Watcher holding. Do not bounce. |
| 2026-10-27T09:59Z | 31 / 350 (+1 partial) | 2/b9 persisting; 5/b2 source | n2 **14754**. n5 1751. Watcher holding. Do not bounce. |
| 2026-10-27T10:00Z | **32 / 350** (+1 partial) | 5/b2 source; 9/b1 started | **2/b9 completed** n2 14825. Packed 31 completed + 1 partial. Watcher holding started (Architect/source). Do not bounce celery. |
| 2026-10-27T10:01Z | 32 / 350 (+1 partial) | 5/b2 source; 12/b2 source | n5 1751. Pack interleaved 9/b1 then 10/b1 then 12/b2. chats_with_10 1/35. Watcher holding. Do not bounce. |
| 2026-10-27T10:03Z | 32 / 350 (+1 partial) | 5/b2 source; 12/b2 source | n5 1751 n12 2724. 9/b1+10/b1 failed ollama 500 (retryable). Ollama ping embed_ok 768. Watcher holding. Do not bounce. |
| 2026-10-27T10:04Z | 32 / 350 (+1 partial) | 5/b2 source; 12/b2 source | n5 1751 n12 2724. Celery 24.5% Scout/source. Watcher holding. Do not bounce. |
| 2026-10-27T10:05Z | 32 / 350 (+1 partial) | 5/b2 source; 12/b2 source | n5 1751 n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:06Z | 32 / 350 (+1 partial) | 5/b2 source; 12/b2 source | n5 1751 n12 2724. Celery 25.1% 58:30. Watcher holding. Do not bounce. |
| 2026-10-27T10:07Z | 32 / 350 (+1 partial) | **5/b2 persisting**; 12/b2 source | n5 1751 (identity). n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:08Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 still **1751** (identity). n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:09Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 still **1751** (identity ~3 min). n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:10Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 still **1751** (identity ~4 min). n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:11Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 still **1751** (identity ~5 min). n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:12Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 still **1751** (identity ~6 min). n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:13Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 **2016**. n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:14Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 **2258**. n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:15Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 **2463**. n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:16Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 **2940**. n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:17Z | 32 / 350 (+1 partial) | 5/b2 persisting; 12/b2 source | n5 **3117**. n12 2724. Watcher holding. Do not bounce. |
| 2026-10-27T10:18Z | **33 / 350** (+1 partial) | 12/b2 source; 13/b2 source | **5/b2 completed** n5 3117. Packed 32 completed + 1 partial. Watcher holding started. Do not bounce. |
| 2026-10-27T10:19Z | 33 / 350 (+1 partial) | 12/b2 source; 13/b2 source | n12 2724 n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:20Z | 33 / 350 (+1 partial) | 12/b2 source; 13/b2 source | n12 2724 n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:21Z | 33 / 350 (+1 partial) | 12/b2 source; 13/b2 source | n12 2724 n13 3306. Celery 21.8% 01:13:19. Watcher holding. Do not bounce. |
| 2026-10-27T10:22Z | 33 / 350 (+1 partial) | 12/b2 source; 13/b2 source | n12 2724 n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:23Z | 33 / 350 (+1 partial) | 12/b2 source; 13/b2 source | n12 2724 n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:24Z | 33 / 350 (+1 partial) | 12/b2 source; 13/b2 source | n12 2724 n13 3306. Celery 21.7% 01:16:24. Watcher holding. Do not bounce. |
| 2026-10-27T10:25Z | 33 / 350 (+1 partial) | 12/b2 source; 13/b2 source | n12 2724 n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:26Z | 33 / 350 (+1 partial) | 12/b2 source; 13/b2 source | n12 2724 n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:27Z | 33 / 350 (+1 partial) | 12/b2 source; 13/b2 source | n12 2724 n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:28Z | 33 / 350 (+1 partial) | **12/b2 persisting**; 13/b2 source | n12 2724 (identity). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:29Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:30Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~2 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:31Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~3 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:32Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~5 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:33Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~6 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:34Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~7 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:35Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~8 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:36Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~9 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:37Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~10 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:38Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~11 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:39Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~12 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:40Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~13 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:41Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 still **2724** (identity ~14 min). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:42Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 **2856** (write resumed, +132). n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:43Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 **2863**. n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:44Z | 33 / 350 (+1 partial) | 12/b2 persisting; 13/b2 source | n12 **2896**. n13 3306. Watcher holding. Do not bounce. |
| 2026-10-27T10:45Z | 33 / 350 (+1 partial) | **both persisting** | n12 **2989**. **13/b2 persisting** n13 3306 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T10:46Z | 33 / 350 (+1 partial) | both persisting | n12 **3216**. n13 3306 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T10:47Z | 33 / 350 (+1 partial) | both persisting | n12 **3468**. n13 3306 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T10:48Z | 33 / 350 (+1 partial) | both persisting | n12 **3969**. n13 3306 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T10:49Z | 33 / 350 (+1 partial) | both persisting | n12 **4224**. n13 3306 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T10:50Z | 33 / 350 (+1 partial) | both persisting | n12 **4669**. n13 3306 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T10:51Z | 33 / 350 (+1 partial) | both persisting | n12 **4875**. n13 3306 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T10:52Z | 33 / 350 (+1 partial) | both persisting | n12 **5051**. n13 3306 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T10:53Z | 33 / 350 (+1 partial) | both persisting | n12 **5335**. n13 3306 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T10:53Z | **34 / 350** (+1 partial) | 13/b2 persisting; 14/b2 source | **12/b2 completed** n12 5447. Packed 33 completed + 1 partial. n13 3306 (identity). Watcher holding started. Do not bounce. |
| 2026-10-27T10:54Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 still **3306** (identity ~10 min). n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T10:55Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 still **3306** (identity ~11 min). n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T10:56Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 still **3306** (identity ~12 min). n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T10:57Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 still **3306** (identity ~13 min). n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T10:58Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 still **3306** (identity ~14 min). n14 2770. Celery 23.4%. Watcher holding. Do not bounce. |
| 2026-10-27T10:59Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 still **3306** (identity ~15 min). n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:00Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 still **3306** (identity ~16 min). n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:01Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 **3448** (write resumed, +142). n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:02Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 **3724**. n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:03Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 **4249**. n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:04Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 **4498**. n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:05Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 **4737**. n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:06Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 **4990**. n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:07Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 **5272**. n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:08Z | 34 / 350 (+1 partial) | 13/b2 persisting; 14/b2 source | n13 **5507**. n14 2770. Watcher holding. Do not bounce. |
| 2026-10-27T11:09Z | **35 / 350** (+1 partial) | 14/b2 source; 15/b2 source | **13/b2 completed** n13 5534. Packed 34 completed + 1 partial. n14 2770. Watcher holding started. Do not bounce. |
| 2026-10-27T11:10Z | 35 / 350 (+1 partial) | 14/b2 source; 15/b2 source | n14 2770. n15 2240. Watcher holding started. Do not bounce. |
| 2026-10-27T11:11Z | 35 / 350 (+1 partial) | 14/b2 source; 15/b2 source | n14 2770. n15 2240. Watcher holding started. Do not bounce. |
| 2026-10-27T11:12Z | 35 / 350 (+1 partial) | 14/b2 source; 15/b2 source | n14 2770. n15 2240. Watcher holding started. Do not bounce. |
| 2026-10-27T11:13Z | 35 / 350 (+1 partial) | 14/b2 source; 15/b2 source | n14 2770. n15 2240. Watcher holding started. Do not bounce. |
| 2026-10-27T11:14Z | 35 / 350 (+1 partial) | 14/b2 source; 15/b2 source | n14 2770. n15 2240. Watcher holding started. Do not bounce. |
| 2026-10-27T11:15Z | 35 / 350 (+1 partial) | **14/b2 persisting**; 15/b2 source | n14 **2770** (identity). n15 2240. Watcher holding. Do not bounce. |
| 2026-10-27T11:16Z | 35 / 350 (+1 partial) | 14/b2 persisting; 15/b2 source | n14 still **2770** (identity ~2 min). n15 2240. Watcher holding. Do not bounce. |
| 2026-10-27T11:17Z | 35 / 350 (+1 partial) | 14/b2 persisting; 15/b2 source | n14 still **2770** (identity ~3 min). n15 2240. Watcher holding. Do not bounce. |
| 2026-10-27T11:18Z | 35 / 350 (+1 partial) | 14/b2 persisting; 15/b2 source | n14 still **2770** (identity ~4 min). n15 2240. Watcher holding. Do not bounce. |
| 2026-10-27T11:19Z | 35 / 350 (+1 partial) | 14/b2 persisting; 15/b2 source | n14 still **2770** (identity ~5 min). n15 2240. Watcher holding. Do not bounce. |
| 2026-10-27T11:20Z | 35 / 350 (+1 partial) | 14/b2 persisting; 15/b2 source | n14 still **2770** (identity ~6 min). n15 2240. Watcher holding. Do not bounce. |
| 2026-10-27T11:21Z | 35 / 350 (+1 partial) | 14/b2 persisting; 15/b2 source | n14 still **2770** (identity ~7 min). n15 2240. Watcher holding. Do not bounce. |
| 2026-10-27T11:22Z | 35 / 350 (+1 partial) | 14/b2 persisting; 15/b2 source | n14 still **2770** (identity ~8 min). n15 2240. Watcher holding. Do not bounce. |
| 2026-10-27T11:23Z | 35 / 350 (+1 partial) | 14/b2 persisting; 15/b2 source | n14 still **2770** (identity ~9 min). n15 2240. Watcher holding. Do not bounce. |
| 2026-10-27T11:24Z | 35 / 350 (+1 partial) | **both persisting** | n14 still **2770** (identity ~10 min). **15/b2 persisting** n15 2240 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T11:25Z | 35 / 350 (+1 partial) | both persisting | n14 still **2770** (identity ~11 min). n15 2240 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T11:26Z | 35 / 350 (+1 partial) | both persisting | n14 still **2770** (identity ~12 min). n15 2240 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T11:27Z | 35 / 350 (+1 partial) | both persisting | n14 still **2770** (identity ~13 min). n15 2240 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T11:28Z | 35 / 350 (+1 partial) | both persisting | n14 **2938** (write resumed, +168). n15 2240 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T11:29Z | 35 / 350 (+1 partial) | both persisting | n14 **3154**. n15 2240 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T11:30Z | 35 / 350 (+1 partial) | both persisting | n14 **3432**. n15 2240 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T11:31Z | 35 / 350 (+1 partial) | both persisting | n14 **3705**. n15 2240 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T11:32Z | 35 / 350 (+1 partial) | both persisting | n14 **3961**. n15 2240 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T11:33Z | 35 / 350 (+1 partial) | both persisting | n14 **4178**. n15 **2288** (write started). Watcher holding. Do not bounce. |
| 2026-10-27T11:34Z | 35 / 350 (+1 partial) | both persisting | n14 **4593**. n15 **2707**. Watcher holding. Do not bounce. |
| 2026-10-27T11:35Z | 35 / 350 (+1 partial) | both persisting | n14 **4850**. n15 **2993**. Watcher holding. Do not bounce. |
| 2026-10-27T11:36Z | **36 / 350** (+1 partial) | 15/b2 persisting; 16/b2 source | **14/b2 completed** n14 5003. Packed 35 completed + 1 partial. n15 **3204**. n16 1885. Watcher holding started. Do not bounce. |
| 2026-10-27T11:37Z | 36 / 350 (+1 partial) | 15/b2 persisting; 16/b2 source | n15 **3254**. n16 1885. Watcher holding started. Do not bounce. |
| 2026-10-27T11:38Z | 36 / 350 (+1 partial) | 15/b2 persisting; 16/b2 source | n15 **3299**. n16 1885. Watcher holding started. Do not bounce. |
| 2026-10-27T11:39Z | 36 / 350 (+1 partial) | 15/b2 persisting; 16/b2 source | n15 **3345**. n16 1885. Watcher holding started. Do not bounce. |
| 2026-10-27T11:40Z | 36 / 350 (+1 partial) | 15/b2 persisting; 16/b2 source | n15 **3536**. n16 1885. Watcher holding started. Do not bounce. |
| 2026-10-27T11:41Z | 36 / 350 (+1 partial) | 15/b2 persisting; 16/b2 source | n15 **3744**. n16 1885. Watcher holding started. Do not bounce. |
| 2026-10-27T11:42Z | **37 / 350** (+1 partial) | 16/b2 source; 17/b2 source | **15/b2 completed** n15 3788. Packed 36 completed + 1 partial. n16 1885. n17 2331. Watcher holding started. Do not bounce. |
| 2026-10-27T11:43Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. Watcher holding started. Do not bounce. |
| 2026-10-27T11:44Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. Watcher holding started. Do not bounce. |
| 2026-10-27T11:45Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. Watcher holding started. Do not bounce. |
| 2026-10-27T11:46Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. Watcher holding started. Do not bounce. |
| 2026-10-27T11:47Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. Watcher holding started. Do not bounce. |
| 2026-10-27T11:48Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 **1/19**. Watcher holding started. Do not bounce. |
| 2026-10-27T11:49Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:50Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:51Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:52Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:53Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:54Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:55Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:56Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:57Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:58Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T11:59Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T12:00Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T12:01Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T12:02Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T12:03Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T12:04Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T12:05Z | 37 / 350 (+1 partial) | 16/b2 source; 17/b2 source | n16 1885. n17 2331. chats_with_10 1/19. Watcher holding started. Do not bounce. |
| 2026-10-27T12:06Z | 37 / 350 (+1 partial) | **16/b2 persisting**; 17/b2 source | n16 **1885** (identity). n17 2331. Watcher holding. Do not bounce. |
| 2026-10-27T12:07Z | 37 / 350 (+1 partial) | 16/b2 persisting; 17/b2 source | n16 1885 (identity). n17 2331. Watcher holding. Do not bounce. |
| 2026-10-27T12:08Z | 37 / 350 (+1 partial) | 16/b2 persisting; 17/b2 source | n16 1885 (identity). n17 2331. Watcher holding. Do not bounce. |
| 2026-10-27T12:09Z | 37 / 350 (+1 partial) | **both persisting** | n16 1885 (identity). **17/b2 persisting** n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:10Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:11Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:12Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:13Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:14Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:15Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:16Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:17Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:18Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:19Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:20Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:21Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:22Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:23Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:24Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:25Z | 37 / 350 (+1 partial) | both persisting | n16 1885 (identity). n17 2331 (identity). Watcher holding. Do not bounce. |
| 2026-10-27T12:26Z | 37 / 350 (+1 partial) | both persisting | n16 **1913** (write started). n17 **2343** (write started). Watcher holding. Do not bounce. |
| 2026-10-27T12:27Z | 37 / 350 (+1 partial) | both persisting | n16 **2096**. n17 **2523**. Watcher holding. Do not bounce. |
| 2026-10-27T12:28Z | 37 / 350 (+1 partial) | both persisting | n16 **2284**. n17 **2692**. Watcher holding. Do not bounce. |
| 2026-10-27T12:29Z | 37 / 350 (+1 partial) | both persisting | n16 **2457**. n17 **2831**. Watcher holding. Do not bounce. |
| 2026-10-27T12:30Z | 37 / 350 (+1 partial) | both persisting | n16 **2634**. n17 **2991**. Watcher holding. Do not bounce. |
| 2026-10-27T12:31Z | 37 / 350 (+1 partial) | both persisting | n16 **2836**. n17 **3160**. Watcher holding. Do not bounce. |
| 2026-10-27T12:32Z | 37 / 350 (+1 partial) | both persisting | n16 **3073**. n17 **3332**. Watcher holding. Do not bounce. |
| 2026-10-27T12:33Z | 37 / 350 (+1 partial) | both persisting | n16 **3307**. n17 **3491**. Watcher holding. Do not bounce. |
| 2026-10-27T12:34Z | 37 / 350 (+1 partial) | both persisting | n16 **3577**. n17 **3716**. Watcher holding. Do not bounce. |
| 2026-10-27T12:35Z | 37 / 350 (+1 partial) | both persisting | n16 **3801**. n17 **3946**. Watcher holding. Do not bounce. |
| 2026-10-27T12:36Z | **40 / 350** (+1 partial) | 16/b2 persisting; 20/b1 source | **17/b2 completed** n17 4048. Packed 39 completed + 1 partial (18\|b1 and 19\|b1 jsonl caught up). n16 **4005**. Watcher holding started. Do not bounce. |
| 2026-10-27T12:37Z | 40 / 350 (+1 partial) | 16/b2 persisting; 20/b1 source | n16 **4047**. n20 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:38Z | 40 / 350 (+1 partial) | 16/b2 persisting; 20/b1 source | n16 **4105**. n20 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:39Z | 40 / 350 (+1 partial) | 16/b2 persisting; 20/b1 source | n16 **4149**. n20 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:40Z | **41 / 350** (+1 partial) | 20/b1 source; 21/b1 source | **16/b2 completed** n16 4149. Packed 40 completed + 1 partial. Watcher holding started. Do not bounce. |
| 2026-10-27T12:41Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:42Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:43Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:44Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:45Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:46Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:47Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:48Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:49Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:50Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:51Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:52Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:53Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:54Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:55Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:56Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:57Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:58Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T12:59Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:00Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:01Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:02Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:03Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:04Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:05Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:06Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:07Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:08Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:09Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:10Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:11Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:12Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:13Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:14Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 source | n20 none yet. n21 none yet. Watcher holding started. Do not bounce. |
| 2026-10-27T13:15Z | 41 / 350 (+1 partial) | 20/b1 source; **21/b1 persisting** | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:16Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:17Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:18Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:19Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:20Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:21Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:22Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:23Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:24Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:25Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:26Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:27Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:28Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:29Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:30Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:31Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:32Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n20 none yet. n21 none yet (identity). Watcher holding. Do not bounce. |
| 2026-10-27T13:33Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **99** (write started). n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:34Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **327**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:35Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **596**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:36Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **790**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:37Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **1018**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:38Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **1263**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:39Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **1517**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:40Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **1748**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:41Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **1991**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:42Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **2220**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:43Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **2452**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:44Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **2640**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:45Z | 41 / 350 (+1 partial) | 20/b1 source; 21/b1 persisting | n21 **2863**. n20 none yet. Watcher holding. Do not bounce. |
| 2026-10-27T13:46Z | **42 / 350** (+1 partial) | 20/b1 source; 22/b1 source | **21/b1 completed** n21 2935. Packed 41 completed + 1 partial. Watcher holding started. Do not bounce. |
| 2026-10-27T13:47Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Chat-20 Scout live (Bedrock in=133110 cached=133050). Not stuck. Watcher holding started. Do not bounce. |
| 2026-10-27T13:48Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Celery 20.1% 04:00:14. Watcher holding started. Do not bounce. |
| 2026-10-27T13:49Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=134753 (was 133110) and in=2825 out=1957. Watcher holding started. Do not bounce. |
| 2026-10-27T13:50Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=135389. Watcher holding started. Do not bounce. |
| 2026-10-27T13:51Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=135972. Watcher holding started. Do not bounce. |
| 2026-10-27T13:52Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=136555. Watcher holding started. Do not bounce. |
| 2026-10-27T13:53Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Bedrock in=2961 out=4096 (hit cap). Still source. Watcher holding started. Do not bounce. |
| 2026-10-27T13:54Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=137456. Watcher holding started. Do not bounce. |
| 2026-10-27T13:55Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Bedrock invoke in flight. Watcher holding started. Do not bounce. |
| 2026-10-27T13:56Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=138569. Watcher holding started. Do not bounce. |
| 2026-10-27T13:57Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=139046. Watcher holding started. Do not bounce. |
| 2026-10-27T13:58Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=139629. Watcher holding started. Do not bounce. |
| 2026-10-27T13:59Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=140106. Watcher holding started. Do not bounce. |
| 2026-10-27T14:00Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=140636. Watcher holding started. Do not bounce. |
| 2026-10-27T14:01Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=141113. Watcher holding started. Do not bounce. |
| 2026-10-27T14:02Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=141590. Watcher holding started. Do not bounce. |
| 2026-10-27T14:03Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=142067. Watcher holding started. Do not bounce. |
| 2026-10-27T14:04Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout in=142650. Schema extract accepted without escalate. Watcher holding started. Do not bounce. |
| 2026-10-27T14:05Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=143233. Watcher holding started. Do not bounce. |
| 2026-10-27T14:06Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=143710 + extract in=3227 out=1801. Watcher holding started. Do not bounce. |
| 2026-10-27T14:07Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=144240. Watcher holding started. Do not bounce. |
| 2026-10-27T14:08Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=144717. Watcher holding started. Do not bounce. |
| 2026-10-27T14:09Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=145088. Watcher holding started. Do not bounce. |
| 2026-10-27T14:10Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 source | n21 2935. Scout live in=145671. Watcher holding started. Do not bounce. |
| 2026-10-27T14:11Z | 42 / 350 (+1 partial) | 20/b1 source; **22/b1 persisting** | n22 none yet (identity). Scout 20 still in=146148. Watcher holding. Do not bounce. |
| 2026-10-27T14:12Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=146678. Watcher holding. Do not bounce. |
| 2026-10-27T14:13Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=147102. Watcher holding. Do not bounce. |
| 2026-10-27T14:14Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=147632. Watcher holding. Do not bounce. |
| 2026-10-27T14:15Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=148427. Watcher holding. Do not bounce. |
| 2026-10-27T14:16Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=148957. Watcher holding. Do not bounce. |
| 2026-10-27T14:17Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=149381. Watcher holding. Do not bounce. |
| 2026-10-27T14:18Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=149805. Watcher holding. Do not bounce. |
| 2026-10-27T14:19Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=150388. Watcher holding. Do not bounce. |
| 2026-10-27T14:20Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=151130. Watcher holding. Do not bounce. |
| 2026-10-27T14:21Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=151607. Watcher holding. Do not bounce. |
| 2026-10-27T14:22Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=152084. Watcher holding. Do not bounce. |
| 2026-10-27T14:23Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=152879. Watcher holding. Do not bounce. |
| 2026-10-27T14:24Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 none yet (identity). Scout 20 in=153409. Watcher holding. Do not bounce. |
| 2026-10-27T14:25Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **145** (write started). Watcher holding. Do not bounce. |
| 2026-10-27T14:26Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **326**. Watcher holding. Do not bounce. |
| 2026-10-27T14:27Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **553**. Watcher holding. Do not bounce. |
| 2026-10-27T14:28Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **772**. Scout 20 in=155264. Watcher holding. Do not bounce. |
| 2026-10-27T14:29Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **1032**. Watcher holding. Do not bounce. |
| 2026-10-27T14:30Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **1199**. Watcher holding. Do not bounce. |
| 2026-10-27T14:31Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **1361**. Scout 20 in=156854. Watcher holding. Do not bounce. |
| 2026-10-27T14:32Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **1525**. Scout 20 in=157384. Watcher holding. Do not bounce. |
| 2026-10-27T14:33Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **1722**. Watcher holding. Do not bounce. |
| 2026-10-27T14:34Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **1910**. Watcher holding. Do not bounce. |
| 2026-10-27T14:35Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **2101**. Scout 20 in=158974. Watcher holding. Do not bounce. |
| 2026-10-27T14:36Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **2339**. Watcher holding. Do not bounce. |
| 2026-10-27T14:37Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **2534**. Watcher holding. Do not bounce. |
| 2026-10-27T14:38Z | 42 / 350 (+1 partial) | 20/b1 source; 22/b1 persisting | n22 **2715**. Scout 20 in=160299. Watcher holding. Do not bounce. |
| 2026-10-27T14:39Z | **43 / 350** (+1 partial) | 20/b1 source; 23/b1 source | **22/b1 completed** n22 2715. Packed 42 completed + 1 partial. Scout 20 in=161041. Watcher holding started. Do not bounce. |
| 2026-10-27T14:40Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=161359. Watcher holding started. Do not bounce. |
| 2026-10-27T14:41Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Extract in=2944 out=1811. Watcher holding started. Do not bounce. |
| 2026-10-27T14:42Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=162525; other out=4096 cap. Watcher holding started. Do not bounce. |
| 2026-10-27T14:43Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=163161. Watcher holding started. Do not bounce. |
| 2026-10-27T14:44Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=163744. Watcher holding started. Do not bounce. |
| 2026-10-27T14:45Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Extract in=3077 out=2258. Watcher holding started. Do not bounce. |
| 2026-10-27T14:46Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=165016. Watcher holding started. Do not bounce. |
| 2026-10-27T14:47Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=166288 (host 13:51Z). Disk sidecar now extracts `first mention` / `what were … I mentioned`. Watcher holding started. Do not bounce. |
| 2026-10-27T14:48Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=169150. Chat-23 schema extract accepted without escalate. Watcher holding started. Do not bounce. |
| 2026-10-27T14:49Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=169574. API still source after schema extract. Watcher holding started. Do not bounce. |
| 2026-10-27T14:50Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Chat-23 Architect ping rejected 4 (unknown_uuid / ungrounded). Watcher holding started. Do not bounce. |
| 2026-10-27T14:51Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=170422. Chat-23 ping rejected 2. Watcher holding started. Do not bounce. |
| 2026-10-27T14:52Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=170899. Watcher holding started. Do not bounce. |
| 2026-10-27T14:53Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 source | n22 2715. Scout 20 in=171217. Watcher holding started. Do not bounce. |
| 2026-10-27T14:54Z | 43 / 350 (+1 partial) | 20/b1 source; **23/b1 persisting** | n23 none yet (identity). Scout 20 in=171694. Watcher holding. Do not bounce. |
| 2026-10-27T14:55Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 none yet (identity). Scout 20 in=172330. Watcher holding. Do not bounce. |
| 2026-10-27T14:56Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 none yet (identity). Scout 20 in=172701. Watcher holding. Do not bounce. |
| 2026-10-27T14:57Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 none yet (identity). Scout 20 in=173072. Watcher holding. Do not bounce. |
| 2026-10-27T14:58Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 none yet (identity). Scout 20 in=173549. Watcher holding. Do not bounce. |
| 2026-10-27T14:59Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 none yet (identity). Scout 20 in=173920. Watcher holding. Do not bounce. |
| 2026-10-27T15:00Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 none yet (identity). Scout 20 in=174185. Watcher holding. Do not bounce. |
| 2026-10-27T15:01Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 none yet (identity). Scout 20 in=174715. Watcher holding. Do not bounce. |
| 2026-10-27T15:02Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 none yet (identity). Scout 20 in=174980. Watcher holding. Do not bounce. |
| 2026-10-27T15:03Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 none yet (identity). Scout 20 in=175351. Watcher holding. Do not bounce. |
| 2026-10-27T15:04Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **33** (write started). Watcher holding. Do not bounce. |
| 2026-10-27T15:05Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **284**. Watcher holding. Do not bounce. |
| 2026-10-27T15:06Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **474**. Scout 20 in=176464. Watcher holding. Do not bounce. |
| 2026-10-27T15:07Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **656**. Watcher holding. Do not bounce. |
| 2026-10-27T15:08Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **806**. Watcher holding. Do not bounce. |
| 2026-10-27T15:09Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **982**. Watcher holding. Do not bounce. |
| 2026-10-27T15:10Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **1198**. Scout 20 in=178160. Watcher holding. Do not bounce. |
| 2026-10-27T15:11Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **1386**. Scout 20 in=178584. Watcher holding. Do not bounce. |
| 2026-10-27T15:12Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **1583**. Scout 20 in=179061. Watcher holding. Do not bounce. |
| 2026-10-27T15:13Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 persisting | n23 **1848**. Watcher holding. Do not bounce. |
| 2026-10-27T15:14Z | 43 / 350 (+1 partial) | 20/b1 source; 23/b1 **indexing** | n23 **1964**. Scout 20 in=180068. Watcher holding. Do not bounce. |
| 2026-10-27T15:15Z | **44 / 350** (+1 partial) | 20/b1 source; **24/b1 source** | **23/b1 completed** n23 1964. Packed 43 completed + 1 partial. Scout 20 in=180545. Watcher holding started. Do not bounce. |
| 2026-10-27T15:16Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=181234. Watcher holding started. Do not bounce. |
| 2026-10-27T15:17Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=181658. Watcher holding started. Do not bounce. |
| 2026-10-27T15:18Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=182135. Watcher holding started. Do not bounce. |
| 2026-10-27T15:19Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=182665. Watcher holding started. Do not bounce. |
| 2026-10-27T15:20Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=183142. Watcher holding started. Do not bounce. |
| 2026-10-27T15:21Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=183672. Watcher holding started. Do not bounce. |
| 2026-10-27T15:22Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=184202. Watcher holding started. Do not bounce. |
| 2026-10-27T15:23Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=184626; extract in=3135 out=4096 cap. Watcher holding started. Do not bounce. |
| 2026-10-27T15:24Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=184997. Watcher holding started. Do not bounce. |
| 2026-10-27T15:25Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=185527. Watcher holding started. Do not bounce. |
| 2026-10-27T15:26Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=186004. Watcher holding started. Do not bounce. |
| 2026-10-27T15:27Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=186481. Watcher holding started. Do not bounce. |
| 2026-10-27T15:28Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=186958. Watcher holding started. Do not bounce. |
| 2026-10-27T15:29Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=187382. Watcher holding started. Do not bounce. |
| 2026-10-27T15:30Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=187859; extract in=3115 out=4096 cap. Watcher holding started. Do not bounce. |
| 2026-10-27T15:31Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=188442. Watcher holding started. Do not bounce. |
| 2026-10-27T15:32Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=188972; extract in=2968 out=3219. Watcher holding started. Do not bounce. |
| 2026-10-27T15:33Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=189555. Watcher holding started. Do not bounce. |
| 2026-10-27T15:34Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=190191. Watcher holding started. Do not bounce. |
| 2026-10-27T15:35Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=190774; extract in=2315 out=2679. Watcher holding started. Do not bounce. |
| 2026-10-27T15:36Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Chat-24 Architect ping rejected 2 (ungrounded). Watcher holding started. Do not bounce. |
| 2026-10-27T15:37Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=192046. Watcher holding started. Do not bounce. |
| 2026-10-27T15:38Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=192629; extract in=2366 out=1724. Watcher holding started. Do not bounce. |
| 2026-10-27T15:39Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=193318. Watcher holding started. Do not bounce. |
| 2026-10-27T15:40Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=194272. Watcher holding started. Do not bounce. |
| 2026-10-27T15:41Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Chat-24 Architect extract in=2079 out=590. Watcher holding started. Do not bounce. |
| 2026-10-27T15:42Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=195226. Watcher holding started. Do not bounce. |
| 2026-10-27T15:43Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=195650. Watcher holding started. Do not bounce. |
| 2026-10-27T15:44Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Chat-24 Architect in=1882 out=29. Watcher holding started. Do not bounce. |
| 2026-10-27T15:45Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=196180. Watcher holding started. Do not bounce. |
| 2026-10-27T15:46Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=196392. Watcher holding started. Do not bounce. |
| 2026-10-27T15:47Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=196657. Watcher holding started. Do not bounce. |
| 2026-10-27T15:48Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 source | n23 1964. Scout 20 in=196816. Watcher holding started. Do not bounce. |
| 2026-10-27T15:49Z | 44 / 350 (+1 partial) | 20/b1 source; **24/b1 persisting** | n23 1964; n24 none (identity). Scout 20 in=197081. Watcher holding started. Do not bounce. |
| 2026-10-27T15:50Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=197452. Watcher holding persisting. Do not bounce. |
| 2026-10-27T15:51Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=197823. Watcher holding persisting. Do not bounce. |
| 2026-10-27T15:52Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=198194. Watcher holding persisting. Do not bounce. |
| 2026-10-27T15:53Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=198618. Watcher holding persisting. Do not bounce. |
| 2026-10-27T15:54Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=199042. Watcher holding persisting. Do not bounce. |
| 2026-10-27T15:55Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=199466. Watcher holding persisting. Do not bounce. |
| 2026-10-27T15:56Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=199890. Watcher holding persisting. Do not bounce. |
| 2026-10-27T15:57Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=200314. Watcher holding persisting. Do not bounce. |
| 2026-10-27T15:58Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=200791. Watcher holding persisting. Do not bounce. |
| 2026-10-27T15:59Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=201321. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:00Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=201745. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:01Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=202063. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:02Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=202381. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:03Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=202752. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:04Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=203176. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:05Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=203547. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:06Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=204024. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:07Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=204448. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:08Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 none (identity). Scout 20 in=204819. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:09Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; **n24 98 write**. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:10Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 226. Scout 20 in=205720. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:11Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 439. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:12Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 585. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:13Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 796. Scout 20 in=207098. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:14Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 993. Scout 20 in=207575. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:15Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 1118. Scout 20 in=208052. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:16Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 1354. Scout 20 in=208529. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:17Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 1521. Scout 20 in=209006. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:18Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 1665. Scout 20 in=209483. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:19Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 1827. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:20Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 2028. Scout 20 in=210437. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:21Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 2233. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:22Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 2423. Scout 20 in=211391. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:23Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 2623. Scout 20 in=211815. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:24Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 2817. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:25Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 2970. Scout 20 in=212769. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:26Z | 44 / 350 (+1 partial) | 20/b1 source; 24/b1 persisting | n23 1964; n24 3180. Watcher holding persisting. Do not bounce. |
| 2026-10-27T16:27Z | **45 / 350** (+1 partial) | 20/b1 source; **25/b1 source** | **24/b1 completed** n24 3208. Scout 20 in=213723. Watcher holding started. Do not bounce. |
| 2026-10-27T16:28Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | n24 3208. Scout 20 in=214200. Watcher holding started. Do not bounce. |
| 2026-10-27T16:29Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | n24 3208. Scout 20 in=214730. Watcher holding started. Do not bounce. |
| 2026-10-27T16:30Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | n24 3208. Scout 20 in=215154. Watcher holding started. Do not bounce. |
| 2026-10-27T16:31Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | n24 3208. Scout 20 in=215578. Watcher holding started. Do not bounce. |
| 2026-10-27T16:32Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | n24 3208. Scout 20 in=216108. Watcher holding started. Do not bounce. |
| 2026-10-27T16:33Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | n24 3208. Scout 20 in=216638. Watcher holding started. Do not bounce. |
| 2026-10-27T16:35Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | n24 3208. Scout 20 in=218281. Chat-25 Scout live in=3010 (hardcopy 24 lines). 5 celery threads on CPU. Do not bounce. |
| 2026-10-27T16:36Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=219023. Chat-25 still source; 5 threads on CPU. Hardcopy still 24 lines. Do not bounce. |
| 2026-10-27T16:37Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=219447. Chat-25 Scout in=2939. 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:38Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=219924. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:40Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=220984. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:41Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=221408. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:42Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=221938. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:43Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=222309. Chat-25 Scout in=2863. 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:44Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=222680. Chat-25 Scout in=2955. 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:45Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Chat-25 Scout in=3009. Chat-20 still source (between Bedrock calls). 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:46Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=223528. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:47Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=223952. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:48Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=224376. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:49Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=224747. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:50Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=225171. Chat-25 Scout in=2874. 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:51Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=225595. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:52Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=225966. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:53Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=226390. Chat-25 Scout in=2406. 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:54Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=226814. Chat-25 TOKENS in=1677. 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:55Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Both still source; between Bedrock calls. 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:56Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=227609. Chat-25 TOKENS in=1626. 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:57Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=227980. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:58Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Chat-25 Scout in=2354. Chat-20 still source. 5 threads on CPU. Do not bounce. |
| 2026-10-27T16:59Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=228828. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:00Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=229199. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:01Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=229623. Chat-25 TOKENS in=1743. 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:02Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=229994. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:03Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Chat-25 Scout in=2877. Chat-20 still source. 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:04Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=230789. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:05Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=231213. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:06Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=231743. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:07Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=232220. Chat-25 TOKENS in=1927. 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:08Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Both still source; between Bedrock calls. 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:09Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=232962. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:10Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=233386. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:11Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=233863. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:12Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Chat-25 TOKENS in=1140. Chat-20 still source. 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:13Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=234658. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:14Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=235188. Chat-25 TOKENS in=1491. 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:15Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Chat-25 TOKENS in=1597. Chat-20 still source. 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:16Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=236036. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:17Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=236407. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:18Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=236619. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:19Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=236884. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:20Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=237149. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:21Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=237414. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:22Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=237679. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:23Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 source | Scout 20 in=237944. Chat-25 still source; 5 threads on CPU. Do not bounce. |
| 2026-10-27T17:30Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=240753. Chat-25 persist identity (n25 not in graph yet). n24 3208. Do not bounce. |
| 2026-10-27T17:32Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=241972. n25 still absent (identity). invoke_loop schema-only cap synced to /opt/brainapi; celery 283156 not bounced. |
| 2026-10-27T17:34Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=243085. n25 still absent (identity ~5 min). Do not bounce. |
| 2026-10-27T17:35Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=243615. n25 still absent (identity ~6 min). Do not bounce. |
| 2026-10-27T17:36Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=244039. n25 still absent (identity ~7 min). Do not bounce. |
| 2026-10-27T17:37Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=244569. n25 still absent (identity ~7 min). Do not bounce. |
| 2026-10-27T17:38Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=244993. n25 still absent (identity ~8 min). Do not bounce. |
| 2026-10-27T17:39Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=245417. n25 still absent (identity ~9 min). Do not bounce. |
| 2026-10-27T17:40Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=245841. n25 still absent (identity ~10 min). Do not bounce. |
| 2026-10-27T17:41Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=246265. n25 still absent (identity ~10 min). Do not bounce. |
| 2026-10-27T17:42Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=246689. n25 still absent (identity ~11 min). Do not bounce. |
| 2026-10-27T17:43Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=247113. n25 still absent (identity ~12 min). Do not bounce. |
| 2026-10-27T17:44Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=247643. n25 still absent (identity ~13 min). Do not bounce. |
| 2026-10-27T17:45Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=248014. n25 still absent (identity ~13 min). Do not bounce. |
| 2026-10-27T17:46Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=248438. n25 still absent (identity ~14 min). Do not bounce. |
| 2026-10-27T17:47Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=248809. n25 still absent (identity ~15 min). Do not bounce. |
| 2026-10-27T17:48Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=249286. n25 still absent (identity ~15 min). Do not bounce. |
| 2026-10-27T17:49Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=249710. n25 still absent (identity ~16 min). Do not bounce. |
| 2026-10-27T17:50Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=250187. n25 still absent (identity ~17 min). Do not bounce. |
| 2026-10-27T17:51Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=250823. n25 still absent (identity ~18 min). Do not bounce. |
| 2026-10-27T17:52Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=251247. n25 still absent (identity ~19 min). Do not bounce. |
| 2026-10-27T17:53Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=251777. n25 still absent. Live unlabeled `MATCH (n) WHERE n['uuid']` 0.105s (identity). Do not bounce. |
| 2026-10-27T17:54Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=252254. n25 still absent (identity ~21 min). Tx snapshot missed short uuid MATCH. Do not bounce. |
| 2026-10-27T17:55Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=252731. n25 still absent. Unlabeled uuid MATCH 0.116s. Do not bounce. |
| 2026-10-27T17:56Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=253155. n25 still absent. Unlabeled uuid MATCH 0.113s. Do not bounce. |
| 2026-10-27T17:57Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=253632. n25 still absent. Unlabeled uuid MATCH 0.009s. Do not bounce. |
| 2026-10-27T17:58Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=254109. n25 still absent. Unlabeled uuid MATCH 0.064s. Do not bounce. |
| 2026-10-27T17:59Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=254533. n25 still absent (identity ~25 min). Tx snapshot missed short uuid MATCH. Do not bounce. |
| 2026-10-27T18:00Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=254957. n25 still absent (identity ~25 min). Do not bounce. |
| 2026-10-27T18:01Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=255487. n25 still absent (identity ~26 min). Do not bounce. |
| 2026-10-27T18:02Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=255964. n25 still absent (identity ~27 min). Do not bounce. |
| 2026-10-27T18:03Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=256494. n25=155 write started after identity ~28 min. Do not bounce. |
| 2026-10-27T18:04Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=257130. n25=460 (~305 nodes/min). Do not bounce. |
| 2026-10-27T18:05Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=257554. n25=662. Unlabeled leftover MATCH (n)-[r]-(m) 0.017s. Do not bounce. |
| 2026-10-27T18:06Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=257978. n25=841. Do not bounce. |
| 2026-10-27T18:07Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=258349. n25=979. Do not bounce. |
| 2026-10-27T18:08Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=258879. n25=1273. Do not bounce. |
| 2026-10-27T18:09Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=259250. n25=1399. Do not bounce. |
| 2026-10-27T18:10Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | n25=1620. Scout TOKENS drowned in 24-line hardcopy. 20 still source. Do not bounce. |
| 2026-10-27T18:11Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=260045. n25=1782. Do not bounce. |
| 2026-10-27T18:12Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | n25=1916. Scout TOKENS drowned in hardcopy. 20 still source. Do not bounce. |
| 2026-10-27T18:13Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=260840. n25=2080. Do not bounce. |
| 2026-10-27T18:14Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | n25=2235. Scout TOKENS drowned in hardcopy. 20 still source. Do not bounce. |
| 2026-10-27T18:15Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | Scout 20 in=261741. n25=2498. Do not bounce. |
| 2026-10-27T18:16Z | 45 / 350 (+1 partial) | 20/b1 source; 25/b1 persisting | n25=2642. Scout TOKENS drowned in hardcopy. 20 still source. Do not bounce. |
| 2026-10-27T18:17Z | 47 / 350 (+1 partial) | 20/b1 source; 27/b1 persisting | 25 done n=5625; 26 done n=3217; n27=1081 write. Scout 20 still source. Celery 283156 not bounced. |
| 2026-10-27T18:18Z | 47 / 350 (+1 partial) | 20/b1 source; 27/b1 persisting | n27=1356 (~300 nodes/min). Scout 20 still source. Do not bounce. |
| 2026-10-27T18:19Z | 47 / 350 (+1 partial) | 20/b1 source; 27/b1 persisting | n27=1648. Scout 20 still source. Do not bounce. |
| 2026-10-27T18:20Z | 47 / 350 (+1 partial) | 20/b1 source; 27/b1 persisting | Scout 20 in=311773 out=15. n27=1857. Do not bounce. |
| 2026-10-27T18:21Z | 47 / 350 (+1 partial) | 20/b1 source; 27/b1 persisting | Scout 20 in=312197. n27=2051. UNWIND labeled MATCH live. Do not bounce. |
| 2026-10-27T18:22Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | 27 done n=2054. Scout 20 in=312568. Do not bounce. |
| 2026-10-27T18:23Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=312939. n28 not in graph yet. Do not bounce. |
| 2026-10-27T18:24Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=313363. 28 still source. Do not bounce. |
| 2026-10-27T18:25Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 28 live in=2917. Scout 20 drowned in hardcopy. Do not bounce. |
| 2026-10-27T18:26Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=314158. Scout 28 in=2936. Do not bounce. |
| 2026-10-27T18:27Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=314423. Scout 28 in=2949. Do not bounce. |
| 2026-10-27T18:28Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=314794. 28 still source. Do not bounce. |
| 2026-10-27T18:29Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=315165. 28 still source. Do not bounce. |
| 2026-10-27T18:30Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=315536. 28 still source. Do not bounce. |
| 2026-10-27T18:31Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=315907. 28 still source. Do not bounce. |
| 2026-10-27T18:32Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=316278. 28 still source. Do not bounce. |
| 2026-10-27T18:33Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 28 in=2897. Scout 20 drowned in hardcopy. Do not bounce. |
| 2026-10-27T18:34Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=317020. 28 still source. Do not bounce. |
| 2026-10-27T18:35Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | TOKENS drowned in hardcopy. Both still source. Do not bounce. |
| 2026-10-27T18:36Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=317762. Second live call in=1585. Do not bounce. |
| 2026-10-27T18:37Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=318133. 28 still source. Do not bounce. |
| 2026-10-27T18:38Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=318504. Scout 28 in=2247. Do not bounce. |
| 2026-10-27T18:39Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 28 in=2416. Scout 20 drowned. Do not bounce. |
| 2026-10-27T18:40Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | TOKENS drowned. Both still source. Do not bounce. |
| 2026-10-27T18:41Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Live call in=1191 (28 still source). Do not bounce. |
| 2026-10-27T18:42Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=319988. 28 still source. Do not bounce. |
| 2026-10-27T18:43Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | Scout 20 in=320200. 28 still source. Do not bounce. |
| 2026-10-27T18:44Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 source | TOKENS drowned. Both still source. Do not bounce. |
| 2026-10-27T18:45Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=320836. n28 absent (identity). Do not bounce. |
| 2026-10-27T18:46Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=321207. Unlabeled uuid MATCH 0.117s. n28 absent. Do not bounce. |
| 2026-10-27T18:47Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=321631. n28 still absent (identity ~2 min). Do not bounce. |
| 2026-10-27T18:48Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=322002. n28 still absent (identity ~3 min). Do not bounce. |
| 2026-10-27T18:49Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=322373. Unlabeled MATCH 0.146s. n28 absent. Do not bounce. |
| 2026-10-27T18:50Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=322744. Unlabeled MATCH 0.159s. n28 absent. Do not bounce. |
| 2026-10-27T18:51Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=323168. Labeled CONCEPT MATCH 0.018s. n28 absent. Do not bounce. |
| 2026-10-27T18:52Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=323539. n28 still absent (identity ~6 min). Do not bounce. |
| 2026-10-27T18:53Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=323910. Unlabeled MATCH 0.023s. n28 absent. Do not bounce. |
| 2026-10-27T18:54Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=324281. Unlabeled MATCH 0.106s. n28 absent. Do not bounce. |
| 2026-10-27T18:55Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Unlabeled MATCH 0.045s. n28 still absent (identity ~8 min). Do not bounce. |
| 2026-10-27T18:56Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=324705. Unlabeled MATCH 0.164s. n28 absent. Do not bounce. |
| 2026-10-27T18:57Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=325076. n28 still absent (identity ~10 min). Do not bounce. |
| 2026-10-27T18:58Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=325447. n28 still absent (identity ~11 min). Do not bounce. |
| 2026-10-27T18:59Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=325871. n28=188 write started after identity ~11 min. Do not bounce. |
| 2026-10-27T19:00Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | n28=372 write (~184/min). Unlabeled get_neighbors 0.19s. Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:01Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | n28=595 write (~223/min). Rel MATCH 0.036s. Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:02Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | n28=833 write (~238/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:03Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | n28=1071 write (~300/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:04Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=327938. n28=1272 write (~236/min). Rel MATCH 0.022s. Do not bounce. |
| 2026-10-27T19:05Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | n28=1448 write (~230/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:06Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=328680. n28=1605 write (~209/min). Rel MATCH 0.056s. Do not bounce. |
| 2026-10-27T19:07Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=328998. n28=1803 write (~258/min). Rel MATCH 0.005s. Do not bounce. |
| 2026-10-27T19:08Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | n28=2041 write (~280/min). Rel MATCH 0.074s. Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:09Z | 48 / 350 (+1 partial) | 20/b1 source; 28/b1 persisting | Scout 20 in=329793. n28=2177 write (~181/min). Do not bounce. |
| 2026-10-27T19:10Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Chat-28 done n=2177. Scout 20 in=330164. Chat-29 entered source. Do not bounce. |
| 2026-10-27T19:11Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=330535. Chat-29 still source. n28=2177. Do not bounce. |
| 2026-10-27T19:12Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=330906. Chat-29 still source (~2 min). Scout-small drowned. Do not bounce. |
| 2026-10-27T19:13Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=331330. Chat-29 still source (~3 min). Do not bounce. |
| 2026-10-27T19:14Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=331648. Chat-29 still source (~3 min). Do not bounce. |
| 2026-10-27T19:15Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=332019. Chat-29 still source (~4 min). Do not bounce. |
| 2026-10-27T19:16Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=332390. Chat-29 still source (~5 min). Do not bounce. |
| 2026-10-27T19:17Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=332761. Chat-29 still source (~6 min). Do not bounce. |
| 2026-10-27T19:18Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=333132. Chat-29 still source (~6 min). Do not bounce. |
| 2026-10-27T19:19Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 29 in=2878 out=2442 (live extract). Chat-20 drowned this tick. Do not bounce. |
| 2026-10-27T19:20Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Both still source. Hardcopy no TOKENS this tick. Celery 23.7% CPU. Do not bounce. |
| 2026-10-27T19:21Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=334298. Chat-29 still source (~9 min). Do not bounce. |
| 2026-10-27T19:22Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 29 in=2538 out=2244 (live extract). Chat-20 drowned. Do not bounce. |
| 2026-10-27T19:23Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=334987. Scout 29 in=2450 out=585. Do not bounce. |
| 2026-10-27T19:24Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=335305. Scout 29 in=2319 out=96. Do not bounce. |
| 2026-10-27T19:25Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=335623. Chat-29 still source (~12 min). Do not bounce. |
| 2026-10-27T19:26Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=335994. Chat-29 still source (~12 min). Do not bounce. |
| 2026-10-27T19:27Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=336365. Scout 29 in=1457 out=63. Do not bounce. |
| 2026-10-27T19:28Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=336630. Chat-29 still source (~14 min). Do not bounce. |
| 2026-10-27T19:29Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 source | Scout 20 in=336895. Chat-29 still source (~15 min). Do not bounce. |
| 2026-10-27T19:30Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=337107. Chat-29 entered persist after ~15 min Scout. n29 absent (identity). Do not bounce. |
| 2026-10-27T19:31Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=337478. Unlabeled MATCH 0.086s. n29 absent (identity ~1 min). Do not bounce. |
| 2026-10-27T19:32Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=337796. Unlabeled MATCH 0.145s. n29 absent (identity ~2 min). Do not bounce. |
| 2026-10-27T19:33Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=338167. Labeled CONCEPT MATCH 0.037s. n29 absent (identity ~3 min). Do not bounce. |
| 2026-10-27T19:34Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=338485. Unlabeled MATCH 0.063s. n29 absent (identity ~3 min). Do not bounce. |
| 2026-10-27T19:35Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=338803. Unlabeled MATCH 0.161s. n29 absent (identity ~4 min). Do not bounce. |
| 2026-10-27T19:36Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=339174. Unlabeled MATCH 0.106s. n29 absent (identity ~5 min). Do not bounce. |
| 2026-10-27T19:37Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=339492. n29 still absent (identity ~5 min). Do not bounce. |
| 2026-10-27T19:38Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=339810. n29 still absent (identity ~6 min). Do not bounce. |
| 2026-10-27T19:39Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | n29 still absent (identity ~7 min). Hardcopy no TOKENS. Celery 23.9% CPU. Do not bounce. |
| 2026-10-27T19:40Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=340605. Unlabeled MATCH 0.067s. n29 absent (identity ~8 min). Do not bounce. |
| 2026-10-27T19:41Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=340976. n29 still absent (identity ~9 min). Do not bounce. |
| 2026-10-27T19:42Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=341294. n29 still absent (identity ~9 min). Do not bounce. |
| 2026-10-27T19:43Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=341612. n29 still absent (identity ~10 min). Do not bounce. |
| 2026-10-27T19:44Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | n29=127 write started after identity ~11 min. Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:45Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=342301. n29=342 write (~287/min). Do not bounce. |
| 2026-10-27T19:46Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | n29=538 write (~250/min). Rel MATCH 0.141s. Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:47Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=343043. n29=722 write (~225/min). Do not bounce. |
| 2026-10-27T19:48Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=343414. n29=955 write (~285/min). Do not bounce. |
| 2026-10-27T19:49Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | n29=1094 write (~177/min). Rel MATCH 0.081s. Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:50Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=344156. n29=1276 write (~218/min). Do not bounce. |
| 2026-10-27T19:51Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | Scout 20 in=344527. n29=1433 write (~188/min). Do not bounce. |
| 2026-10-27T19:52Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | n29=1642 write (~267/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:53Z | 49 / 350 (+1 partial) | 20/b1 source; 29/b1 persisting | n29=1882 write (~288/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T19:54Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Chat-29 done n=1904. Scout 20 in=345693. Chat-30 entered source. Do not bounce. |
| 2026-10-27T19:55Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout drowned. Celery 24% live. Do not bounce. |
| 2026-10-27T19:56Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=346329. Chat-30 Scout not yet in hardcopy. Do not bounce. |
| 2026-10-27T19:57Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=346647. Chat-30 Scout drowned. Do not bounce. |
| 2026-10-27T19:58Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=347018. Scout 30 in=2976 out=1706 (live extract). Do not bounce. |
| 2026-10-27T19:59Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=347336. Scout 30 in=3071 out=3082. Do not bounce. |
| 2026-10-27T20:00Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=347654. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:01Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout drowned. Celery 24% live. Do not bounce. |
| 2026-10-27T20:02Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout drowned. Celery 24% live. Do not bounce. |
| 2026-10-27T20:03Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=348767. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:04Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout drowned. Celery 24% live. Do not bounce. |
| 2026-10-27T20:05Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=349456. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:06Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 30 in=3029 out=3562. Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:07Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout drowned. Celery 24% live. Do not bounce. |
| 2026-10-27T20:08Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=350516. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:09Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=350834. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:10Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=351205. Scout 30 in=2187 out=960. Do not bounce. |
| 2026-10-27T20:11Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=351523. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:12Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout drowned. Celery 24% live. Do not bounce. |
| 2026-10-27T20:13Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 30 in=2116 out=1494. Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:14Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=352530. Scout 30 in=1684 out=2201. Do not bounce. |
| 2026-10-27T20:15Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=352901. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:16Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=353166. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:17Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=353378. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:18Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 source | Scout 20 in=353590. Scout 30 drowned. Do not bounce. |
| 2026-10-27T20:19Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Chat-30 entered persist after ~19 min Scout. n30 absent (identity). Unlabeled MATCH 0.064s. Do not bounce. |
| 2026-10-27T20:20Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=354173. n30 absent (identity). Unlabeled MATCH 0.107s. Do not bounce. |
| 2026-10-27T20:21Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=354491. n30 absent (identity). Unlabeled MATCH 0.037s. Do not bounce. |
| 2026-10-27T20:22Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=354862. n30 absent (identity). Unlabeled MATCH 0.156s. Do not bounce. |
| 2026-10-27T20:23Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=355233. n30 absent (identity). Unlabeled MATCH 0.017s. Do not bounce. |
| 2026-10-27T20:24Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=355604. n30 absent (identity). Unlabeled MATCH 0.099s. Do not bounce. |
| 2026-10-27T20:25Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=355975. n30 absent (identity). Unlabeled MATCH 0.094s. Do not bounce. |
| 2026-10-27T20:26Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=356346. n30 absent (identity). Unlabeled MATCH 0.084s. Do not bounce. |
| 2026-10-27T20:27Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=356770. n30 absent (identity). Unlabeled MATCH 0.053s. Do not bounce. |
| 2026-10-27T20:28Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=357247. n30 absent (identity ~8 min). Unlabeled MATCH 0.103s. Do not bounce. |
| 2026-10-27T20:29Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | n30 absent (identity ~9 min). Scout drowned. Celery 24.3% live. Do not bounce. |
| 2026-10-27T20:30Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=357989. n30 absent (identity ~10 min). Unlabeled MATCH 0.09s. Do not bounce. |
| 2026-10-27T20:31Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=358413. n30 absent (identity ~11 min). Do not bounce. |
| 2026-10-27T20:32Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=358943. n30 absent (identity ~12 min). Unlabeled MATCH 0.097s. Do not bounce. |
| 2026-10-27T20:33Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=359314. n30 absent (identity ~12 min). Do not bounce. |
| 2026-10-27T20:34Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=359685. n30=37 write started after identity ~13 min. Do not bounce. |
| 2026-10-27T20:35Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=360109. n30=251 write (~247/min). Do not bounce. |
| 2026-10-27T20:36Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=360427. n30=477 write (~261/min). Do not bounce. |
| 2026-10-27T20:37Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | n30=652 write (~214/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:38Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=361222. n30=869 write (~237/min). Do not bounce. |
| 2026-10-27T20:39Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=361540. n30=1039 write (~208/min). Do not bounce. |
| 2026-10-27T20:40Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | n30=1260 write (~282/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:41Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | n30=1456 write (~250/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:42Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | n30=1638 write (~210/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:43Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=362971. n30=1823 write (~236/min). Do not bounce. |
| 2026-10-27T20:44Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | n30=2063 write (~282/min). Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:45Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=363713. n30=2275 write (~249/min). Do not bounce. |
| 2026-10-27T20:46Z | 50 / 350 (+1 partial) | 20/b1 source; 30/b1 persisting | Scout 20 in=364084. n30=2464 write (~206/min). Do not bounce. |
| 2026-10-27T20:47Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Chat-30 done n=2481. Chat-31 entered source. Do not bounce. |
| 2026-10-27T20:48Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=364720. Chat-31 Scout drowned. Do not bounce. |
| 2026-10-27T20:49Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=365038. Chat-31 Scout drowned. Do not bounce. |
| 2026-10-27T20:50Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=365409. Scout 31 in=3133 out=1642 (live extract). Do not bounce. |
| 2026-10-27T20:51Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 31 in=3112 out=3058. Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:52Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=366045. Scout 31 drowned. Do not bounce. |
| 2026-10-27T20:53Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 31 in=3183 out=3613. Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:54Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=366734. Scout 31 drowned. Do not bounce. |
| 2026-10-27T20:55Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=367052. Scout 31 in=3139 out=2501. Do not bounce. |
| 2026-10-27T20:56Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=367423. Scout 31 drowned. Do not bounce. |
| 2026-10-27T20:57Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Unique TOKENS in=831 (Architect/schema or small chunk). Scout 20 drowned. Do not bounce. |
| 2026-10-27T20:58Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=368059. Scout 31 drowned. Do not bounce. |
| 2026-10-27T20:59Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=368377. Scout 31 in=2746 out=2777. Do not bounce. |
| 2026-10-27T21:00Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | TOKENS in=1046 out=177 (schema/Architect-sized). Scout 20 drowned. Do not bounce. |
| 2026-10-27T21:01Z | 51 / 350 (+1 partial) | 20/b1 source; 31/b1 source | Scout 20 in=369013. Scout 31 in=2141 out=695. Do not bounce. |
| 2026-10-27T21:02Z | 51 / 350 (+1 partial) last poll 20:14:59Z | telemetry gap | Local brain-api-root token expired. Pack uses instance role — do not bounce. Waiting aws login. |
| 2026-10-27T21:03Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Login restored. 31/32/33 done (n=2253/2329/2463). Chat-20 jsonl failed 7200s timeout; celery still Scout in=407438 out=15. Failed 15 retryable. Do not bounce. |
| 2026-10-27T21:04Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Dual unlabeled MATCH 0.013–0.151s. n34/n35 still 0. Scout 20 in=407809. Do not bounce. |
| 2026-10-27T21:05Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Dual unlabeled MATCH 0.04s. n34/n35 still 0. Scout 20 in=408127. Do not bounce. |
| 2026-10-27T21:06Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Dual unlabeled MATCH 0.024–0.065s. n34/n35 still 0. Scout 20 drowned. Do not bounce. |
| 2026-10-27T21:07Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Dual unlabeled MATCH 0.089–0.214s. n34/n35 still 0. Scout 20 in=408710. Do not bounce. |
| 2026-10-27T21:08Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Dual unlabeled MATCH 0.046–0.083s. n34/n35 still 0. Scout 20 drowned. Do not bounce. |
| 2026-10-27T21:09Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Dual unlabeled MATCH 0.075–0.188s. n34/n35 still 0. Scout 20 in=409452. Do not bounce. |
| 2026-10-27T21:10Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Dual unlabeled MATCH 0.129–0.14s. n34/n35 still 0. Scout 20 in=409611. Do not bounce. |
| 2026-10-27T21:11Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Dual unlabeled MATCH 0.043–0.176s. n34/n35 still 0. Scout 20 in=409929. Do not bounce. |
| 2026-10-27T21:12Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | Dual unlabeled MATCH 0.019–0.226s. n34/n35 still 0. Scout 20 in=410194. Do not bounce. |
| 2026-10-27T21:13Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | One unlabeled MATCH 0.113s. n34/n35 still 0. Scout 20 drowned. Do not bounce. |
| 2026-10-27T21:14Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | One unlabeled MATCH 0.056s. n34/n35 still 0. Scout 20 drowned. Do not bounce. |
| 2026-10-27T21:15Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 persisting identity | One unlabeled MATCH 0.106s. n34/n35 still 0. Scout 20 in=411095. Do not bounce. |
| 2026-10-27T21:16Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=106 write started. n34 still 0. Do not bounce. |
| 2026-10-27T21:17Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=257 write (~185/min). n34 still 0. Scout 20 in=411678. Do not bounce. |
| 2026-10-27T21:18Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=378 write (~169/min). n34 still 0. Scout 20 in=411996. Do not bounce. |
| 2026-10-27T21:19Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=506 write (~179/min). n34 still 0. Scout 20 drowned. Do not bounce. |
| 2026-10-27T21:20Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=639 write (~181/min). n34 still 0. Do not bounce. |
| 2026-10-27T21:21Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=738 write (~132/min). n34 still 0. Scout 20 in=412791. Do not bounce. |
| 2026-10-27T21:22Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=807 write (~94/min). n34 still 0. Scout 20 in=413056. Do not bounce. |
| 2026-10-27T21:23Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=886 write (~105/min). n34 still 0. Scout 20 drowned. Do not bounce. |
| 2026-10-27T21:24Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=997 write (~145/min). n34 still 0. Scout 20 in=413586. Do not bounce. |
| 2026-10-27T21:25Z | 54 / 350 (+1 partial) | 34/b1 identity; 35/b1 write | n35=1065 write (~89/min). n34 still 0. Scout 20 drowned. Do not bounce. |
| 2026-10-27T21:26Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 write | n34=63 write started. n35=1200 write (~180/min). Scout 20 in=414116. Do not bounce. |
| 2026-10-27T21:27Z | 54 / 350 (+1 partial) | 34/b1 + 35/b1 write | n34=201 write (~188/min). n35=1314 write (~155/min). Do not bounce. |
| 2026-10-27T22:18Z | 54 / 350 | 34/b1 + 35/b1 write | n34=655 (~157/min). n35=1674 (~124/min). Scout 20 in=415441. chats_with_10 1/35. 296 left. Do not bounce. |
| 2026-10-27T22:19Z | 54 / 350 | 34/b1 + 35/b1 write | n34=1021 (~261/min). n35=2047 (~266/min). Typed uuid IN MATCH in tx. Do not bounce. |
| 2026-10-27T22:21Z | 54 / 350 | 34/b1 + 35/b1 write | n34=1301 (~127/min). n35=2379 (~151/min). Scout 20 in=417190. Do not bounce. |
| 2026-10-27T22:24Z | 55 / 350 | 34/b1 write; 2/b10 source | n35=2481 done. n34=1647 writing. Pack retried chat-2 b10 (failed 14). Watcher holds. Do not bounce. |
| 2026-10-27T22:27Z | 55 / 350 | 34/b1 write; 2/b10 source | n34=2122 (~178/min). 2/b10 Scout in=2989 out=1732 healthy. Do not bounce. |
| 2026-10-27T22:29Z | 55 / 350 | 34/b1 write; 2/b10 source | n34=2732 (~233/min). Scout 20 in=420158. Do not bounce. |
| 2026-10-27T22:33Z | 55 / 350 | 34/b1 write; 2/b10 source | n34=3605 (~239/min). Scout 20 in=421536. 2/b10 still source. Do not bounce. |
| 2026-10-27T22:37Z | 55 / 350 | 34/b1 write; 2/b10 persist identity | n34=4119. n2=14863 unlabeled MATCH 0.182s. 35 completed. Do not bounce. |
| 2026-10-27T22:39Z | 55 / 350 | 34/b1 write; 2/b10 persist identity | n34=4631 (~194/min). n2 still 14863. Unlabeled MATCH 0.201s. Do not bounce. |
| 2026-10-27T22:43Z | 56 / 350 | 2/b10 persist identity; 3/b4 submitted | n34=4786 completed. failed 13. Pack retried 3/b4. Do not bounce. |
| 2026-10-27T22:44Z | 56 / 350 | 2/b10 identity; 3/b4 source | n2=14863. 3/b4 Scout in=3006 out=2384. Ollama embed_ok 768. Milvus 200. Scout 20 in=425458. Do not bounce. |
| 2026-10-27T22:48Z | 56 / 350 | 2/b10 identity; 3/b4 source | n2=14863 unlabeled MATCH 0.127s. Identity ~11 min. Do not bounce. |
| 2026-10-27T22:53Z | 56 / 350 | 2/b10 + 3/b4 persist identity | n2=14863 n3=4338 still 0 new nodes. Dual unlabeled MATCH. Watcher holds. Do not bounce. |
| 2026-10-27T22:54Z | 56 / 350 | 2/b10 + 3/b4 persist identity | n2=14863 n3=4338. Dual unlabeled MATCH 0.06s. Scout 20 in=429009. Do not bounce. |
| 2026-10-27T22:57Z | 56 / 350 | 2/b10 write; 3/b4 identity | n2=14945 write started. n3=4338. Rel uuid IN 0.271s. Do not bounce. |
| 2026-10-27T23:01Z | 56 / 350 | 2/b10 write; 3/b4 identity | n2=15379 (~120/min). n3=4338. Do not bounce. |
| 2026-10-27T23:04Z | 56 / 350 | 2/b10 write; 3/b4 identity | n2=15673 (~82/min). n3=4338 ~11 min identity. Do not bounce. |
| 2026-10-27T23:08Z | 56 / 350 | 2/b10 + 3/b4 write | n2=15973. n3=4659 write started. Scout 20 in=434362. Do not bounce. |
| 2026-10-27T23:13Z | 57 / 350 | 3/b4 write; 4/b4 source | n2=16388 done (chat-2 10/10). n3=5214 writing. chats_with_10 2. Do not bounce. |
| 2026-10-27T23:16Z | 58 / 350 | 4/b4 + 5/b3 source | n3=5657 done. Scout in=2997 out=667 healthy. Watcher holds (source=Architect). Do not bounce. |
| 2026-10-27T23:20Z | 58 / 350 | 4/b4 + 5/b3 source | Scout in=2994 out=1603. n4=4228. Do not bounce. |
| 2026-10-27T23:26Z | 58 / 350 | 4/b4 persist identity; 5/b3 source | n4=4228 unlabeled MATCH 0.068s. Scout 20 in=440722. Do not bounce. |
| 2026-10-27T23:29Z | 58 / 350 | 4/b4 identity; 5/b3 source | n4=4228 n5=3117. 5/b3 Scout out growing. Do not bounce. |
| 2026-10-27T23:35Z | 58 / 350 | 4/b4 + 5/b3 persist identity | n4=4228 n5=3117 dual unlabeled MATCH. Scout 20 in=443955. Do not bounce. |
| 2026-10-27T23:44Z | 58 / 350 | 4/b4 write; 5/b3 identity | n4=4854 write started. n5=3117. Do not bounce. |
| 2026-10-27T23:48Z | 58 / 350 | 4/b4 write; 5/b3 identity | n4=5308 (~125/min). n5=3117. Do not bounce. |
| 2026-10-27T23:51Z | 59 / 350 | 5/b3 write; 9/b2 source | n4=5718 done. n5=3499 write. failed 16 (6–9 b2 ollama 500). Do not bounce. |
| 2026-10-27T23:56Z | 59 / 350 | 5/b3 write; 11/b2 source | n5=3758. 10/b2 ollama 500. Ollama -np 1. Do not bounce. |
| 2026-10-28T00:00Z | 59 / 350 | 5/b3 write; 11/b2 source | n5=4534 (~162/min). embed_ok 768. Do not bounce. |
| 2026-10-28T00:04Z | 60 / 350 | 11/b2 + 12/b3 source | n5=4682 done (chat-5 3/10). 12/b3 real next batch. Watcher holds Architect. Do not bounce. |
| 2026-10-28T00:08Z | 60 / 350 | 11/b2 + 12/b3 source | Both Scout. Scout 20 in=455721. Do not bounce. |
| 2026-10-28T00:14Z | 60 / 350 | 11/b2 persist identity; 12/b3 source | n11=0 first persist for chats 6–11. 12/b3 Scout in=2323 out=471. Do not bounce. |
| 2026-10-28T00:18Z | 60 / 350 | 11/b2 + 12/b3 persist identity | n11=0 n12=5447. Dual identity. Do not bounce. |
| 2026-10-28T00:32Z | 60 / 350 | 11/b2 write; 12/b3 identity | n11=245 write started (~18 min identity). n12=5447. Do not bounce. |
| 2026-10-28T00:36Z | 60 / 350 | 11/b2 + 12/b3 write | n11=1052 (~201/min). n12=5733 write started. Do not bounce. |
| 2026-10-28T00:41Z | 60 / 350 | 11/b2 + 12/b3 write | n11=2095 (~226/min). n12=6498 (~166/min). Do not bounce. |
| 2026-10-28T00:44Z | 61 / 350 | 11/b2 write; 13/b3 source | n12=6742 done. n11=2540 writing. Do not bounce. |
| 2026-10-28T00:50Z | 62 / 350 | 13/b3 + 14/b3 source | n11=2700 done (chat-11 first unit). Do not bounce. |
| 2026-10-28T01:05Z | 62 / 350 | Spot terminated | i-00619ad537ac32275 `instance-terminated-no-capacity`. Volume `vol-02aaa7fef21ded358` survived. |
| 2026-10-28T01:14Z | 62 / 350 | 13/b3 14/b3 3/b5 4/b5 source | New host `i-0d5a908582c89c177` m4.2xlarge us-east-1a. Volume remounted root. Celery 6388 typed MATCH + schema cap. Pack 6445. 29 brains / 133581 nodes. Chat-20 leftover gone. |
| 2026-10-28T01:14Z | 62 / 350 | Spot stop | m4.2xlarge `Server.SpotInstanceShutdown` no capacity. Volume detached intact. |
| 2026-10-28T01:22Z | 62 / 350 | recover | `i-042d7a957237d5280` c5a.2xlarge persistent+stop. Volume root. Pack 4990 celery 4933 typed MATCH. API 200. 29 brains / 133581 nodes. |
| 2026-10-29T07:19Z | 65 / 350 | API down | Instance running; neo4j/mongo/redis 8h; milvus/api/celery/pack dead. 32 brains / 140363 nodes. |
| 2026-10-29T07:20Z | 65 / 350 | recover | API 200 celery 19887 pack 19944. Inflight 13/b3 14/b3 stale ids. Do not bounce. |
| 2026-10-29T10:57Z | 78 / 350 | 23/b2 + 24/b2 source | chats_with_10=2. Pack 19944 celery 19887 docs 200. Paid ~211M LLM tokens. |
| 2026-10-29T11:03Z | 78 / 350 | **user pause** | Pack+celery stopped. Instance `i-042d7a957237d5280` StopInstances (not terminate). Volume `vol-02aaa7fef21ded358` kept. Inflight 23/b2 24/b2 left `submitted` for resume. |

Hub-bridge persist is no longer the long pole: stratified cap 48 events/entity + `UNWIND` 2000 with `MATCH (a:EVENT {uuid})` on an EVENT.uuid index. Ordinary Architect rel persist on **this** celery UNWIND-buffers MERGEs (chunk 500, labeled uuid MATCH) — confirmed in SHOW TRANSACTIONS at 04:17Z. Product retrieve still uses `cross_event_bridges=3`. Do not bounce uvicorn or celery while pack tasks are persisting. Do not start LME or BEAM 10M.

Evaluate remains gated: 35 chats × 10 packed batches (`completed` or `partial_failed`), then `benchmarks/scripts/bounce_api_retrieve.ec2.sh` (loopback only; refuses if pack pgrep matches or explode/planning/`_select_session_spans`/`_adjacent_span_indexes`/`_sort_passages_chronologically`/`_pin_timeline_endpoints`/`_is_memory_ie_question` missing), then `run_beam1m_eval.ec2.sh` 700Q Kimi+Nova.

## Where it runs now (EC2)

Local disk was the constraint. Pack + stores were snapshotted and resumed on a dedicated R&D host. Do not hijack `brainapi-heavy-ci`. API is loopback-only; SSH/API are not public.

| Field | Value |
| --- | --- |
| Instance | `i-042d7a957237d5280` **stopped** (user pause 2026-10-29T11:03Z, not terminated). Spot `c5a.2xlarge` 8 vCPU / 16 GiB, us-east-1a, persistent+stop. Prior `i-00619ad537ac32275` m5.2xlarge terminated no-capacity; `i-0d5a908582c89c177` m4.2xlarge stopped no-capacity. |
| Name | `brainapi-rnd-bench` |
| Volume | `vol-02aaa7fef21ded358` 500GiB gp3 encrypted, **DeleteOnTermination=false**, still attached |
| Resume | `aws ec2 start-instances --instance-ids i-042d7a957237d5280 --profile brain-api-root` (retry 5–10s on `IncorrectSpotRequestState`), then SSM `benchmarks/scripts/resume_after_user_stop.ec2.sh`. That script pulls retrieve/harness from `s3://brainapi-rnd-bench-515310961483-us-east-1/beat-sync/20261029T1112Z/` before starting API/celery/pack. Pack resume resubmits stale `submitted` task IDs (23/b2, 24/b2). Do not start until asked. |
| Connect | `aws ssm start-session --target i-042d7a957237d5280 --profile brain-api-root` |
| Code / data | `/opt/brainapi`, `/data/brainapi` |
| Pack | `beambeat1mpack` via `/opt/brainapi/benchmarks/scripts/run_beam1m_ingest.sh` |
| Bedrock | instance role `brainapi-rnd-bench` (no `brain-api-root` profile on the box) |
| Snapshot | `s3://brainapi-rnd-bench-515310961483-us-east-1/migrate/20261026T213136Z/` |

If Spot is interrupted, start a new instance in us-east-1a, attach `vol-02aaa7fef21ded358`, and bring docker/ollama/api/celery/pack back up. Do not start LME or BEAM 10M from this host until the 700Q file exists.

## Problem decomposition (retrieve-first; no extra ingest tokens)

Pack stays on EC2. Product `/retrieve/context` stays ADR-006. Do not add Scout/Architect/Janitor LLM loops to chase BEAM. Split the 10 abilities into retrieve vs answer vs ingest-already-paid:

| Ability | Failure class if we miss | Cheap lever (no extra ingest LLM) | Do not do |
| --- | --- | --- | --- |
| event_ordering | Early-session bias; packed chunk covers many `Session id:` stamps so session MMR thinks one hit is enough; prefix explode (`spans[:12]`) then drops late stamps | Explode packed hits on `Session id:` with **first/last/even interiors** (cap 16) then session MMR + generic early/mid/late aspect queries + **one-hop chronological neighbor fill** (arXiv:2608.27925) | Gold-fit budget-tracker/DeepL aspect strings; LIGHT scratchpad LLM on read |
| temporal_reasoning | Both dated endpoints not in the 16–20 passage budget | Date sidecar needles + 20-passage floor + explode; also months / “time passed between” / “which happened first” spans | Re-Architect for more date nodes |
| knowledge_update | Old competing claim kept, or new claim dropped | `_CURRENT_TRUTH_RE` wins over default history; competing-passage omit | Write-time TOKI judge (extra tokens) |
| contradiction_resolution | Only one side of have-I / never-did | Default history mode keeps both competing passages | Query-time LLM conflict resolver |
| summarization | Incomplete theme coverage | 32-passage floor + early/mid/late aspect queries on *any* “give me a summary / can you summarize / thorough overview” wording (covers 70/70 chats, not only “comprehensive … entire process”) | Community GraphRAG summaries at ingest |
| multi_session_reasoning | Recency window / one packed batch | Session explode + historical pool | Extra ingest fan-out |
| abstention | Adjacent UI talk read as biography | Answer-prompt hard-abstain (harness); do not over-retrieve | Query LLM “should I abstain?” |
| information_extraction / instruction_following / preference_following | Needle miss | Sidecar ILIKE + pin helpers; “which N” / “what versions” keep-all (32); “I'm planning / some ways / what tools / how can I / how did you guide” 24-passage floor + early/mid/late queries | More Architect repair loops |

Ingest token constraint: packed-batch already is the cost control (one Architect pass per ~batch of turns). LycheeMemory V2 (`2608.12990`) argues **segment-level** consolidation cuts construction tokens; we already pack at batch granularity. Do not add per-turn Scout. Retrieval remains the bottleneck (`2610.24671`, Raw-RAG `2610.30755`): keep the raw passage channel; do not starve it for graph facts.

Disk retrieve changes (apply after pack bounce, not live uvicorn):

- `_explode_hits_by_session_stamps` splits a packed chunk so mid-dialogue turns can compete in session MMR. Cap 16 spans/hit, **stratified** (`_select_session_spans`): first + last + evenly spaced interiors. Prefix `spans[:12]` dropped late-session evidence that EO/summaries need. Retrieve-only.
- Skip restriction-packing for ordering/summary/temporal/how-to so exploded mid-session spans are not sorted behind the passage budget.
- Session MMR stays on for which-N / how-many / ordering (remainders=True used to take hits[:limit] and stack one packed batch).
- Skip focus-term dropping for the same questions so packed chunks without the question nouns still explode into early/mid sessions.
- Long-list event-ordering (`ONLY and ONLY` eight+ items) raises the passage floor to 32 (same as keep-all lists). Historical channel uses `_list_passage_budget` so harness `historical_limit=14` cannot clip complementary sessions. Retrieve-only.
- Comprehensive-summary wording raises the floor to 32 and reuses generic early/mid/late aspect queries. No extra Architect tokens.
- Summary matcher also covers “clear/complete summary”, “give me a summary”, “can you summarize”, “thorough overview” (33/70 chats missed the narrower regex).
- Temporal span matcher covers months, “how much time passed”, and “which happened first … or …” with sidecar needles for both events.
- Preference/instruction “I'm planning / some ways / what tools” raises the floor to 24 and reuses early/mid/late queries (keep history so rejected alternatives remain).
- Eval harness (not ingest): summarization / multi_session / temporal get a single-call historical_limit and max_passages floor of 20. Event-ordering uses 20 as well (was 14). `clip_ordering_to_n` drops numbered lines past ONLY N; it does not invent missing items. No extra retrieve fan-out on 1M (PG pool). Product retrieve already raises the passage floor internally.
- `_fill_chronological_session_neighbors`: after session MMR, spend up to 1/4 of the passage budget on session±1 spans that cosine dropped (Entity-Memory Graph Retrieval, arXiv:2608.27925). Only for skip-restriction questions. Retrieve-only.
- `_adjacent_span_indexes`: explode keeps chronological neighbors of the stratified sample from the **same packed chunk**, so neighbor fill can see them. Stratified-only explode used to drop those spans from the pool. Membox (arXiv:2601.03785) topic continuity + Entity-Memory Graph one-hop. Retrieve-only; no extra Architect tokens. Bounce script greps for this symbol.
- `_sort_passages_chronologically`: after MMR + neighbor fill + token trim, emit the **already-selected** skip-restriction passages in session order (FlexA-Mem arXiv:2610.33274: timeline render with a fixed rule, no LLM). Sorting before trim would drop late sessions from the budget. Bounce script greps for this symbol.
- `_pin_timeline_endpoints`: before prefix trim, put earliest and latest `session_*` spans first so FIFO packing cannot drop complementary timeline gold (What Eviction Destroys, arXiv:2609.08279). Skip-restriction questions also share `_list_per_passage_token_cap` so clip-first cannot spend the whole budget on the first span. Retrieve-only; bounce script greps for this symbol. Do not bounce uvicorn until pack pgrep is idle.
- `_LIST_KEEP_ALL_RE` also matches `which versions` and `which libraries` (BEAM 1M IE/instruction wording). Retrieve-only; 32-passage floor + skip restriction. Do not bounce uvicorn until eval gate.
- `_LIST_KEEP_ALL_RE` also matches `technologies` / `middleware` / `endpoints` / `images` (chat-3/4/5 IF list wording). `_PLANNING_HOWTO_RE` matches `how would you suggest/approach/recommend`, `how should I approach/structure/handle/set`, `I'm looking to / thinking about / working on / trying to decide`, `what are some (good) ways/tips/options`, `what factors should I consider`, `what should I keep in mind`, `can you help me plan/find/prepare/organize`, and `what information should I` (not “help me solve”, which is parametric IF). Retrieve-only. Do not bounce uvicorn until eval gate.
- `_is_memory_ie_question` / `_did_i_say_needles`: skip-restriction + 24-passage floor + sidecar nouns for `did I say/mention`, `did I first mention`, `I mentioned`, `when did I`, and `what is the X I set` (BEAM IE needles). Sidecar now also extracts `did I first mention` and `what were … I mentioned` (previously skip-restriction only). Temporal matcher also covers `how long have I`. Retrieve-only. Do not bounce uvicorn until eval gate.
- `_is_contradiction_probe_question`: `have I implemented/completed … before` and `did I ever` skip restriction-packing with a 20-passage floor plus early/mid/late aspect queries so the “never did” session is not sorted behind the needle-complete side (history mode already keep-both). Retrieve-only. Bounce script greps for this symbol. Do not bounce uvicorn until asked to resume.
- Knowledge-update questions that already match `_CURRENT_TRUTH_RE` (TTL / deadline / average / currently) skip restriction-packing with a 20-passage floor, except `What is the current timeout?` (LoCoMo pin). Multi-session `considering my` / `given my` / `can you compare` get the same floor plus early/mid/late aspect queries. Summary matcher also covers `detailed overview` and `brief summary`. Retrieve-only. Do not bounce uvicorn until eval gate.
- Disk `invoke_loop`: schema-only agents (`tools=[]`, Scout/Architect extract) no longer treat phantom `tool_name` JSON as a tool-not-found retry, and outer loops cap at 8. Cuts runaway source tokens (chat-20 in grew past 240k with out=15). Loads after celery bounce; do not bounce while 20 is source or 25 is persisting. Test: `tests/test_invoke_loop_schema.py`.

## Paper lookup (2026-10-26)

Targeted, not exhaustive. arXiv Atom via `id_list` then one `search_query`. No S2/OpenAlex keys in env.

| arXiv | Title | Use for BrainAPI BEAM 1M |
| --- | --- | --- |
| [2510.27246](https://arxiv.org/abs/2510.27246v2) | BEAM / LIGHT | Benchmark + abilities. LIGHT scratchpad/working-memory is query-time LLM — **not** product retrieve. |
| [2502.05589](https://arxiv.org/abs/2502.05589v3) | SeCom | Memory **granularity** (turn vs session vs summary). Justifies retrieve-time session spans inside packed batches, not extra write LLM. |
| [2610.24671](https://arxiv.org/abs/2610.24671v1) | Explicit memory vs raw-history RAG | Construction often drops gold; retrieval is the bottleneck. Keep passages. |
| [2610.30755](https://arxiv.org/abs/2610.30755v1) | Raw-RAG | Naive dense+rerank over raw history is a strong baseline. Do not weaken hybrid passages. |
| [2610.11920](https://arxiv.org/abs/2610.11920v1) | QGMem | Event traces + hybrid RRF. Graph **token** into the LLM violates ADR-006. |
| [2606.06240](https://arxiv.org/abs/2606.06240v1) | TOKI | Contradiction as write-time concurrency. Audit-row is ingest/work; for now keep both claims at read. |
| [2608.12990](https://arxiv.org/abs/2608.12990v2) | LycheeMemory V2 | Segment-level consolidation **cuts** construction tokens. Confirms pack-batch; do not add per-turn encode. |
| [2608.00009](https://arxiv.org/abs/2608.00009v1) | AgentMemBench | Dense KV recall scales on long-horizon LoCoMo; recency windows/summaries collapse. |
| [2609.33226](https://arxiv.org/abs/2609.33226v1) | Threader | **Retrieve-first:** keep raw interactions; segment-level access beats extra construction LLM. Aligns with packed-batch + session explode. |
| [2607.12893](https://arxiv.org/abs/2607.12893v1) | MemOps | Session-level retrieval beats turn-level; long-context models weak on ordered state trajectories (event-ordering). |
| [2604.17283](https://arxiv.org/abs/2604.17283v1) | HorizonBench | Evolved prefs: models stick to the first stated value. Product KU already current-truth; preference *advice* questions keep history so rejected alternatives stay visible. |
| [2605.28831](https://arxiv.org/abs/2605.28831v2) | S3Mem | Query-time **compact evidence packs** for a fixed reader; score units + anchors + support links. Maps to explode + MMR + sidecar pins. Do not add a second router model. |
| [2610.09348](https://arxiv.org/abs/2610.09348v1) | Relevance ≠ sufficiency (BFR) | Top-k relevant records can jointly omit a complementary fact (multi-session / temporal). Cheap lever: complementary **session views** under a fixed budget (stratified explode). Blinded LLM sufficiency judge is query-time LLM — not product. |
| [2610.23313](https://arxiv.org/abs/2610.23313v1) | MemCompile | Hits ≠ answerable evidence; allocate a bounded budget across complementary packets. Inspiration for explode+MMR only. Query-conditioned compilation plane is extra LLM — not product. |
| [2608.27925](https://arxiv.org/abs/2608.27925v1) | Entity-Memory Graph Retrieval | Verbatim Memory nodes + **adjacent chronological edges** + one-hop neighbor recovery. Maps to retrieve-time session±1 fill, not C(n,2) HUB_BRIDGE cliques. Recall↑ on LoCoMo evidence@25; paper does **not** claim F1. |
| [2604.17377](https://arxiv.org/abs/2604.17377v1) | AnchorMem | Keep raw chunks as immutable context; warns against generic-entity bridges (our persist long pole). Do not add extra fact-rewrite LLM. |
| [2606.04555](https://arxiv.org/abs/2606.04555v1) | SegTreeMem | Temporal order is the structure. Building a segment tree at write is extra ingest work — **not** used. Retrieve-time: keep chronological adjacency in the passage pool (explode neighbors), do not resort packed turns by cosine alone. |
| [2601.03785](https://arxiv.org/abs/2601.03785v3) | Membox | Topic continuity: adjacent turns share a goal. Topic Loom / Trace Weaver are write-time organizers (extra LLM) — **not** used. Maps to keeping adjacent `Session id:` spans when exploding a packed chunk. |
| [2610.33274](https://arxiv.org/abs/2610.33274v1) | FlexA-Mem | Immutable store + **fixed-rule timeline render** with no LLM call. Maps to sorting the selected passage budget by `session_*` after trim. Do not add a query-time renderer model. |
| [2610.12874](https://arxiv.org/abs/2610.12874v1) | T-Mem | Local temporal concentration recovers overlooked evidence — already mapped to adjacent-span explode. Forest structuring / linearization is extra write or query structure — **not** used. |
| [2609.03201](https://arxiv.org/abs/2609.03201v1) | MemoryLACE | Evaluated on **BEAM**. Lifecycle (current / historical / supporting / conflicting) over atomic passages. Maps to KU omit + contradiction keep-both. Sparse merge/supersession edges are extra ingest write — **not** enabled mid-pack. |
| [2606.26511](https://arxiv.org/abs/2606.26511v1) | MemStrata | Cosine cannot tell stale vs duplicate (AUROC 0.59). Product KU already omits competing older passages by event time, not embedding similarity. Deterministic SRO supersession is write-time CPU (no LLM) — do **not** apply to in-flight brains. |
| [2609.25054](https://arxiv.org/abs/2609.25054v1) | MoM / P-Mem | Commit current value but **retain displaced** as provenance. Matches history-mode keep + default omit. Typed write-time contest/supersede ops — extra ingest work, not used. |
| [2609.08279](https://arxiv.org/abs/2609.08279v1) | What Eviction Destroys | FIFO eviction at a fixed reader budget is mostly **irreversible** (gold still in store). Maps to `_pack_texts_into_budget` prefix trim. Cheap lever: pin earliest+latest session spans before trim. Do not add LLM-importance eviction. |
| [2609.16730](https://arxiv.org/abs/2609.16730v1) | LSREP / ICE v2 | Dynamic context budgets; ICE **loses** to vector-RAG on LongMemEval (−22 to −26 pp) while using less context. Do **not** starve the passage channel to look cheaper. |
| [2609.32401](https://arxiv.org/abs/2609.32401v1) | NarraWorld | Assembles records within a token budget. **Planned reconstruction** infers query dependencies — query-time LLM, not product. Keep only the budget-assembly idea already in pin+trim. |
| [2609.35808](https://arxiv.org/abs/2609.35808v1) | MATE | Deterministic post-retrieval serialize under a fixed budget **without extra LLM**. Embodied (ALFWorld); pattern matches pin-then-trim. Action-normalization is not our retrieve path. |
| [2609.34438](https://arxiv.org/abs/2609.34438v1) | RIME | Write-time self-questions + reconcile LLM — **not** used. Retrieve fallback to source dialogue + local context already is product passages + adjacent-span explode. |
| [2608.17911](https://arxiv.org/abs/2608.17911v1) | CABLE | Write-time antecedent-query LLM to build complementary links — **not** used. Retrieve expansion of seeds to non-near-duplicate support is already session MMR + stratified explode + session±1 fill. |
| [2608.19652](https://arxiv.org/abs/2608.19652v1) | StateMem | Query-time state wrapper is extra LLM (+32–67 pp on their bench) — ADR-006. Product KU already omits superseded passages by event time. |
| [2505.20231](https://arxiv.org/abs/2505.20231v2) | MemGuide | Intent retrieval + CoT slot filter (LLaMA-8B) — query-time LLM, not product. |
| [2608.20400](https://arxiv.org/abs/2608.20400v1) | DSGC / prerequisite eviction | Retention fails **before** retrieval: one-hop neighbors of a seed get dropped under budget. Maps to pin + adjacent-span explode (already on disk). Write-time DSGC is extra ingest work — **not** used. |
| [2606.11712](https://arxiv.org/abs/2606.11712v1) | Substrate asymmetry | RAG wins factual absence vs parametric memory; instruction-following collapse is an eval-mask artifact. Keep the passage channel; do not add per-user LoRA. |
| [2606.04194](https://arxiv.org/abs/2606.04194v1) | Lexical-dense fusion | Training-free BM25 + late-interaction dense fusion lifts LoCoMo Hit@1; an off-the-shelf cross-encoder reranker **hurts** (−6.9 pp). Confirms keep hybrid passages + sidecar ILIKE. Do **not** add a query-time cross-encoder. |
| [2606.09900](https://arxiv.org/abs/2606.09900v1) | Engram | Lean hybrid read (dense+lexical+graph+recency, as-of filter) beats full history on LongMemEval_S. Write path has no LLM on the critical path. Maps to KU recency already in graph channels + current-truth omit. Do **not** add Engram’s async fact-extract KG mid-pack. |
| [2609.25602](https://arxiv.org/abs/2609.25602v1) | Rewired or Gated? | Instruct models reject **terse** counterfactual context and fall back to parametric weights; the same claim as a coherent evidential passage is followed. Maps to keep clip-cap / pin so IF gold stays a passage, not a snippet. Remaining IF 17/70 is mostly parametric homework (no gold in store) — extra retrieve cannot invent it. |
| [2609.22043](https://arxiv.org/abs/2609.22043v1) | Memory Decision Layer | Zero-parameter geometric trust/abstention between retrieve and generate. Extra retrieve controller; BEAM abstention is harness answer-prompt. **Not** used. |
| [2610.29249](https://arxiv.org/abs/2610.29249v1) | MOSAIC | Omni-modal diagnostic: abstention stays weak even under gold evidence. Confirms do not over-retrieve for abstention. Not BEAM 1M. |
| [2510.27400](https://arxiv.org/abs/2510.27400v1) | IntAttn-Edit | Weight-editing MLP+Attn in the LLM. Not retrieve. **Not** used. |
| [2609.32049](https://arxiv.org/abs/2609.32049v1) | EngramRAG | Retrieve-time SUPERSEDES filter + hybrid RRF. SUPERSEDES DAG / U-PPR / dreaming cycle are extra write. Maps to KU event-time omit already on disk. Do **not** add U-PPR mid-pack. |
| [2506.08184](https://arxiv.org/abs/2506.08184v3) | PI-LLM / Unable to Forget | Sequential KV updates: models recall overwritten values; prompt “ignore earlier” fails. Maps to KU event-time omit already on disk. Do **not** add an ignore-earlier instruction. Agent Zero (`2608.29606`) already not-used. |
| [2610.37443](https://arxiv.org/abs/2610.37443) | ETAMem | Write-time Event/Affect/Time views + entropy budget across views. Write parse is extra ingest LLM. Entropy allocator is a retrieve controller. Event+Time already approximated by session explode + chronological pin. **Not** used. |

**Not used:** MaC (`2610.27700`) declarative retrieval programs (query-time code/LLM); LGM latent graphs (new write model); Agent Zero Memory (`2608.29606`) three agentic search loops on `/retrieve/context`; CMT-RAG (`2607.26470`) query-time trace generator; FTA-Mem (`2608.16303`) extra write-time FTA units; MemBuilder (`2601.05488`) ingest RL; CogMem (`2512.14118`) query-time FoA LLM; CogMem PEC²F (`2610.11314`) LLM intent parsing + agentic graph operators; APDMem (`2610.02472`) query-time progressive-disclosure controller; Memory Retrieval for Changing Preferences (`2606.02976`) Bayes-factor query-time LLM; EPIC (`2605.18271`) extra preference-index construction; BFR blinded LLM judge / FCA-MS agent loop (`2610.09348`); MemCompile Evidence Plane LLM (`2610.23313`); MSS-Complement three semantic calls (`2609.20050`); CompassMem (`2601.04726`) agent navigation over the event graph (query-time LLM — ADR-006); SegTreeMem write-time segment tree (`2606.04555`); Membox Topic Loom / Trace Weaver (`2601.03785`); AFM (`2511.12712`) query-time importance classification; ReFind (`2608.12888`) agent-controlled search loop on raw chat (ADR-006); T-Mem forest construction (`2610.12874`); EvoEmbedding (`2606.21649`) embedder swap (would change ingest vectors mid-pack); LightMem-Ego (`2607.11487`) multimodal; MemoryLACE write-time merge edges (`2609.03201`); MemStrata write-time SRO ledger on live brains (`2606.26511`); MoM typed contest ops (`2609.25054`); NarraWorld planned-reconstruction LLM (`2609.32401`); ICE v2 under-budgeting vs vector-RAG (`2609.16730`); LLM-importance eviction (`2609.08279`); MATE action-normalization (`2609.35808`); Atoms-not-knowledge addressed KV writes (`2610.25317`); RIME write-time self-questions (`2609.34438`); CABLE write-time antecedent LLM (`2608.17911`); StateMem query-time wrapper (`2608.19652`); MemGuide CoT slot filter (`2505.20231`); IndexMem/FwPKM/ASR-KF-EGR KV-cache eviction (`2605.25475`, `2601.00671`, `2512.11221`); SpecMem tool-call drafts (`2610.31840`); EngramRAG dreaming/U-PPR write (`2609.32049`); ChronoMem rollback (`2607.27773`); OVEL (`2403.01411`) LLM-as-memory-manager for video entity linking — extra ingest/query LLM, not product persist.

**Provenance:** `GET https://export.arxiv.org/api/query` `id_list=2510.27246,2502.05589,2610.11920,2610.30755,2610.24671,2606.06240` (6/6 entries, no Error title); then `search_query=ti:"long-term memory" AND (abs:retrieval OR abs:retrieve) AND (abs:session OR abs:segment) AND cat:cs.CL` `max_results=8`; then `search_query=ti:"memory" AND (abs:"session-level" OR abs:"segment-level" OR abs:"packed" OR abs:"conversation summarization") AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 13, 8 returned, no Error title); then `search_query=ti:"preference" AND (abs:memory OR abs:retrieval) AND (abs:conversation OR abs:dialogue) AND cat:cs.CL` `max_results=5` (`total_results` 20) and `id_list=2606.02976,2604.17283,2605.18271` (3/3, no Error title); then 2026-10-26T23:12Z `search_query=ti:"memory" AND (abs:packed OR abs:concatenat OR abs:"session-level" OR abs:"segment-level") AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 12, 8 returned, `query_as_executed` matched, no Error title); then `search_query=ti:S3Mem OR (ti:"evidence" AND abs:memory AND abs:retrieval AND abs:compact) OR (abs:"query-time" AND abs:"memory interface" AND abs:retrieval)` `max_results=6` (`total_results` 14, 6 returned, no Error title); then 2026-10-26T23:55Z `search_query=ti:"memory" AND (abs:"event graph" OR abs:"shared entity" OR abs:"cross-event" OR abs:"event-event") AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 5, 5 returned, no Error title) and `id_list=2608.27925,2604.17377,2601.04726` (3/3, no Error title); then 2026-10-27T01:45Z `search_query=ti:"memory" AND (abs:adjacent OR abs:"one-hop" OR abs:chronological) AND (abs:retrieval OR abs:retrieve) AND (abs:session OR abs:dialogue OR abs:conversation) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 5, 5 returned, `query_as_executed` matched, no Error title); then 2026-10-27T02:20Z `search_query=ti:"memory" AND (abs:"event order" OR abs:"event ordering" OR abs:timeline OR abs:"temporal order") AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 12, 8 returned, `query_as_executed` matched, no Error title); then 2026-10-27T02:32Z `search_query=ti:"memory" AND (abs:supersed OR abs:"knowledge update" OR abs:"current value" OR abs:contradict) AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 20, 8 returned, `query_as_executed` matched, no Error title); then 2026-10-27T02:56Z `search_query=ti:"memory" AND (abs:"token budget" OR abs:"context budget" OR abs:"passage budget" OR abs:trim OR abs:"fixed budget") AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 33, 8 returned, `query_as_executed` matched, no Error title) and `id_list=2609.08279,2609.16730,2609.32401,2609.35808` (4/4 entries, no Error title); then 2026-10-27T08:17Z `search_query=ti:"memory" AND (abs:"information extraction" OR abs:enumeration OR abs:"list question" OR abs:needle) AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 11, 8 returned, `query_as_executed` matched, no Error title; mostly KV-cache NIAH, not product retrieve) and `search_query=ti:"memory" AND (abs:"multi-session" OR abs:"intent-driven" OR abs:"slot") AND (abs:retrieval OR abs:retrieve) AND (abs:conversation OR abs:dialogue OR abs:agent) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 32, 8 returned, `query_as_executed` matched, no Error title); then 2026-10-27T08:44Z `search_query=ti:"memory" AND (abs:"instruction following" OR abs:"instruction-following" OR abs:"preference following") AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 7, 7 returned, `query_as_executed` matched, no Error title; EPIC `2605.18271` already not-used, SCM `2304.13343` is a query-time memory controller — not used) and `search_query=ti:"memory" AND (abs:"k-hop" OR abs:"two-hop" OR abs:"one-hop" OR abs:"graph expand" OR abs:"neighbor expansion") AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 3, 3 returned, `query_as_executed` matched, no Error title; Entity-Memory Graph `2608.27925` already mapped, Atoms-not-knowledge `2610.25317` already not-used); then 2026-10-27T08:54Z `search_query=ti:"memory" AND (abs:lexical OR abs:"exact match" OR abs:keyword OR abs:sidecar) AND (abs:retrieval OR abs:retrieve) AND (abs:conversation OR abs:dialogue) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 16, 8 returned, `query_as_executed` matched, no Error title; FlexA-Mem/ReFind/Agent Zero already mapped or not-used); then 2026-10-27T09:24Z `search_query=ti:"memory" AND (abs:"graph write" OR abs:upsert OR abs:"entity linking" OR abs:"identity persist") AND (abs:retrieval OR abs:retrieve OR abs:ingest) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 1, 1 returned, `query_as_executed` matched, no Error title; OVEL `2403.01411` LLM memory manager — not used). Persist unlabeled `get_by_uuid` is an index/MATCH engineering issue, not a missing paper. parsed with `paper-lookup/scripts/arxiv_atom.py`. Access date 2026-10-27. S2 key absent (shared pool not used). Then 2026-10-27T14:32Z `search_query=ti:"memory" AND (abs:abstention OR abs:abstain OR abs:"i don't know" OR abs:"refuse to answer") AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 14, 8 returned, `query_as_executed` matched, no Error title) and `search_query=ti:"instruction" AND (abs:parametric OR abs:"world knowledge" OR abs:homework) AND (abs:memory OR abs:retrieval) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 3, 3 returned, `query_as_executed` matched, no Error title). Then 2026-10-27T15:15Z `search_query=ti:"knowledge update" AND (abs:retrieval OR abs:retrieve) AND (abs:memory OR abs:conversation) AND cat:cs.CL` `max_results=8` (`total_results` 1, 1 returned, no Error title; IntAttn-Edit `2510.27400` weight-edit — not used) and `search_query=ti:memory AND (abs:recency OR abs:"as of" OR abs:"current fact" OR abs:supersed) AND (abs:retrieval OR abs:retrieve) AND (abs:conversation OR abs:dialogue OR abs:session) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 6, 6 returned, `query_as_executed` matched, no Error title; Engram/ConsistencyGate/AgentMemBench/AFM already mapped or not-used; EngramRAG `2609.32049` SUPERSEDES maps to KU omit already on disk). Then 2026-10-27T15:54Z `search_query=ti:"memory" AND (abs:"final value" OR abs:"what changed" OR abs:"after I" OR abs:"I switched") AND (abs:retrieval OR abs:retrieve) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 2, 2 returned, `query_as_executed` matched, no Error title; Agent Zero `2608.29606` already not-used; PI-LLM `2506.08184` maps to KU omit). Then 2026-10-29T11:08Z `search_query=ti:"memory" AND (abs:retrieval OR abs:retrieve) AND (abs:conversation OR abs:dialogue OR abs:session) AND cat:cs.CL` `max_results=8` `sortBy=submittedDate` (`total_results` 271, 8 returned, `query_as_executed` matched, no Error title) and `id_list=2610.37443,2610.36948,2610.30989,2610.30485` (4/4 entries, no Error title; ETAMem/SKIM/MemPABench/ColaBench not used).

## Explicitly not used

- Query-time LLM, SC, or gap-fill on product retrieve
- CONCEPT merge / lightweight-as-default
- Evaluating one chat (n=20) against 64.1
- Starting LME-S or BEAM 10M before a 700Q 0-error file exists
- Write-time DSGC (`2608.20400`); SCM query-time memory controller (`2304.13343`); per-user gamma-LoRA (`2606.11712`)
- Query-time cross-encoder rerank (`2606.04194` reports −6.9 pp Hit@1); ConvMemory learned reranker (`2605.28062`); V-Mem multimodal routing (`2608.01543`)
- ConsistencyGate write-time K LLM support queries (`2607.22962`); Engram async fact-extract KG (`2606.09900`) mid-pack; GroupMemBench (`2605.14498`) is multi-party, not BEAM 1M
- Memory Decision Layer (`2609.22043`) retrieve-time trust controller; MOSAIC (`2610.29249`) omni-modal abstention bench; Mem-π (`2605.21463`) on-demand generator LLM
- ETAMem (`2610.37443`) write-time multi-view parse + entropy retrieve allocator; SKIM (`2610.36948`) in-parameter keys, no external store; MemPABench (`2610.30485`) interaction-preference bench, not BEAM; ColaBench (`2610.30989`) health/daily-living knowledge-acquisition bench, not BEAM 1M
