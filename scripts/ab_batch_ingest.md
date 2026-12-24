# Batch ingestion: local comparison

`python scripts/ab_batch_ingest.py plan` is offline and is the default.
`python -m pytest -q tests/test_ab_batch_ingest.py` runs the seven arm shapes
in memory. Neither is evidence of throughput, graph quality or provider usage.

## Operator checklist

1. Use a disposable Compose installation of this revision with separate local
   volumes, no forwarding to a shared stack, no other workload, and the same
   installation-approved model for every inference stage and the judge.
   Run the harness **on the host** in the project Python environment.
   Use the MongoDB / Redis / Neo4j (multi-database) / Milvus profile. Only
   publish ports to loopback. Keep the node vector collection name `nodes`.
2. On this stack only, enable `BRAIN_CREATION_ALLOWED=true`,
   `STAGED_INGESTION_ENABLED=1`, `STAGED_ENRICHMENT_ENABLED=1`,
   `BATCH_RESOLVE_ENABLED=1`. Run the normal reconciler and enough workers
   for 16 simultaneous extraction jobs, including the `ingest_batch_extract_v1`
   queue. Set `BATCH_EXTRACT_CONCURRENCY=16` on API and workers. Check the
   actual deployed model and worker capacity before interpreting results.
3. Export dedicated **local** `AB_PAT` (system PAT for new brains),
   `AB_NEO4J_USER`, `AB_NEO4J_PASSWORD`, and as required `AB_MONGO_USER`,
   `AB_MONGO_PASSWORD`, `AB_REDIS_PASSWORD`, `AB_MILVUS_TOKEN`. Use read-only
   DB credentials. Ports default to API 8000, Mongo 27017, Redis 6379, Neo4j
   Bolt 7687, Milvus 19530; override via `AB_<SERVICE>_PORT`. No remote URL
   arguments, API redirects or HTTP proxy inheritance.
4. Only with authorization to incur inference charges, export the approved
   environment's `EVAL_LLM_PROVIDER`, `EVAL_LLM_MODEL`, `AWS_REGION` and use the
   native runtime credential chain. Set `AB_APPROVED_MODEL` to the approved
   ID separately. Do not use endpoint overrides. Set `AB_JUDGE_MAX_CALLS`
   to a positive budget **per invocation**. This only caps the judge, not
   worker or retrieval inference. Set `AB_LOCAL_DISPOSABLE=1` after confirming
   the isolated stack. Do not commit credentials, model values or outputs.
5. Run the following in order. Never run against production, even via a tunnel.

```sh
python scripts/ab_batch_ingest.py run16 --out /tmp/ab-local
# Recreate this disposable stack's API and workers with BATCH_EXTRACT_CONCURRENCY=4.
python scripts/ab_batch_ingest.py run4 --out /tmp/ab-local
python scripts/ab_batch_ingest.py report --out /tmp/ab-local
```

The runner creates a new random `abfaa…` brain per arm and never resets an
existing one. It aborts on a failed publication, skipped unit, missing vector,
bad judge response, or mode mismatch. Only explicit pre-admission publication
503s are retried. Arm JSON files are not overwritten. If a run fails, inspect
its printed brain ID and rerun into a new output directory. Dispose of the
isolated stack and volumes manually after collecting results.

## Protocol and caveats

- The fixture includes source URLs and the requested 40 unit numbers. These
  are new short FAA paraphrases, not a reconstruction of private benchmark
  data or flight guidance. S is serialized; A1/A2 each allow two simultaneous
  single-unit requests through completion. A16 is one legacy 40-unit batch.
  B1/B2/B4 each publish two sequential 20-unit batches to exercise cross-batch
  identity reuse. The harness checks the stored extraction cap for B; this is
  a concurrency limit, not a claim about actual worker occupancy.
- Time covers submission through durable completion, including queueing and
  polling. Three rounds of ten questions are scored separately: at least one
  returned passage or context line must contain all the answer patterns.
  This measures evidence coverage, not generated answer quality.
- The script reads only the new brain's staging documents, task costs, graph
  and vectors. Physical graph IDs preserve duplicate UUIDs. Same-family pairs
  matching a canonical key, node-vector cosine ≥0.92 or initials go to the
  judge. `spot_check` records proposals and decisions. Connectivity ignores
  direction; a duplicate is unconnected when there is no one- or two-edge
  path. Tiny-component facts count physical edges. Cross-chunk link rate is
  the fraction of all nodes incident to facts spanning ≥2 distinct chunks.
  Exclude computed HUB_BRIDGE links.
  Triple Jaccard uses unique directed (source key, predicate, target key) triples.
- The B-only precision estimate samples up to 50 non-singleton canonical clusters
  across both ledgers with a fixed seed; inspect `false_merge_sample`. Fewer
  than 50 is insufficient evidence, not a pass. Tier mix counts ledger methods
  per mention. Per-stage calls, latency and tokens come from the engine's cost
  records, which can include estimates. Ingest LLM totals exclude embedding and
  index work and include resolver usage when available. Unknown totals are null.
  Judge calls and tokens are separate. These are not provider billing records;
  context retrieval and transport retries are not counted as ingestion.
- `report` prints a Markdown table and writes `report.json`. Each B must equal or
  beat the higher A1/A2 golden rate and faster throughput (strict speedup),
  not exceed the lowest S/A1/A2 duplicate rates and unconnected count, and
  stay within or improve on the A1/A2 range for isolation, tiny components,
  largest component and cross-chunk linkage. Precision must be ≥98%. Failed
  publications, missing unit costs or degraded retrieval preclude a pass.
  Review the spot checks before making any claim; the test measures this fixture only.
