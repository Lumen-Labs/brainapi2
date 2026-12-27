# Concurrent brain ingestion

This note records the concurrent ingestion work shipped for BrainAPI 2.23.11-dev and the production enablement on 2026-12-27. It also lists the next safe steps for raising throughput.

The goal is higher ingest concurrency and faster wall-clock ingestion while keeping graph and retrieval quality. Extraction may run in parallel. Publication for one brain stays serialized.

## What shipped

Concurrent ingestion is implemented in this repository and merged to `main` as [PR 278](https://github.com/Lumen-Labs/brainapi2/pull/278). The engine keeps the previous two-section default until an operator turns the flag on.

| Control | Default | Meaning |
| --- | --- | --- |
| `INGEST_CONCURRENCY_ENABLED` | unset / not `1` | Section admission stays at 2 |
| `INGEST_MAX_ACTIVE_SECTIONS` | `2` | Used only when the flag is `1` |
| `REDIS_BROKER_HOST` / `REDIS_BROKER_PORT` | falls back to `REDIS_HOST` / `REDIS_PORT` | Celery broker and result backend |
| `LLM_MAX_CONCURRENCY` | `4` | In-process LLM call limit |
| `EMBEDDING_MAX_CONCURRENCY` | `8` | In-process embedding call limit |
| `INGEST_ADMISSION_SLOTS` | `4` | Fair extraction admission slots |
| `INGEST_TOKEN_CAPACITY` | `100000` | Fair extraction token budget |

`src/core/saving/ingest_manifest.py` is the engine gate. If `INGEST_CONCURRENCY_ENABLED` is not `1`, the section cap is 2 even when `INGEST_MAX_ACTIVE_SECTIONS` is set. With the flag on, `INGEST_MAX_ACTIVE_SECTIONS` must be an integer.

`GET /meta/ingestion-capabilities` still reports `"concurrency": 2`. The live cap is the environment gate above. A later image should report the active cap.

## How concurrency stays safe

Extraction and publication are separate stages.

- Sections extract into staging (`ingest_staging`, `ingest_write_buffer`). Workers write staged output, not the live graph.
- One publication lease per brain (`ingest_access_gate`) serializes graph writes for that brain.
- Fair queues `ingest_extract` and `ingest_publish` keep one import from filling every worker slot.
- Light-stack graph reads use an in-process NetworkX cache keyed by Postgres `xmin` row versions. A write reloads when stored rows diverge from the cache.
- Entity identity stays deterministic (`node:{uuid}`, `rel:{uuid}`), so concurrent extracts of the same surface form converge.
- Provider limiters bound LLM and embedding calls independently of the section cap.

Raising the section cap increases parallel extraction. It does not allow two publishers to mutate the same brain at once.

## Broker requirement

Celery must not share an `allkeys-lru` cache Redis. Queue messages and unacked deliveries have to survive memory pressure.

Shipped Compose files already run a dedicated `redis-broker` with `maxmemory-policy noeviction` and point `REDIS_BROKER_HOST` at it. Cache Redis can stay on LRU.

A host that still uses one Redis for cache and broker is not ready for a higher section cap. Split the broker first.

Worker and conflict-worker health checks must ping `REDIS_BROKER_HOST`. A check that still pings cache Redis will fail after the split.

## Production state on 2026-12-27

Shared hosts run `ghcr.io/lumen-labs/brainapi-cloud-runtime` built from engine commit `cfee559`.

| Host | Flag | Section cap | Broker |
| --- | --- | --- | --- |
| Europe shared host | `1` | `8` | dedicated `redis-broker`, `noeviction`, 256 MB |
| US-east shared host | `1` | `4` | dedicated `redis-broker`, `noeviction`, 256 MB |

US-east stays at 4 because that host is a smaller machine with one ingest worker. Europe has more CPU, memory, and a second ingest worker.

The dashboard admission cap is documented in the MaaS repository. Both sides must be raised together. If the dashboard cap stays at 2, imports never offer the engine more than two sections.

## Quality bar before raising the cap

Keep these checks on throwaway brains before a higher production cap:

1. Graph parity against a serial ingest of the same sources.
2. Passage evidence recall on the same questions.
3. Paired quality comparison, including McNemar where the eval protocol requires it.
4. No rise in failed sections, publication-busy retries, or Postgres connection exhaustion.
5. Retrieval and MCP latency stay inside the current budget while ingest is running.

Do not treat a faster import as success if entity duplication, missing relationships, or evidence recall regress.

## How to raise concurrency later

Raise one limit at a time. Wait for a quiet ingest window. Recreate API, workers, beat, and MCP so every process loads the new environment.

1. Confirm the dedicated `noeviction` broker is healthy and that every BrainAPI process has `REDIS_BROKER_HOST=redis-broker`.
2. Confirm workers listen on `ingest_extract` and `ingest_publish`.
3. Raise `INGEST_MAX_ACTIVE_SECTIONS` on one canary host: `4`, then `8`. Keep US-east at or below Europe until that host has more CPU and worker capacity.
4. Raise the dashboard `INGEST_MAX_ACTIVE_SECTIONS` to the same value as the highest engine cap that should be reachable. Restart the dashboard website, queue server, and `queue-ingestion-sync`.
5. If sections queue while LLM or embedding slots stay busy, raise `LLM_MAX_CONCURRENCY` or `EMBEDDING_MAX_CONCURRENCY` only after checking provider quotas.
6. If extraction slots are free and CPU is saturated, add worker capacity before raising the section cap again.
7. Watch Postgres `max_connections` (100 on the current shared hosts), Redis broker memory, and publication-gate wait time.
8. After the canary stays healthy, apply the same cap to the other shared host.

Rollback is the same path in reverse: set `INGEST_CONCURRENCY_ENABLED` off, or set the section cap back to `2`, then recreate the engine processes and restart the dashboard processes that admit sections.

## Remaining engine work

- Report the live section cap from `/meta/ingestion-capabilities` instead of the constant `2`.
- Keep conflict-worker and any custom health checks on the broker Redis.
- Re-run the quality gates above before any cap above the current production values.
- Leave publication serialized per brain. Higher concurrency belongs in extraction, provider calls, and host capacity.
