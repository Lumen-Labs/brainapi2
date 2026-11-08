# EU Central shared runtime: isolation and rollout

Read-only sample, 2026-11-08 17:37 UTC: 7,851 MiB host RAM, 5,761 MiB available, 347 MiB swap used. PostgreSQL used about 701 MiB with a 3 GiB container cap, `max_connections=100`, `work_mem=4MB`, and `shared_buffers=128MB`. A second sample saw 17 application sessions (16 idle) and zero ready entries in the primary Redis `ingest_data` list. These are point samples; that list excludes other priorities, reserved/unacked tasks and the external crawler queue. API ran `eee52ff`, worker `6e060db`, MCP `0fb921d`. The host watchdog targets its own worker and checks active and reserved tasks. The existing MaaS working copy already contains that watchdog correction; its committed template must be checked before provisioning or updating a host. The SaaS host's 3 GiB live cap is not the generic light Compose default. The MaaS shared host renderer now accepts `SHARED_POSTGRES_MEMORY_MIB=3072`; the canary overlay accepts independent role budgets.

## Evidence and order of work

1. **Ship the Atlas warm read fix first.** The old path took an advisory lock and ran DDL on each request, including an index command that competes with a graph writer's table lock. Warm reads now check for the committed schema without taking the advisory lock. Cold initialization retains the lock with a deadline. The API returns 503 with Retry-After when a database query, lock, or pool hits its limit. The incident's hosted summary request may have additional MaaS paths; the profile below exercises the BrainAPI Atlas store.
2. **Budget checkouts by process and label PostgreSQL sessions.** Enable canary budgets initially at API 8, worker 8, MCP 4; start with API statement timeout 10 seconds and worker/MCP unchanged. These are candidate settings, not proven fleet limits. Count running processes and allow for warm idle sessions: at steady state each registry can retain up to 16 idle sessions; the new limit caps checked-out sessions across brain databases in that process. Keep extra headroom for maintenance connections, migrations, replicas and operations. Atlas and some graph operations set their own local SQL deadlines. A per-statement deadline is not an end-to-end request deadline. Under capacity pressure, compare failure and retry rates and avoid enabling a smaller worker budget until staged retry behavior is measured.
3. **Measure queue and progress before changing fairness.** The new Celery trace reports publish-to-start time by task operation for unscheduled messages from upgraded publishers. It measures messages that start, so monitor oldest ready item separately on each Redis priority queue and on the external crawler. Record age, depth, and completion rate for each queue; record the oldest running section and age of its last change, completed/total sections per import, and expiring leases. Use aggregate labels for dashboards. Existing Celery prefetch is 1 and progressive imports already support `INGEST_MAX_ACTIVE_SECTIONS_PER_IMPORT`; lower this cap only if a large import delays a second tenant without the DB hitting its limits.
4. **Use durable recovery before restarting a worker.** Staged units already renew leases and the worker recovery loop reconciles staging, publishing, and discarding. Confirm those paths are enabled on the candidate. The host watchdog has a check-to-restart race even with targeted inspection; do not treat an idle reply as a drain. Test stopping a staged worker after output commit and before acknowledgement, and after lease claim and before output commit. Verify recovered units publish once, visibility is atomic, and a healthy busy worker survives. The progressive dispatcher now stores the section's intent and routing configuration with the queued state. The worker repairs missing unit registrations for still-open runs after the dispatch lease expires, keeps the original task ID, and seals only after authorized queued intents are registered and no sections remain pending. It leaves unrequested sections pending.

## Local staging results

Disposable PostgreSQL 16 + pgvector, 3 GiB container limit, 800-node warm Atlas, two SQL writers, four read loops. Writers insert roughly 4 KiB JSON payloads and hold the same table lock mode as graph writes for 35 ms per batch. Each cell is the median of three runs. Baseline `eee52ff`. This is a closed-loop store profile with fresh connections, no hosted proxy, no model calls, no broker, and no authentication. The baseline small case completed only 12–13 reads per run, so its p99 is effectively the maximum. Results isolate contention and do not establish production p99 or ingestion throughput.

| Synthetic rows | Atlas p95, before → after | Atlas p99, before → after | Writer rows/s, before → after |
| ---: | ---: | ---: | ---: |
| 2,000 | 330 → 20 ms | 330 → 22 ms | 2,868 → 5,016 |
| 50,000 | 331 → 21 ms | 332 → 22 ms | 12,503 → 22,553 |

Run `deploy/tools/profile_atlas_contention.py 2000` and `50000` with Python dependencies installed, `ATLAS_PROFILE_DISPOSABLE=1`, `PGHOST=127.0.0.1`, and `PGPORT`/`PGUSER` for a disposable local container. Set `BRAINAPI_PROFILE_CHECKOUT` to the baseline worktree to rerun the same script on the baseline. Set `ATLAS_PROFILE_HTTP=1` to exercise the local FastAPI route with test authentication. One 50,000-row run through that route measured p95 **350 → 23 ms** and p99 **355 → 27 ms** (54 baseline and 458 candidate responses). The PostgreSQL tests also exercise staged publish/cancel and simultaneous imports, independent of the synthetic profile.

A 16-way checkout probe measured 16 live database sessions with the legacy setting and 8 with the cap set to 8; the other 8 attempts failed promptly. A local Celery smoke test with an in-memory broker recorded 269 ms publish-to-start for a task deliberately held behind a 250 ms busy worker. That confirms the signal wiring, without measuring the Redis or external crawler queues.

## Hosted staging gate and production rollout

- Render the MaaS shared host bundle and verify the database cap, targeted watchdog and per-service env. Use a distinct staging host, private broker and database, and synthetic test brains. Keep the active shared deployment's PostgreSQL cap in place. Save resolved image digests and config diffs without secret values.
- Run baseline and candidate with two small imports from different tenants and a representative larger multi-section import plus a short import from a second tenant. Send a fixed-rate stream through the real hosted Explore summary and health endpoints, at least 1,000 Explore samples per variant. Capture HTTP p95/p99, status counts, per-tenant sections/minute, publish-to-start and oldest-ready age, DB connections by application/state, checkout-limit errors, memory events, host swap activity and CPU credits. Use the same data and load for both. Exercise the two worker-loss points above and check for duplicate outputs.
- Proceed if Explore p99 is below 2 seconds at target load with zero 502s, candidate ingestion rate is at least 90% of baseline for both tenants, the short import makes progress while the long one runs, and there are no new OOM kills, sustained checkout errors, or duplicate publications. Treat 503s as errors in the comparison. Record failures and revise the limits before rollout.
- Coordinate with the import owner before any shared restart. Canary the API image first; leave worker and MCP unchanged while observing live reads and PostgreSQL headroom. Then roll out role labels and budgets one service at a time. Drain the worker and verify its target has no active or reserved tasks before replacing it. Avoid a database restart for this change. Hold for at least one representative ingestion window before wider rollout.
- If latency, errors, or progress regress, remove the affected budget (set it to zero) or restore the previous immutable service image and env, then recreate only the affected service using the same drain procedure. Leave PostgreSQL at 3 GiB and retain existing tables, indexes, and queues. Verify Explore and the same import checkpoints after rollback.


## Hosted progressive crash exercise

Use only the isolated hosted staging stack. Create two staging brains and submit a representative URL import through the hosted application with progressive and staged ingestion enabled. Use a public synthetic corpus with enough cleaned sections to keep the worker busy throughout the latency probe. Use the second brain for a short competing import. Confirm the worker and API share the same staging lock volume and use the candidate image.

1. Before the platform dispatches a section, hold a PostgreSQL row lock on the selected staging run in its brain database: `BEGIN; SELECT id FROM pipeline_documents WHERE namespace='ingest_runs' AND id = '<staging-run-id>' FOR UPDATE;`. Pick a run that has finished discovery and still has pending sections. From a separate connection, observe a section become queued while its task ID is absent from the run's `units`. This blocks registration without adding a production failpoint.
2. Kill only the process/container that is handling the dispatch on the isolated host, then release the row lock. Confirm the outstanding request died. Observe the recovered staging API and allow the dispatch lease (up to 120 seconds) plus the worker reconciliation interval (five seconds) to elapse. Expect the same task ID to be registered and processed once, later sections to follow the normal platform dispatch, and final output to publish once. Check for duplicate output and confirm that no unrequested sections were started by the worker. Record elapsed time from fault to resumed section execution. Repeat with a final section to verify recovery also seals the run.
3. Measure hosted Explore summary during baseline and candidate imports with `deploy/tools/probe_hosted_explore.py`. Set `EXPLORE_STAGING_HOST` and provide the short-lived staging auth in the probe's environment (`EXPLORE_STAGING_COOKIE` for the hosted MaaS route or `EXPLORE_STAGING_AUTHORIZATION` for a bearer-authenticated gateway). Never include auth values in commands saved to history, artifacts, or reports. The probe emits successful-response percentiles, all response statuses, and missed samples. Use the normal ingestion window for the latency gate and report the intentional service interruption separately. A 429 means the test exceeded the route's rate limit; choose a sustainable request rate rather than discarding those responses.

### US East hosted isolation result

The US East shared VM hosted an internal-only Docker stack with separate API and
worker containers, PostgreSQL, Redis, and lock volume. The live shared services
were not replaced or restarted. The baseline was the VM's running image; the
candidate overlaid the progressive dispatch and Atlas store/route modules. A
full candidate image was not exercised: the baseline image's PostgreSQL
adapter expects a different provisioning interface.

The fixture submitted cleaned content through the real section dispatch
control endpoint and ran real Celery workers and staged publication. It used
synthetic embeddings and a warm, empty Atlas snapshot. This covers hosted
BrainAPI HTTP and persistence, without the MaaS proxy, external crawler, or
external model providers.

| Metric | Baseline | Candidate |
| --- | ---: | ---: |
| Long import (80 sections) | 88.39 s | 88.17 s |
| Short concurrent import (8 sections) | 16.80 s | 16.26 s |
| Published sections, distinct | 88/88 | 88/88 |
| Explore p95 (successful responses) | 91.00 ms | 80.24 ms |
| Explore p99 (successful responses) | 173.76 ms | 133.15 ms |
| Explore 503s / requests | 30 / 1,768 | 30 / 1,764 |

There were no other response failures in either run. The 503 rate did not
improve; keep it in the rollout decision rather than folding those responses
into the successful latency percentiles.

For the fault test, PostgreSQL held the staging run row locked while the
dispatcher committed the final section's queued intent. The test confirmed
the task ID was absent from the run, killed the staging API with SIGKILL,
and restarted that container. The worker recovered the original task ID,
sealed the run, and published exactly one distinct section **128.78 seconds**
after the interrupted request disconnected. The live shared API and worker
remained healthy. The temporary stack was removed after the test.

### Publication wait through the US East MaaS proxy

The staged publication gate previously returned HTTP 503 immediately when
a read arrived during publication. The candidate gives Atlas overview and
the metadata reads used by MaaS Explore summary up to two seconds to acquire
the shared gate. The route still reads only after admission. Longer
publications can still return 503 with Retry-After.

Built the complete Linux amd64 BrainAPI image from `1ecf27c` using the
repository Dockerfile. Tested it on a private Docker network on the US East
shared VM with isolated databases and broker. MaaS ran its real Next.js
routes, session authorization, rate limiter, and upstream client from
`4165219` in development mode with Webpack. The temporary checkout had
its unrelated startup instrumentation disabled so the route could compile.

A controlled 1.45 second publication hold reproduced the gate's 503 on a
control endpoint. During the same hold, the MaaS Atlas request waited and
returned 200 after the gate reopened. Both load runs published all 88
sections once. The workload used synthetic crawl content and embeddings.

| MaaS Atlas probe | HTTP 200 | HTTP 503 | Transport failures | Successful p95 | Successful p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| About 8 requests/s | 595 | 0 | 58 | 3.87 s | 7.75 s |
| 2 requests/s | 156 | 0 | 0 | 6.76 s | 8.75 s |

The staging MaaS development process exhausted its container memory at
the higher rate and also exited before the cold-summary check after the
lower-rate run. Summary smoke returned 200 before the test load. The
measured tail latency exceeded the 2 second rollout threshold in both
runs. Keep the rollout gate open for a production-built MaaS proxy with
representative resources.

### Production-mode MaaS verification on dedicated US East staging

The full Linux amd64 BrainAPI image from `1ecf27c` and MaaS from
`4165219` ran on a dedicated `c6i.4xlarge` (16 vCPUs, 32 GiB RAM)
with separate PostgreSQL, Redis, and MongoDB. The host accepted no
inbound traffic. MaaS passed its normal `npm run build`, including the
queue TypeScript check, and ran under `next start` with production
instrumentation enabled.

The probe warmed an Atlas with 800 nodes and 799 edges. During a
controlled 1.3-second publication hold, Atlas and a cold MaaS summary
both waited and returned HTTP 200. Both responses arrived within 1.56
seconds of starting the hold. A control endpoint returned the expected
publication-gate 503 during that same hold.

| Concurrent import and proxy metric | Result |
| --- | ---: |
| Long import (80 sections) | 83.38 s |
| Short import (8 sections) | 17.37 s |
| Published sections, distinct | 88/88 |
| Atlas HTTP 200 / scheduled requests | 1,283 / 1,283 |
| Atlas target request rate | 15.38/s |
| Atlas p95 | 71.93 ms |
| Atlas p99 | 169.42 ms |

There were zero HTTP 503s or transport failures during the import run.
MaaS remained healthy without an OOM kill. The p99 gate passed on the
synthetic crawl and embedding workload. The validation used staging
services only.

### EU Central production rollout

The shared host had already received atomic publication and Chat preload
fixes by the rollout window. Release `a8f9b30` integrates those changes
with the section recovery and Explore work. Its cloud image derives
from the running Chat image and includes the integrated source tree.

The merged candidate passed 84 focused tests. On the EU host, an
isolated preflight against the exact cloud image served 1,000 Explore
requests during an atomic publication hold with p99 at 706.50 ms. This
preflight hit the BrainAPI endpoint directly. The 169.42 ms MaaS proxy
result above was measured on the earlier staged release.

The completed EPTWTS import and idle worker allowed the API and then
the worker to move to `brainapi-cloud-runtime:integrated-a8f9b30`.
Both became healthy. An authenticated Explore metadata request returned
HTTP 200 through both the API and the public BrainAPI proxy.

The prior Compose override is saved on the host at
`/opt/deployment/docker-compose.override.yaml.before-integrated-a8f9b30`.
It pins API `chat-28d19f9` and worker `atomic-worker-006959e`. The
corresponding `.api-only` backup keeps the new API and restores the
prior worker image.
