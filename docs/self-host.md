# Self-host BrainAPI

Run this engine in your own cloud with the shipped Compose files. Use **light** for a smaller Postgres/pgvector stack, or **heavy** for Neo4j + MongoDB + Milvus. Only nginx publishes host ports (`80` / `443`).

## License

BrainAPI is the Licensed Work under the [Business Source License 1.1](../LICENSE). That file is the source of truth.

License parameters:

- **Additional Use Grant:** None
- **Change Date:** 2030-08-13
- **Change License:** Apache License, Version 2.0

The Licensor grants the right to "copy, modify, create derivative works, redistribute, and make non-production use of the Licensed Work." Because the Additional Use Grant is None, this license does not grant production use.

If your use does not comply with the license currently in effect, you "must purchase a commercial license from the Licensor, its affiliated entities, or authorized resellers, or you must refrain from using the Licensed Work."

For commercial licensing, contact [hello@lumen-labs.ai](mailto:hello@lumen-labs.ai). Effective on the Change Date, or the fourth anniversary of the first publicly available distribution of this version under this license, whichever comes first, this version is licensed under Apache License, Version 2.0.

Starting the light or heavy Compose files does not by itself change those terms. Whether a given self-host is production use depends on how you use the Licensed Work.

This guide covers a versioned-rules test (source versions + webhook/poll source sync), a help-center audit (scheduled re-crawl), and a paid production pilot. Spreadsheet import stays off unless you set `SPREADSHEET_EXPERIMENT_BRAINS` per host.

Do not put secrets in git. Copy an env template outside the repository and replace every secret there.

## Light or heavy

| | Light | Heavy |
| --- | --- | --- |
| Compose | `deploy/docker-compose.light.yaml` | `deploy/docker-compose.heavy.yaml` |
| Env template | `deploy/env.light.example` | `deploy/env.heavy.example` |
| Data / graph / vectors | PostgreSQL + pgvector + NetworkX | MongoDB + Neo4j + Milvus |
| Suggested footprint | smaller VM | larger VM |

Both profiles run `brainapi` (API + Console), `brainapi-worker`, `brainapi-conflict-worker`, `brainapi-mcp`, a single `brainapi-beat`, cache Redis, and a dedicated `redis-broker` with `noeviction`. Concurrent section extraction stays at two active sections until `INGEST_CONCURRENCY_ENABLED=1`. See [`docs/concurrent-ingestion.md`](concurrent-ingestion.md). `brainapi-conflict-worker` consumes only the `conflict_scan` queue (on-demand scans and `backfill_conflict_keys`) at concurrency `CONFLICT_SCAN_WORKER_CONCURRENCY` (default `1`) so a long scan cannot block `ingest_data`. Help-center re-crawl is triggered from the ingest worker timer thread; source-sync poll/catch-up is scheduled by beat. Search can be enabled on either profile: BM25 requires Postgres (`DATA_DB=postgresql`); heavy/Mongo can run dense-only search with `SEARCH_USE_BM25=false`. Startup rejects BM25 on Mongo, not `SEARCH_ENABLED` itself.

## Bring-up

```bash
sudo install -d -m 755 /etc/brainapi
sudo install -m 600 -o "$USER" deploy/env.light.example /etc/brainapi/light.env
# Set BRAINAPI_ENV_FILE=/etc/brainapi/light.env (absolute) inside that file.
# Set BRAINAPI_IMAGE to a published GHCR tag. Tags are `vX.Y.Z-<shortsha>`
# (example: `v2.23.2-5826a97b`). Bare tags such as `v2.23.2` and `v2.22.0` 404.

docker compose --env-file /etc/brainapi/light.env \
  -f deploy/docker-compose.light.yaml config -q
docker compose --env-file /etc/brainapi/light.env \
  -f deploy/docker-compose.light.yaml up -d --wait
curl -sS http://localhost/health
# {"status":"ok","service":"brainapi","version":"2.23.2","build":"..."}
# `version` comes from the image tag (`v2.23.2-<gitsha>` → `2.23.2`).
```

The light compose file sets `name: brainapi`. Heavy sets `name: brainapi-heavy`. Pass `--project-name` only when you need a different name (CI). Do not mix profiles under the same project.

Heavy is the same with `deploy/env.heavy.example` and `deploy/docker-compose.heavy.yaml`. The heavy profile uses Neo4j Enterprise because each brain is a Neo4j database. Set `NEO4J_ACCEPT_LICENSE_AGREEMENT` to `yes` or `eval` only if you hold a Neo4j licence; leaving it unset refuses start.

To evaluate without chat-model keys, add the CI stub (embeddings only; extraction, Chat, and file ingest still need a chat LLM):

```bash
docker compose --env-file /etc/brainapi/light.env \
  -f deploy/docker-compose.light.yaml -f deploy/docker-compose.ci.yaml up -d --wait
```

`GET /system/brains-list` requires the system PAT. Brain keys are omitted unless you pass `?include_pats=true` (the embedded Console and MaaS adapters that need keys must send the system token and that flag).

When pairing with the MaaS dashboard, set `BRAINPAT_SCOPES="brainapi verification"` (the env templates already do) so the system PAT can verify/reject facts. `POST /system/brains` accepts optional `pat_scopes` (`brainapi`, `verification`, and/or `conflicts-llm`); the dashboard sends `brainapi` and `verification` when creating brains. Existing brains with empty `pat_scopes` stay `brainapi`-only. Set the same `USAGE_CONTEXT_SECRET` on the dashboard, this engine, and any proxy that signs `X-Usage-Context`. If they differ, dashboard Verify calls 403, or writes are attributed to the system principal.

Ingest-time conflict detection is per-brain (`GET`/`PUT /retrieve/settings`, field `conflict_detect`: `off` / `scan` / `scan_llm`) and defaults to `off`. `off` and `scan` can be set with a normal brain PAT. `scan_llm` requires the `conflicts-llm` token scope; the system PAT keeps full access. Without the scope, `PUT` and MCP `update_brain_settings` return 403. `CONFLICT_DETECT_DISALLOW_SCAN_LLM=true` refuses `scan_llm` on this host (unset = no extra restriction). A brain stored as `scan_llm` then degrades to `scan` at ingest. `CONFLICT_DETECT_FORCE_OFF=true` turns it off for every brain. `CONFLICT_DETECT_ON_INGEST=true` keeps the legacy global-on meaning (LLM adjudication then follows `CONFLICT_DETECT_LLM`). Enabling `scan` or `scan_llm` on a brain with 50,000 or more relationships does not block; the response includes `warning` because ingest may be slower (measured p95 about 5s at 50k relationships and 54s at 200k). On-demand `POST /retrieve/conflicts/scan` is unchanged and still honors `CONFLICT_DETECT_MAX_RELATIONSHIPS` (default `10000`). MCP tools: `get_brain_settings`, `update_brain_settings`.

**Conflict-key backfill (ops):** Neo4j conflict scans prefer stored `name_key` / `pred_key`. New writes persist those keys; existing brains need a one-time backfill. Run it **per brain before enabling detection on brains over ~50k relationships**:

```bash
poetry run python scripts/backfill_conflict_keys.py --brain-id YOUR_BRAIN
# or enqueue a worker:
# POST /system/brains/{brain_id}/backfill-conflict-keys   (system PAT)
```

The job is idempotent and resumable (a persisted `backfill_status` of `pending` / `running` / `done` on the brain record survives restarts). Repeat until the JSON `status` is `done`. Community Neo4j only has the `neo4j` database — pass `--brain-id neo4j` there. Enabling `scan` / `scan_llm` auto-enqueues the job when the marker is not `done`. `GET /retrieve/settings` and MCP `get_brain_settings` include `backfill_status`.

Shipped Compose runs `brainapi-conflict-worker` and sets `CONFLICT_SCAN_DEDICATED_WORKER=true`, so the ingest worker does not consume `conflict_scan`. `CONFLICT_SCAN_DEDICATED_WORKER` defaults to **false** when unset: hosts that only update the image keep the main worker consuming that queue. If you do not deploy the dedicated service, set `CONFLICT_SCAN_DEDICATED_WORKER=false` (or leave it unset) so scans and backfill still run. The dedicated worker publishes no host ports.

## Document parsing

Self-host templates default to `OCR_MODE=docling` so PDF and Office uploads stay on this host. They never call Lumen-hosted services unless you opt in. The published image does not include the `docling-ocr` extra; install it with `python scripts/install_extras.py docling-ocr` in a custom image, or those uploads fail locally instead of leaving this host.

Hosted parsing is an explicit opt-in:

```bash
OCR_MODE="docparser"
DOCPARSER_ENDPOINT="https://docparser.lumen-labs.ai"
DOCPARSER_TOKEN="your-docparser-token"
DOCPARSER_TIMEOUT_SECONDS="20"
```

A slow or unreachable parser is bounded by `DOCPARSER_TIMEOUT_SECONDS` (default 20, under nginx's 60s) and runs off the API event loop so `/health` stays responsive. A failed or timed-out parse marks the ingest failed.

Required Compose interpolation names (no values here): `BRAINAPI_IMAGE`, `BRAINAPI_ENV_FILE`, `REDIS_PASSWORD`, plus profile backends (`POSTGRES_PASSWORD` on light; `NEO4J_PASSWORD`, `NEO4J_ACCEPT_LICENSE_AGREEMENT`, `MONGO_PASSWORD`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MILVUS_TOKEN`, `MILVUS_ROOT_PASSWORD` on heavy).

Required application names from the env templates include: `BRAINPAT_TOKEN`, `BRAINPAT_SCOPES`, `USAGE_CONTEXT_SECRET`, `CELERY_WORKER_CONCURRENCY`, `CONFLICT_SCAN_DEDICATED_WORKER`, `CONFLICT_SCAN_WORKER_CONCURRENCY`, `CELERY_BACKEND`, `REDIS_HOST`, `REDIS_PORT`, `PLUGIN_FAILURE_POLICY`. Light also needs `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_USERNAME`, `POSTGRES_SYSTEM_DATABASE`, `DATA_DB`, `VECTOR_DB`, `GRAPH_DB`. Heavy also needs `NEO4J_HOST`, `NEO4J_PORT`, `NEO4J_USERNAME`, `MONGO_HOST`, `MONGO_PORT`, `MONGO_USERNAME`, `MONGO_SYSTEM_DATABASE`, `MILVUS_HOST`, `MILVUS_PORT`.

Model and embedding credentials stay in the operator env file. Do not commit them.

## Plugins

Image plugins (including `source_sync`) load from `PLUGINS_DIR` (`/app/plugins` in Compose). Custom installs use `PLUGINS_EXTRA_DIR` (`/app/custom-plugins`, the `brainapi-plugins` volume). `BRAINAPI_PLUGINS` installs named plugins into the extra directory at startup. Later extra plugins with the same name override the image copy.

## Source sync (versioned rules)

The `source_sync` plugin is baked into the image. Create a source with `POST /source-sync/sources` (`source_type=zendesk_guide`, `sync_mode=webhook` or `poll`).

Webhook mode: set `webhook_secret_env` to the name of the env var that holds the HMAC secret. Send `X-Source-Sync-Signature` and `X-Source-Sync-Timestamp` (or the Zendesk signature headers). Signatures are rejected when the timestamp is stale (`SOURCE_SYNC_WEBHOOK_MAX_AGE_SECONDS`).

Poll and webhook catch-up: set `base_url` and `api_token_env` (and `api_email` when the connector needs it). Beat runs `source_sync.recheck_due_sources` on `SOURCE_SYNC_RECHECK_SECONDS`. Catch-up poll runs for webhook sources that have API credentials so missed webhooks are filled in. Listing uses cursor pagination (`page[size]`, default 100 via `SOURCE_SYNC_LIST_PAGE_SIZE`) and stops after `SOURCE_SYNC_LIST_MAX_PAGES` (default 500). A malformed page still fails the poll. If the page cap is hit, creates and updates from the fetched pages still apply, deletes are skipped, and `listing_truncated` is stored on the source. A source whose live listing always exceeds that page cap never gets a complete live set, so deletes are never applied; raise the cap or split the source. Poll and catch-up emit deletes for documents that disappeared from a complete live list, unless that would retire more than `SOURCE_SYNC_DELETE_MAX_RATIO` of the previous set or more than `SOURCE_SYNC_DELETE_MAX_PAGES`. That skip is stored on the source (`pending_delete_count`, `pending_delete_first_seen`) and recorded once as a `retirement_blocked` dead letter. Approve those deletes with `POST /source-sync/sources/{id}/approve-deletes` (or the `source_sync_approve_deletes` MCP tool), sending the `pending_delete_count` and `pending_delete_hash` from `GET /source-sync/sources/{id}`. If the pending id set changes before the next poll, the approval is rejected and must be repeated. A source-sync upsert pointer is saved only after ingest extraction succeeds. A source-sync update that loses the per-document lock is retried, then recorded in the dead-letter store instead of being dropped.

Source records, document heads, seen ids, and dead letters are stored in the system database (Postgres or Mongo), not only Redis. Redis is used for short document locks.

The ingest worker consumes `source_sync` and `source_sync_dead` (and the other ingest queues) through `src.workers.run_worker`. `conflict_scan` is consumed by `brainapi-conflict-worker` unless `CONFLICT_SCAN_DEDICATED_WORKER` is false.

## Help-center audit (re-crawl)

Configure a crawl spec with `PUT /ingest/crawl-spec` and optionally `POST /ingest/crawl-spec/run`. Requires crawler env names: `CRAWLER_PROVIDER`, `LUMEN_CRAWLER_KEY`, `LUMEN_CRAWLER_ENDPOINT`, `CRAWLER_POLL_TIMEOUT_SECONDS`.

The worker timer (`HELP_CENTER_CRAWL_TICK_SECONDS`) enqueues due specs. A spec already in flight is not started again, including forced manual runs.

Only HTTP 404/410 pages are retired. Previously seen pages that are not linked in this run are fetched again, up to `HELP_CENTER_RECHECK_MAX_PAGES` (default 50) per run. They retire only on a real 404/410. The first crawler quota or rate-limit error stops further re-checks for that run. Unchecked URLs stay in the last-seen set for the next run. Timeouts, blocks, 5xx, and crawl-limit truncation do not retire. A run that would retire more pages than `HELP_CENTER_RETIRE_MAX_RATIO` of the previous set, or more than `HELP_CENTER_RETIRE_MAX_PAGES`, skips retirement and keeps the previous last-seen set. Facts that still cite other live sources are not closed.

Disabling or deleting a spec during a run is kept when the run finishes.

## Read replicas and published revisions

Light-profile brains live in one Postgres database per brain (`brain_<id>`). Cross-region reads should ship that committed database, then serve retrieval from a read-only engine.

Environment:

- `READ_ONLY_REPLICA` defaults to `false`. When `true`, API and MCP serve reads, `/health` and `/ready` report `role=read_only`, and writes return HTTP 405 with error code `read_only_replica`. Do not start Celery workers on that host.
- `POSTGRES_READ_URL` is optional. When set, retrieval queries use that Postgres URL. When unset, reads use `POSTGRES_HOST`.

Cache contract for the control plane:

- `GET /retrieve/revision` returns `{brain_id, revision, etag}`.
- Successful brain-scoped reads include `X-Brain-Revision` and `ETag`.
- Key cached `find_memory` / retrieval responses by `(brain_id, revision, query_hash)`.
- The revision advances when a committed write, ingest publication, source-sync apply, or brain clear changes retrieval state.

Snapshot commands:

```sh
brainapi replica export --brain-id demo --out /tmp/brain-demo
brainapi replica import --in /tmp/brain-demo
brainapi replica check-replication --brain-id demo
brainapi replica prepare-replication --brain-id demo
brainapi replica revision --brain-id demo
```

`CREATE DATABASE` is not replicated. Create or import the brain database on the regional Postgres before starting a logical subscription. Prefer snapshot export/import unless both regions already share a prepared publication.

## Spreadsheets

Leave `SPREADSHEET_EXPERIMENT_BRAINS` empty to keep spreadsheet import off. Set it to a comma-separated list of brain keys, or `*`, only when that host should enable it.

## Upgrade

1. Back up with `deploy/brainapi-backup backup` (see `deploy/README.md`).
2. Point `BRAINAPI_IMAGE` at a published `vX.Y.Z-<shortsha>` tag in the private env file.
3. `docker compose --env-file ... -f deploy/docker-compose.<profile>.yaml up -d --wait`
4. System tables/collections are created on startup (`CREATE TABLE IF NOT EXISTS` / upsert). Existing brains keep their data.
5. Verify `/health` (`version` matches the image tag, for example `2.23.2`), then a source-sync webhook or poll, then a crawl-spec run if you use re-crawl.

nginx re-resolves the API and MCP upstreams through Docker DNS (`valid=10s`), so recreating those containers no longer leaves 502s. Restarting nginx after an image change is not required.

Do not mix light and heavy under the same Compose project name. Do not mount a volume over `/app/plugins`; custom plugins belong in `PLUGINS_EXTRA_DIR`.
