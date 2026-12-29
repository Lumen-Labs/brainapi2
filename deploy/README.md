# BrainAPI deploy profiles

Choose **heavy** or **light** when bringing up a new deployment. Customer self-host steps (source sync, help-center re-crawl, upgrade) are in [`docs/self-host.md`](../docs/self-host.md).

| | Heavy | Light |
| --- | --- | --- |
| Compose | [`docker-compose.heavy.yaml`](docker-compose.heavy.yaml) | [`docker-compose.light.yaml`](docker-compose.light.yaml) |
| Env template | [`env.heavy.example`](env.heavy.example) | [`env.light.example`](env.light.example) |
| Graph | Neo4j | NetworkX on Postgres |
| Data | MongoDB | PostgreSQL |
| Vectors | Milvus | PostgreSQL + pgvector |
| LLMs | Same as `deploy/env.heavy.example` | Same as `deploy/env.light.example` |
| Embeddings | Azure | OpenAI (`text-embedding-3-large`) |
| Container limits | Full (current production) | Smaller footprint (`mem_limit` / `cpus`) |
| Suggested VM | ~8–16 GB RAM / 4+ vCPU | ~2 GB RAM / 1 vCPU |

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

## Quick start

Set `BRAIN_PAT_ENCRYPTION_KEY` to a persistent, deployment-specific secret containing
32 random bytes in standard base64. Use the same key across API, MCP, workers and
restore operations. For an existing installation, follow the [offline upgrade
instructions](../docs/brain-pat-storage.md) before starting this image.

The heavy profile uses Neo4j Enterprise (`neo4j:5.26.16-enterprise`) because each brain is a Neo4j database. Set `NEO4J_ACCEPT_LICENSE_AGREEMENT` to `yes` or `eval` only if you hold a Neo4j licence; Compose refuses to start when it is unset. Community is not a drop-in replacement for this profile.

```bash
# 1. Copy a profile template outside the repository and replace every secret.
sudo install -d -m 755 /etc/brainapi
sudo install -m 600 -o "$USER" deploy/env.light.example /etc/brainapi/light.env
# Set BRAINAPI_ENV_FILE to the absolute file path in /etc/brainapi/light.env.
# GHCR tags are `vX.Y.Z-<shortsha>` (example: `v2.23.2-5826a97b`). Bare `v2.23.2` / `v2.22.0` 404.

# 2. Validate first, then start and wait for health.
# Light compose `name:` is brainapi; heavy is brainapi-heavy.
docker compose --env-file /etc/brainapi/light.env \
  -f deploy/docker-compose.light.yaml config -q
docker compose --env-file /etc/brainapi/light.env \
  -f deploy/docker-compose.light.yaml up -d --wait
curl -sS http://localhost/health
curl -sS http://localhost/ready
# {"status":"ok","service":"brainapi","version":"2.23.2","build":"..."}
# `version` comes from the image tag, not pyproject (2.23.0).
# or
docker compose --env-file /etc/brainapi/heavy.env \
  -f deploy/docker-compose.heavy.yaml up -d --wait
```

Only nginx publishes host ports (`80` and `443`). The API, embedded Console,
and MCP are reached through `/`, `/console/`, and `/mcp`. `brainapi-conflict-worker`
consumes only `conflict_scan` and publishes no ports. Shipped Compose sets
`CONFLICT_SCAN_DEDICATED_WORKER=true`. The image default is false when that
env is unset, so an image-only upgrade still processes scans on the main
worker. The checked-in TLS
server rejects handshakes until an operator mounts a certificate-specific
nginx server file; do not expose port 80 beyond a trusted proxy without HTTPS.

## Light sizing

| Service | Heavy | Light |
| --- | --- | --- |
| nginx | 128m / 0.2 CPU | 64m / 0.1 CPU |
| redis | 2048m / 0.5 CPU (`maxmemory 1500mb`) | 256m / 0.1 CPU (`maxmemory 192mb`) |
| postgres | — (not in heavy compose) | 768m / 0.35 CPU |
| neo4j / milvus / mongo / etcd / minio | present | omitted |
| api / worker / mcp | 2–4g / 1–2 CPU | 768m / 0.5 CPU each |
| conflict worker | 2g / 1 CPU | 768m / 0.5 CPU |
| celery `--concurrency` (ingest) | 2 | 1 |
| `CONFLICT_SCAN_WORKER_CONCURRENCY` | 1 | 1 |
| `CELERY_WORKER_CONCURRENCY` | 4 | 1 |

## Notes

- GET `/retrieve/context` puts the question in the query string. Prefer POST
  for sensitive questions. The API access log redacts `text`, and the bundled
  nginx `main` format logs that path as `/retrieve/context?text=[redacted]`
  using the normalized `$uri` (including percent-encoded paths). Referer
  query strings that point at `/retrieve/` (including encoded paths) are
  redacted the same way. Checking in
  this config does not change already-running production servers; they pick
  it up only when the stack is redeployed with these files.
- `BRAINAPI_IMAGE`, `BRAINAPI_ENV_FILE`, Redis credentials, and profile backend
  credentials are required and fail during Compose interpolation when absent.
- Self-host templates set `BRAINPAT_SCOPES="brainapi verification"` so the
  system PAT can verify facts from the MaaS dashboard. `USAGE_CONTEXT_SECRET`
  must be identical on the dashboard, this engine, and any proxy that signs
  `X-Usage-Context`.
- Mount cloud credentials with a private operator-owned Compose override; no
  host-specific credential path is present in the production profiles.
- Do not mix profiles under the same Compose project name. Their volume layouts
  and restore order differ.

## Staged ingestion and cancellation

Set `STAGED_INGESTION_ENABLED=1` in the profile environment to stage eligible imports. Text and URL requests that skip enrichment can use staging with this flag alone. Set `STAGED_ENRICHMENT_ENABLED=1` as well to stage enriched imports, structured inputs, and files. Both flags default to off.

Use the same configuration on the API and ingestion worker. The supplied profiles mount the same named volume at `/app/ingest-publication-locks` and set `INGEST_PUBLICATION_LOCK_DIR` to that path. Custom deployments need one shared, writable filesystem with compatible file locks for all participating API and worker processes. Startup checks the directory when staging is enabled.

Workers stage data, graph, and vector changes privately. The publication lock drains existing brain operations and protects readers from seeing only part of an import. New operations can receive HTTP 503 with `Retry-After` during publication. Preserve the shared lock configuration and backend state across restarts so the worker can resume an interrupted publication.

Use the root task's `cancellation_modes` field to determine availability. Deployments may also have older imports with keep-only cancellation or no cancellation support. Hosted progressive imports require platform coordination in addition to crawler configuration. See the [ingestion task guide](https://brainapi.lumen-labs.ai/docs/v2/ingestion/tasks).

## Backup and restore

Backups default to `/srv/brainapi/backups` and are created with mode `0700`.
They contain sensitive application data (including stored brain credentials),
so encrypt and access-control the backup directory. The generated manifest
contains only profile/version metadata, service names, restore order, and
checksums; it never contains secrets.

The default backup project name matches compose: `brainapi` (light) and `brainapi-heavy` (heavy). Override with `--project-name` only when you started the stack with a different name (CI uses `brainapi-ci`). `/srv/brainapi/backups` must be created with sudo (`sudo install -d -m 700 -o "$USER" /srv/brainapi/backups`) or overridden with `--backup-dir`. A failed backup deletes the partial directory so it does not leave a 0-byte dump. If restarting the stack after backup fails, the command exits non-zero.

```bash
sudo install -d -m 700 -o "$USER" /srv/brainapi/backups
deploy/brainapi-backup backup --profile light \
  --env-file /etc/brainapi/light.env
deploy/brainapi-backup verify --profile light \
  --env-file /etc/brainapi/light.env --archive /srv/brainapi/backups/light-UTCSTAMP
# Restore requires a stopped, empty volume set. Tear down first:
docker compose --env-file /etc/brainapi/light.env \
  -f deploy/docker-compose.light.yaml down -v
deploy/brainapi-backup restore --profile light \
  --env-file /etc/brainapi/light.env --archive /srv/brainapi/backups/light-UTCSTAMP
```

When the stack was started with the CI stub, pass `--compose-file deploy/docker-compose.ci.yaml` on backup and restore. If you omit it, backup inspects the running stack and uses the same compose files; a mismatch or a failed restart exits non-zero.

Backup stops nginx, API, MCP, and workers before capture. Restore refuses a
running stack, a profile/image mismatch, a checksum mismatch, or any non-empty
target volume. Use a documented maintenance window and retain the generated
manifest with the release artifacts. Light backups include the system registry
plus an individual custom-format dump for every `brain_*` PostgreSQL database.

### Export and import one brain

The API can export a single brain while the stack runs and import it into this
or another server, light or heavy. Files use the open
[Brain Archive Format](https://github.com/Lumen-Labs/brain-archive-format).
All calls need the system key.

```bash
curl -X POST -H "BrainPAT: $BRAINPAT_TOKEN" \
  https://HOST/system/brains/BRAIN/exports
curl -H "BrainPAT: $BRAINPAT_TOKEN" https://HOST/system/exports/TASK_ID
curl -H "BrainPAT: $BRAINPAT_TOKEN" -o BRAIN.brain \
  https://HOST/system/exports/TASK_ID/download

curl -X POST -H "BrainPAT: $BRAINPAT_TOKEN" \
  -H "Content-Type: application/octet-stream" --upload-file BRAIN.brain \
  "https://HOST/system/imports?brain_id=NEW_BRAIN"
curl -H "BrainPAT: $BRAINPAT_TOKEN" https://HOST/system/imports/TASK_ID
```

- An export is readable by anyone who has the file. It never contains access
  keys; an imported brain gets a new one.
- An import creates a new brain and refuses a name that is in use. The brain
  stays hidden until every record matches the archive.
- If the server uses another embedding model, the import stops. Add
  `&reembed=true` to embed every text again, which your provider charges for.
- The heavy profile cannot store spreadsheets, so it refuses an archive that
  has some. Add `&skip_spreadsheets=true` to import everything else. The task
  result lists what was left out.
- On the heavy profile, an export pauses writes to that brain until its data is
  copied. Writes wait or return HTTP 503 with `Retry-After` in the meantime.
- Ingestion history and website sync state are not exported. "Purge this
  import" and undoing a website update do not work for data ingested before
  the export, and scheduled website updates must be set up again.
- Exports and imports share the worker with ingestion, so they wait for running
  ingestion tasks and the other way round.
- Files are deleted after `BACKUP_RETENTION_HOURS` (24). Uploads are limited by
  `BACKUP_MAX_UPLOAD_BYTES` and by `client_max_body_size` in nginx (both 10 GB).
- To send a file in parts, for example through a proxy with a body limit:
  `POST /system/imports/uploads?size=BYTES`, then
  `PUT /system/imports/uploads/UPLOAD_ID?offset=BYTES` for each part, then
  `POST /system/imports?brain_id=NEW_BRAIN&upload_id=UPLOAD_ID`. If a part
  fails, send it again. An upload is deleted an hour after its last part.
- Every file is checked in a separate process first, because a small file can
  unpack to far more data. The check may use `BACKUP_IMPORT_MEMORY_BYTES`
  (768 MB), and the unpacked data may not exceed `BACKUP_MAX_IMPORT_BYTES`
  (20 GB). An import also stops when less than 10% of the disk (at most 5 GB)
  is free.

### Copy brains to storage outside the server

`POST /system/backups` copies some or all brains to storage you control. The
server never gets the storage's keys. It asks an https address of yours for
upload links, and sends each object to its link.

```bash
curl -X POST -H "BrainPAT: $BRAINPAT_TOKEN" -H "Content-Type: application/json" \
  -d '{"links_url": "https://YOUR_SERVICE/links", "token": "A_TOKEN_FOR_THIS_BACKUP"}' \
  https://HOST/system/backups
curl -H "BrainPAT: $BRAINPAT_TOKEN" https://HOST/system/backups/TASK_ID
```

Add `"brains": ["BRAIN"]` to copy only some brains.

The server sends `{"paths": [...]}` to `links_url`, at most 16 at a time, with
the token as a bearer token. Answer with
`{"links": [{"path", "url", "headers"}]}` for the objects you don't have yet,
and an empty list when you have them all. The server sends each object with
`PUT` and those headers. `200` means stored, and `412` means you already had it.
Objects are named by their SHA-256, so your storage can check them.

- `result.snapshot` identifies the finished backup. Its file is sent last, so a
  backup without it is incomplete.
- The first backup sends everything. Later ones send only what changed.
- A failed backup can be started again. It doesn't send stored objects twice.
- One backup runs at a time, and it shares the worker with ingestion.
- The server keeps a compressed copy of the latest backup in
  `BACKUPS_DIR/offsite`, to work out what changed. If it is deleted, the next
  backup sends everything again.
- Access keys are never included. Anyone who can read the storage can read the
  brains.

`POST /system/backups/restore` rebuilds one brain from a finished backup. Send
the same kind of `links_url` and token, plus `result.snapshot`, the new brain
name, and the brain's name inside that backup:

```bash
curl -X POST -H "BrainPAT: $BRAINPAT_TOKEN" -H "Content-Type: application/json" \
  -d '{"links_url": "https://YOUR_SERVICE/links", "token": "A_TOKEN_FOR_THIS_RESTORE", "snapshot": "SNAPSHOT", "brain_id": "NEWBRAIN", "brain_key": "BRAIN"}' \
  https://HOST/system/backups/restore
curl -H "BrainPAT: $BRAINPAT_TOKEN" https://HOST/system/backups/restore/TASK_ID
```

For a restore, answer `{"paths": [...], "download": true}` with download links
for every requested path. The new brain name must be free.

### Repair relationships that share an embedding

Up to v2.23.10, relationships with the same text could share one stored
embedding, so searches scored them with the wrong text. New data is not
affected. On PostgreSQL, count the affected records first, then repair them.
The repair calls your embedding provider once per distinct text; the dry run
shows how many (`texts`). It continues where it stopped if you run it again.

```bash
docker compose exec brainapi python -m src.scripts.repair_shared_vectors --all --dry-run
docker compose exec brainapi python -m src.scripts.repair_shared_vectors --all --workers 4
```

### Repair relationships embedded by name only

Up to v2.23.10, a relationship whose description was stored only in its
properties was embedded by its name, for example `REQUIRES`, so searches missed
its content. New data is not affected. On PostgreSQL, run this after the repair
above and while no import is running, because sections already extracted by an
older version still carry the old embedding. It can be run again safely.

```bash
docker compose exec brainapi python -m src.scripts.repair_name_only_vectors --all --dry-run
docker compose exec brainapi python -m src.scripts.repair_name_only_vectors --all --workers 4
```

## Production validation

The CI-only Compose override supplies a deterministic OpenAI-compatible model
stub; it is not a production deployment file. It lets both profiles exercise
the complete storage and gateway path without external model credentials:

```bash
docker compose --env-file /etc/brainapi/light.env \
  -f deploy/docker-compose.light.yaml \
  -f deploy/docker-compose.ci.yaml up -d --wait
python scripts/production_smoke.py exercise --profile light \
  --system-token "$BRAINPAT_TOKEN" --artifact-dir release-artifacts
```

After backup, clean-volume restore, and restart, run the same tool with
`verify-restore`. CI retains the profile smoke, latency, restore, backup
manifest, image audit, and SBOM evidence. The tag workflow downloads the exact
commit's successful light and heavy artifacts and runs the release-readiness
gate before any image can be published. A stable `vX.Y.Z` tag may match
`pyproject.toml` `X.Y.Z` or `X.Y.Z.dev0`. If the tag-push publish fails, dispatch
**Publish tagged container** from `main` with that existing tag after the
required checks succeed. Quality CI exports one `linux/amd64`
candidate archive; the heavy runner loads that same archive, and the tag
workflow publishes it unchanged after verifying its recorded image ID.

## Public documentation sandbox

The anonymous sandbox is an opt-in extension of the light profile. Merge
[`env.public-demo.example`](env.public-demo.example) into the deployment's
private environment, deploy the current API and worker image, and seed only the
dedicated `agentdemo` brain:

```bash
docker compose --env-file /etc/brainapi/light.env -f deploy/docker-compose.light.yaml up -d
docker compose --env-file /etc/brainapi/light.env -f deploy/docker-compose.light.yaml exec brainapi \
  python scripts/seed_public_demo.py --api-url http://localhost:8000
```

The seed command downloads the published V2 documentation, records its SHA-256
marker, skips an already-current corpus, and polls the asynchronous ingestion
task. It requires the private system `BRAINPAT_TOKEN` inside the deployment; do
not expose that token through the gateway. After the first successful seed,
`BRAIN_CREATION_ALLOWED` may be returned to the operator's normal setting.

Expose the API origin as `api.brain-api.dev`, with TLS, and put the Cloudflare
gateway in front of root-domain `/api/*`. The application itself deliberately
does not implement client rate limiting; the checked-in gateway owns the
30-request/60-second demo limit.

### Effective dates at ingest (CTO-128, opt-in)

Set `INGEST_EFFECTIVE_DATES_ENABLED=1` on API and ingestion-worker processes
together. The flag defaults to off. This affects new ingests only, not a
migration or a change to the meaning of older undated rows. All participating
replicas must use the same Redis primary for their source leases. Effective
dates alone do not require `INGEST_PUBLICATION_LOCK_DIR`; staging keeps its
existing publication-gate setup. Drain old staged runs before changing the
flag or rolling out mixed worker versions.

- Precedence: explicit `valid_at` (or canonical `valid_from` when no
  `valid_at` is supplied) wins. An unambiguous exact day from an explicit
  effective-date cue can override `source_timestamp` (which remains source
  provenance). Otherwise, prefer `source_timestamp`, then a grounded
  weaker/coarser date, then the original ingestion reference.
- Deterministic English cues include “effective on/from/in”, “takes effect”,
  and common dated events such as “joined ... on”. Relative phrases such as
  “yesterday” or “next month” require an unambiguous `document_date` or
  `session_date` in text-ingest `meta_keys`, or a `Document date:` /
  `Session date:` header. The worker does not resolve them against wall time.
  It does not interpret publication dates, version numbers, or date mentions
  without an effective/event cue as effective dates.
- The worker writes `valid_at`, `valid_at_precision` and `valid_at_source`
  onto fact edges and passage metadata. A month/year is preserved as written
  (`2024-03` / `2024`); the `valid_from` filter only admits it after that
  period ends, so it does not fabricate a day within that period. The
  `ingest_fallback` label records observed-since-ingest, not historical
  validity. New dispatched tasks carry the same reference on retries.
- Different dates in one source can be attached to separately grounded facts.
  A multi-clause passage is not backdated to one sentence's effective date;
  a standalone document-level `Effective date:` header can govern the
  passage if no competing dates are recognized. This feature does not infer
  retirement dates or reconstruct historical effective periods without
  source evidence.
- For a source with revisions, publication timestamps order the documents
  when both are supplied. Otherwise, or when they tie, use stable ingestion
  acceptance order. An undated correction carries forward the latest dated
  publication already accepted for the source: a delayed older dated input
  cannot replace it, and an input tied with that inherited date is ambiguous.
  Effective time only determines validity and the boundary
  at which the superseded revision closes. A future revision corrected
  before its start has an empty valid-time interval. A task that makes no
  change due to order reports `revision_status: skipped_stale` or
  `skipped_ambiguous` (batch documents report this as their item status).
- A replacement whose effective date resolves only to a month or year
  does not publish over an existing source. Do not infer the old revision's
  end from the conservative read boundary of a coarse date. Provide a real
  day in `meta_keys.valid_at` to apply the correction. New sources can still
  record coarse dates without closing another version.
- A renewable Redis lease serializes named source writes through publication
  across replicas. Acquisition waits at most five seconds for contention.
  An unstarted revision that cannot acquire the lease fails with a
  `source_revision_lock_*` error and `retryable: true`, including batch items.
  Staged runs verify the current revision set under the source lease before
  writes; if it changed, the task reports `skipped_ambiguous`. Read the new
  current version and resubmit to restage against it. Already-approved partial
  writes use publication recovery rather than being discarded on contention.
- For an ambiguous publication tie you have reviewed, resubmit
  `POST /ingest/` with the same `meta_keys.source_id` and top-level
  `"revision_override": true`. This is opt-in per request. It cannot
  override known stale publication, replace a coarse date with an invented
  day, or bypass a staged publication's source-change check.
