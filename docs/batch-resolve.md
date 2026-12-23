# Staged text-batch resolution (opt-in)

Do not enable on a mixed-version installation. Deploy matching API and worker images first,
then enable BATCH_RESOLVE_ENABLED=1 together with STAGED_INGESTION_ENABLED=1. Normal
staged enrichment prerequisites still apply. The new durable active states and versioned
extraction queue are not handled by older workers. Drain or roll back active batch runs
before disabling the flag or reverting images. No configuration is changed by this PR.

With the flag on, POST /ingest/batch defaults to batch mode. The same endpoint accepts
resolve_mode=batch or resolve_mode=legacy explicitly; the first returns 409 when the
feature is off. A resolved run accepts at most 32 documents and 262,144 total text
characters, within the existing request and per-document byte caps. Existing source IDs
remain the retry and revision identities. Extraction capacity per brain is controlled
by BATCH_EXTRACT_CONCURRENCY (default and upper limit 16, lower limit 1).
No client-provided concurrency value is accepted.

The extraction stage saves private checkpoints without making graph identity decisions.
A renewable Redis identity lease protects graph lookup, canonical planning and publication.
Revision checks are replayed per unit; groups are written only after that unit is approved.
Only a complete set of publishable outputs can replace its extraction manifest. Retry of
the same committed manifest resumes the durable cursor. Closed historical relationships
retain their interval identities. Near-edge matching is conservative: same endpoint pair,
normalized predicate, flow, amount and explicit valid-from slot, then distance <0.1.
It does not equate relations with merely similar descriptions.

## Storage and upgrade note

- No new uniqueness constraint, backfill, ID rewrite or destructive migration.
- No runtime index or other schema change. Batch mode records ckey and aliases_norm
  as additive node properties. Exact ckey lookup may scan nodes when no index exists;
  indexing is deferred to a separate rollout. Legacy nodes use UUID, exact and vector
  lookup. Existing UUIDs and labels remain stable.
- Mongo run documents gain resolve_mode, resolve_state, extract_concurrency, merge_ledger,
  resolve_usage and immutable extract/resolved output references. Audit rows are not
  public API output. Redis holds bounded, temporary recent representatives per brain;
  only terminal runs with matching live nodes can supply cached candidates.
- Same-name, same-type entities with incompatible strong IDs can’t share the historical
  name-derived UUID. Batch resolution salts the secondary identity with its ckey rather
  than merging them. No existing records are rekeyed.
- Batch extraction does not run the optional standalone, per-unit graph consolidator;
  the extractor’s normal enrichment/Janitor remains in place. Validate the bulk-vs-serial
  quality gates before opting in, especially on installations that use consolidation.
