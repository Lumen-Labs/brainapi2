# Primary BrainPAT rotation (operator preview)

The system-only POST `/system/brains/{brain_id}/rotate-pat` is disabled by default.
It replaces one existing primary key and returns `pat` and `rotated_at` with
`Cache-Control: no-store`. This is not a named-key manager and does not change
the system PAT. Never log the response.

Before enabling `BRAIN_PAT_ROTATION_ENABLED=true`:

- Upgrade and drain all REST and MCP replicas. An older replica can still use
  credentials accepted or cached before a rotation. Do not mix versions.
- Verify fail-closed authentication, old key rejection, active new key, and
  rejection of old OAuth authorization codes, access and refresh tokens in
  an isolated installation matching your data store and topology.
- MongoDB requires an existing unconditional, nonsparse, unique ascending
  index on `name_key` with simple collation. Audit existing duplicates and
  resolve ownership before creating that index. The endpoint never creates
  the index or attempts to choose between duplicate registry entries.
  Authorization reads use the primary and rotation uses majority write concern.
- PostgreSQL uses the existing unique `name_key` constraint. It updates the
  registry PAT column and the serialized PAT in one transaction.
- Ensure the dashboard stores the new PAT promptly and requires affected
  integrations to reconnect. A failed or lost response might still follow a
  committed rotation. Verify the current key via the restricted system path
  before retrying; this operation is not idempotent.
