# Protecting stored brain credentials

The engine requires `BRAIN_PAT_ENCRYPTION_KEY`, a standard base64 encoding of 32 random bytes. Generate it once per deployment in a secret manager, or pipe the output of `openssl rand -base64 32` directly into your secret manager. Inject the same value into the API, MCP, workers and migration process. Keep a recoverable copy separate from the registry. Never commit it, use the system PAT as the key or regenerate it on restart. A fresh installation needs only this configuration.

## Upgrade a registry

Schedule downtime. Existing brain PATs keep their values and native scopes. Keep the existing system token and issuer URL unchanged so hosted MCP clients can keep using valid OAuth grants. Clients with old plaintext PAT links must authorize again. The new engine rejects plaintext registry records and ignores the old Redis namespace. An older engine cannot read the new records correctly.

1. Back up the registry securely. Stop all replicas, workers and other writers. Check that the migration process uses the intended engine environment, including `DATA_DB` (`postgresql` or `mongo`), registry database and Redis. For PostgreSQL use `POSTGRES_SYSTEM_DATABASE` or its fallback `POSTGRES_DATABASE`. Use the new release's dependencies and the same environment as the service. When `ENV` is set, the engine can load overrides from `.env.$ENV`.
2. Run the inspection from the repository root. The command defaults to dry run and reports only the backend, mode and counts. Check the registry row count against the expected deployment. Check Redis ownership too. Applying clears `system:brainpat:*` and `system:brainpat-scopes:*`. It moves known OAuth client registrations, consent requests, encrypted grants and client access lists from `mcp:oauth:` into `mcp:secure-oauth:v2:`, preserving expiry times. It drops plaintext PAT links and their grant records, leaving unknown collections alone. The count `cache_entries_to_purge` includes the old copies of records being moved. The count `oauth_entries_to_preserve` reports how many will be copied.
3. Apply once and inspect again. Keep services stopped until the inspection reports zero registry changes and zero pending credential cache entries.

```sh
python -m scripts.migrate_brain_pats --dry-run
python -m scripts.migrate_brain_pats --apply
python -m scripts.migrate_brain_pats --dry-run
```

The runtime image includes this module. With its default entrypoint, pass `-m scripts.migrate_brain_pats --dry-run` as the container command. Use Redis 6.2 or newer for atomic OAuth grant consumption.

4. Restart only upgraded services. Test an existing PAT and verify that the system brain list omits PATs by default. An authorized system operator can still retrieve credentials with `GET /system/brains-list?include_pats=true`. Keep that response out of logs. Use `POST /system/brains/{brain_id}/rotate-pat` to replace an individual PAT and invalidate the old value. OAuth clients connected with that PAT must authorize again.

The migrator checks the whole registry before writing. It stops on inconsistent fields, duplicate names or PATs, failed authentication or malformed records. PostgreSQL uses a single locked transaction. MongoDB applies individual conditional updates. Redis cleanup follows the registry writes. After a partial failure, keep writers offline, fix the cause and rerun with the same keys. For rollback, restore a protected pre-upgrade snapshot with its matching application version and key. Never point an old release at the migrated registry.

## Rotate the storage key

During another offline window, configure the migration process with the current key in `BRAIN_PAT_PREVIOUS_ENCRYPTION_KEY` and a newly generated target key in `BRAIN_PAT_ENCRYPTION_KEY`. The previous key is used only with `--rekey`. Applying also clears known OAuth collections in both namespaces. Clients must register and authorize again after storage-key rotation.

```sh
python -m scripts.migrate_brain_pats --rekey --dry-run
python -m scripts.migrate_brain_pats --rekey --apply
python -m scripts.migrate_brain_pats --dry-run
```

After verification, deploy only the target key to every service. Retain the prior key separately for any backups that still require it. Storage-key rotation preserves PAT values. Replace exposed PATs separately.

## Storage and backups

The engine derives separate encryption and lookup keys with HKDF-SHA256. AES-256-GCM binds each PAT to its brain ID and name. MongoDB stores `pat_ciphertext` and `pat_digest`. PostgreSQL stores the ciphertext in `document.pat_ciphertext` and uses the existing indexed `pat` column for an HMAC-SHA256 fingerprint. The plaintext field is removed from both documents. MCP uses a separate key purpose, encrypted Redis values and fingerprinted identifiers.

Brain archive exports omit registry credentials. Imports issue a fresh credential. Older database snapshots, Redis persistence files, replication logs and exports outside the engine may still contain plaintext. Restrict access to them and retire them under your retention policy. The migration does not rewrite historical backups.

## Direct managed access

A connected host accepts existing `bapi_` keys at the engine origin and `/mcp`. Send an Authorization bearer header. For REST, use `X-Brain-ID`. For Streamable HTTP MCP, use the `brain_id` tool argument. `list_brains` discovers eligible brains on this host. Managed keys cannot grant OAuth access, run raw database queries or call plugins.

Set `BRAINAPI_KEY_AUTH_URL` to the host billing service's private `/internal/managed-keys/authorize` endpoint on both REST and MCP. Set a matching `BRAINAPI_KEY_AUTH_SECRET` of at least 32 characters on all three processes. Configure the billing service with the correct `BRAINAPI_HOST_ID` and access to the migrated dashboard database. Expose both public transports through host billing and keep internal routes private. Deploy the billing and engine changes together. OAuth introspection returns a lowercase SHA-256 PAT digest in `pat_hash`. Supply a matching `INTERNAL_INTROSPECT_SECRET` of at least 32 characters on both services, or use the shared `BRAINAPI_KEY_AUTH_SECRET` fallback. The dashboard HTTP gateway is optional. Standalone engines without the authorization service reject managed keys.

When rekeying a managed host, keep the host provisioning secret store in sync with the new registry key. Update derived authorization secrets on all three services together. For an existing private host, use the dashboard's `scripts/migrate-deployment-credentials.ts --rotate-host-key <deployment-id>` with the same previous and target keys. Follow the coordinated offline procedure in `brainapi-maas-nextjs/docs/deployment-credential-migration.md`. The import command only initializes missing keys.
