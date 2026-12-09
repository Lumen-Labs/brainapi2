# Ingest several text documents with one publication

Use `POST /ingest/batch` on a **staged engine** for seed loads that would otherwise
publish once per text document. The engine stages each document separately,
then holds the usual per-brain publication gate once while publishing successful
items. It does not silently fall back to N individual ingests. Retrieval and
exploration can still return 503 with Retry-After during publication; staging
is not a guarantee of higher extraction throughput or shorter total runtime.

Supply your ordinary BrainPAT and X-Brain-ID headers on submission **and**
polling. Do not mix revisions of the same source in one batch.

```http
POST /ingest/batch
Content-Type: application/json
X-Brain-ID: example
BrainPAT: <your-brain-pat>

{
  "documents": [
    {"source_id": "handbook-01", "text": "The office opens at nine."},
    {"source_id": "handbook-02", "text": "The courier arrives at noon.",
     "source_timestamp": "2026-03-01T10:00:00Z"}
  ],
  "skip_enrichment": false
}
```

A 202 response carries one `task_id` for the whole batch. Keep it with the
original document order. The server persists all dispatch intents before
responding; its staged worker recovery loop dispatches them, including after
a restart. The request itself initiates no publication.

- Maximum **64 documents**, **1 MiB** total JSON request (including metadata,
  punctuation and escaping), **256 KiB** per text measured in UTF-8 bytes.
  A lower installation `STAGED_UPLOAD_MAX_BYTES` or upstream proxy limit still
  applies. For larger loads, submit multiple batches. A longer batch can hold
  the gate longer, so use smaller batches for latency-sensitive brains.
- Each item needs nonblank text and a stable, distinct source_id (maximum 128
  characters). The optional source timestamp must be parseable by the engine;
  use ISO 8601. Blank/invalid items, oversized text and repeated source IDs
  are failed individually; malformed envelopes, empty/over-count batches
  (422), and oversized request bodies (413) are rejected as a whole.
- Requires STAGED_INGESTION_ENABLED=1 and a functioning staged worker and
  shared lock volume. Enrichment (the default) also requires
  STAGED_ENRICHMENT_ENABLED=1. Use skip_enrichment=true only if you intend
  to skip the knowledge graph and keep source text and embeddings instead.
  No changes to the existing single-document or structured endpoints.

## Poll, then retry only failures

`GET /tasks/{task_id}` returns ordered items with zero-based indexes, not
source text or stack traces. For example, after a mixed outcome:

```json
{"task_id": "…", "status": "partial_failed", "items": [
  {"index": 0, "status": "published"},
  {"index": 1, "status": "failed", "error": "processing_failed"}
]}
```

Pending/running items are not yet staged; staged items are **not yet live**.
Wait for the root to settle. On completed/partial_failed, keep published items
and resubmit only failed indexes in a **new** batch. Correct invalid_document,
document_too_large, or duplicate_source_id errors before retrying. An exhausted
worker attempt is reported as processing_failed. If no item succeeds, the
batch is failed with no publication. A rolled-back run can report not_published.
If a settlement/rollback is unconfirmed, investigate before retrying; do not
assume a replay is safe. POST creates a new task, not an idempotency key.
