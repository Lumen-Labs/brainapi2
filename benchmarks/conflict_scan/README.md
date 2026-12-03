# Conflict-scan scale harness

Local Neo4j measurement of graph persist vs scan-only conflict detection
(`CONFLICT_DETECT_ON_INGEST` on, leftover-pair judging off). The harness
does not change product defaults and does not call a remote adjudicator.

## What it measures

- Ingest persist latency (p50/p95/p99) with detection off
- Persist + scoped `detect_conflicts` with detection on
- Full-scan time, cap/truncated/overflow, precision/recall vs seeded conflicts
- PROFILE/EXPLAIN of the Neo4j name-match query and a full-scan page
- How many leftover-pair judging calls would be made per ingest
  (`ceil(min(pairs, 20) / 10)`)
- The four live Neo4j tests in `tests/test_conflict_scan_neo4j_e2e.py`
- After the largest tier, a late-UUID `FOUNDED_IN` pair to show 10k-cap coverage vs scoped ingest

## Setup

Community Neo4j (default database `neo4j`) on `localhost:7687`, password
`test-password` to match the test suite. Example:

```bash
neo4j-admin dbms set-initial-password test-password
neo4j start
```

Python deps: project venv plus `neo4j`, `pytest`, `pydantic`, `python-dotenv`.

## Run

```bash
PYTHONPATH=. .venv/bin/python -m benchmarks.conflict_scan --self-test-only
PYTHONPATH=. .venv/bin/python -m benchmarks.conflict_scan --tiers 1000,10000,50000,200000
```

Writes `RESULTS.md` and `results.json` next to this file.

Draft technical write-up from those numbers: [`WRITEUP.md`](WRITEUP.md) (not for publication).
