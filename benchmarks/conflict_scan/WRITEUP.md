# Conflict-scan scale benchmark — technical write-up (draft)

**Status:** draft. Not for publication. Numbers below are copied from files already in this repository (`README.md`, `RESULTS.md`, `results.json`) and from merged [PR #185](https://github.com/Lumen-Labs/brainapi2/pull/185). No new measurements were taken for this write-up.

## What was measured

The harness in `benchmarks/conflict_scan/` is a **local Neo4j** measurement of graph persist versus scan-only conflict detection. [PR #185](https://github.com/Lumen-Labs/brainapi2/pull/185) describes it as scan-only: ingest detection on, leftover-pair judging off. It does not change product defaults and does not call a remote adjudicator (`README.md`).

It records (`README.md`):

- ingest persist latency (p50/p95/p99) with detection off
- persist + scoped `detect_conflicts` with detection on
- full-scan time, cap/truncated/overflow, precision/recall vs seeded conflicts
- PROFILE/EXPLAIN of the Neo4j name-match query and a full-scan page
- leftover-pair judging calls that *would* have been made (`ceil(min(pairs, 20) / 10)`)
- the four live Neo4j tests in `tests/test_conflict_scan_neo4j_e2e.py`
- after the largest tier, a late-UUID `FOUNDED_IN` pair to show 10k-cap coverage vs scoped ingest

Measured commit: `1e9679ab33a65307533b26ae80dd3ab21ad9787f`. Neo4j Kernel `['5.26.2']`. Indexes created by the harness: uuid + name RANGE on `:ENTITY` (`RESULTS.md`).

## In-memory self-test (36/36 gold, 0 negative false positives)

`results.json` `self_test` (printed as “self-test (in-memory graph)” in `scale.py`):

| field | value |
| --- | --- |
| relationships | 800 |
| gold | 36 |
| detected_open | 36 |
| gold_hit | 36 |
| recall | 1.0 |
| negative_false_positives | 0 |
| llm_pairs_total | 0 |
| would-be LLM calls | 0 |

That is **36/36 gold conflicts** and **0 negative false positives** on the in-memory set. `use_llm=False` (`scale.py` `self_test()`).

## Scale tiers (Neo4j)

Synthetic QA graph: companies, products, high-degree event hubs, case/whitespace/punctuation name variants, seeded overlapping-claim conflicts (`README.md`, PR #185). Tiers: 1k, 10k, 50k, 200k relationships.

### Ingest-off vs ingest-on p95

From `RESULTS.md` (p50/p95/p99 ms). Headline comparison is **p95**:

| tier | rels after ingest | ingest-off p95 ms | ingest-on total p95 ms |
| --- | --- | --- | --- |
| 1000 | 1315 | 91.1 | 205.0 |
| 10000 | 10342 | 117.4 | 585.4 |
| 50000 | 50342 | 353.5 | 5093.0 |
| 200000 | 200342 | 992.6 | 54356.1 |

Full p50/p95/p99 from the same table:

| tier | rels | ingest-off p50/p95/p99 ms | ingest-on total p50/p95/p99 ms | scan p50 ms | full scan ms | truncated | scanned/total | P | R | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 1315 | 61.0/91.1/122.6 | 68.5/205.0/224.2 | 50.3 | 1230 | False | 1315/1315 | 1.000 | 1.000 | 1.000 |
| 10000 | 10342 | 102.6/117.4/143.7 | 279.7/585.4/711.5 | 249.0 | 9967 | True | 10000/10342 | 1.000 | 1.000 | 1.000 |
| 50000 | 50342 | 284.5/353.5/359.5 | 1121.7/5093.0/5303.7 | 1043.1 | 22836 | True | 9219/50342 | 1.000 | 1.000 | 1.000 |
| 200000 | 200342 | 893.5/992.6/1025.5 | 4374.1/54356.1/54647.7 | 4149.2 | 76933 | True | 9676/200342 | 1.000 | 1.000 | 1.000 |

Would-be LLM calls/ingest p50 is `0.000` at every tier. Errors: 0 (`RESULTS.md`).

`results.json` records the same gold set size at the 1k full-scan default cap: detected_open 36, gold 36, true_positives 36, false_positives 0, negative_false_positives 0. Gold conflict counts grow with the generator at larger tiers (48 / 84 / 264 in `results.json`); precision and recall in the published table remain 1.000.

### Cap coverage is UUID-order, not a completeness claim

`RESULTS.md`: seeded gold facts use early company UUIDs, so a truncated 10k-cap full scan can still report recall 1.0. A `zz-late-*` `FOUNDED_IN` pair inserted after the 200k load was **missed** by the capped full scan (`hit=False`, scanned=9676/200344, 74732.8 ms) and **found** by a scoped ingest scan (`hit=True`, scanned=2, 4033.1 ms).

## Limits (read these before using the numbers)

### Synthetic data only

The graph is generated: companies, products, event hubs, name variants, and seeded overlapping-claim conflicts (`README.md`). These results are not measurements on natural language, user-authored knowledge, or production brains.

### Slowdown from about 50k relationships: per-query name/predicate normalization

`RESULTS.md` “Cypher name/predicate normalization”: both the full-scan page and the name-match page compute `pred_key` with nested Cypher `reduce` over each relationship type (uppercase, map non-`[A-Z0-9]` to `_`, collapse, strip) and then `ORDER BY` that expression. Name matching adds a second per-row `reduce` over `n.name` (lowercase, map whitespace, collapse, trim). Those expressions are **not index-backed**, so cost grows with relationship count times name/type length rather than with the SKIP/LIMIT page size.

Measured 200-row page cost from that section:

| relationships | full-scan page | name-match page |
| --- | --- | --- |
| 1000 | 40.265904000023056 ms, 30774 db hits | 61.96321900000612 ms, 31191 db hits |
| 10000 | 97.67810799996823 ms, 245760 db hits | 119.74032000000534 ms, 124701 db hits |
| 50000 | 305.3516859999945 ms, 1179829 db hits | 263.7554010000258 ms, 584215 db hits |
| 200000 | 1223.323640999979 ms, 4667793 db hits | 1014.9596350001957 ms, 2333655 db hits |

Worst query at 200k (`RESULTS.md`): unlabeled `MATCH (n)-[r]->(m)` + nested `reduce` `pred_key` + `ORDER BY`, `LIMIT 200`: **1223.323640999979 ms**, **4667793** total db hits, worst operator `Projection@neo4j` dbHits=4066567. `LIMIT` does not bound the scan of 200342 rows.

`RESULTS.md` recommended limits: nested `reduce` is a problem from ~50k (ingest-on p95 5.1s) and severe at 200k (ingest-on p95 **54s**). Safe ingest-on name-match ceiling is below 50k relationships unless `name_key` is stored: scan p50 was 1043.1047949999765 ms at 50k and p95 54198.235035200065 ms at the largest tier.

### Detection is off by default

The harness does not change product defaults (`README.md`). Scale.py’s local env sets `CONFLICT_DETECT_ON_INGEST=false` and `CONFLICT_DETECT_LLM=false`. Product docs in-tree (`README.md` of the repo, `CHANGELOG.md`) state ingest-time conflict detection is off by default; this write-up does not re-measure that.

### What was not tested

These are absent from `RESULTS.md` / `results.json` / the conflict_scan README. Do not treat them as covered:

- **LLM judging.** Leftover-pair judging was stubbed. Would-be calls are 0 at every tier. No remote adjudication calls were made (`RESULTS.md`).
- **Natural conflicts.** Gold pairs are seeded overlapping claims on a synthetic generator, not corpus-derived contradictions.
- **Postgres / NetworkX graph backend.** The scale run is native Neo4j Community 5.26.2 (PR #185: no Docker, default database `neo4j`). The in-memory self-test uses `MemoryConflictStore` + `ListGraph` inside `scale.py`. No Postgres graph-backend numbers appear in these files.

Live Neo4j tests recorded in `RESULTS.md`: pytest exit 0; 4 recorded results, all passed (`test_neo4j_alias_predicates_that_straddle_the_cap_stay_in_one_group`, `test_neo4j_name_normalization_matches_python`, `test_neo4j_pred_key_matches_normalize_predicate`, `test_neo4j_mixed_raw_types_stay_in_one_group_across_rotation`).

## How to re-run

```bash
PYTHONPATH=. .venv/bin/python -m benchmarks.conflict_scan --self-test-only
PYTHONPATH=. .venv/bin/python -m benchmarks.conflict_scan --tiers 1000,10000,50000,200000
```

Writes `RESULTS.md` and `results.json` next to this file (`README.md`). Needs Community Neo4j on `localhost:7687`, password `test-password`.
