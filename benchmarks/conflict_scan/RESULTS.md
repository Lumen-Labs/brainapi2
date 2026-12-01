# Conflict-scan scale results

Measured on local Neo4j Community against graph persist + `detect_conflicts` (scan-only: ingest detection on, leftover-pair judging off). No remote adjudication calls were made.

- Commit: `1e9679ab33a65307533b26ae80dd3ab21ad9787f`
- Neo4j: Neo4j Kernel ['5.26.2']
- Indexes created by the harness: uuid + name RANGE on `:ENTITY`

## Per-tier table

| tier | rels | ingest-off p50/p95/p99 ms | ingest-on total p50/p95/p99 ms | scan p50 ms | truncated batches | would-be LLM calls/ingest p50 | full scan ms | truncated | scanned/total | overflow | P | R | F1 | errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 1315 | 61.0/91.1/122.6 | 68.5/205.0/224.2 | 50.3 | 0 | 0.000 | 1230 | False | 1315/1315 | 0 | 1.000 | 1.000 | 1.000 | 0 |
| 10000 | 10342 | 102.6/117.4/143.7 | 279.7/585.4/711.5 | 249.0 | 0 | 0.000 | 9967 | True | 10000/10342 | 0 | 1.000 | 1.000 | 1.000 | 0 |
| 50000 | 50342 | 284.5/353.5/359.5 | 1121.7/5093.0/5303.7 | 1043.1 | 0 | 0.000 | 22836 | True | 9219/50342 | 0 | 1.000 | 1.000 | 1.000 | 0 |
| 200000 | 200342 | 893.5/992.6/1025.5 | 4374.1/54356.1/54647.7 | 4149.2 | 0 | 0.000 | 76933 | True | 9676/200342 | 0 | 1.000 | 1.000 | 1.000 | 0 |

## Ingest-on scan size, cap-500, and memory

| tier | ingest-on scanned p50/max | ingest-on overflow max | cap-500 truncated | cap-500 scanned/total | cap-500 overflow | python rss MB | neo4j rss MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 5.0/32 | 0 | True | 510/1315 | 10 | 78 | 1532 |
| 10000 | 5.0/233 | 0 | True | 272/10342 | 0 | 160 | 1593 |
| 50000 | 5.0/1052 | 0 | True | 618/50342 | 118 | 177 | 1654 |
| 200000 | 5.0/3731 | 0 | True | 840/200342 | 340 | 268 | 2009 |

## Worst query

- Tier: 200000
- Kind: full_page_profile
- Time: 1223.323640999979 ms
- Total db hits: 4667793
- Worst operator: `Projection@neo4j` dbHits=4066567

```
MATCH (n)-[r]->(m)
WITH n, r, m, reduce(s = reduce(t = reduce(s = '', i IN range(0, size(toUpper(coalesce(type(r), ''))) - 1) | s + CASE WHEN substring(toUpper(coalesce(type(r), '')), i, 1) =~ '[A-Z0-9]' THEN substring(toUpper(coalesce(type(r), '')), i, 1) ELSE '_' END), i IN range(0, size(toUpper(coalesce(type(r), '')))) | replace(t, '__', '_')), j IN range(0, size(toUpper(coalesce(type(r), '')))) | CASE WHEN s STARTS WITH '_' THEN substring(s, 1) WHEN s ENDS WITH '_' THEN substring(s, 0, size(s) - 1) ELSE s END) AS pred_key
RETURN n['uuid'] AS n_uuid, type(r) AS rel_type, pred_key
ORDER BY n['uuid'], pred_key, r['uuid'], elementId(r)
SKIP 0 LIMIT 200
```

Plan (operators, db hits):

```
ProduceResults@neo4j dbHits=0 rows=200 totalDbHits=4667793 n_uuid, rel_type, pred_key
  Projection@neo4j dbHits=200 rows=200 totalDbHits=4667793 type(r) AS rel_type
    Skip@neo4j dbHits=0 rows=200 totalDbHits=4667593 0
      PartialTop@neo4j dbHits=0 rows=200 totalDbHits=4667593 n_uuid ASC, pred_key ASC, `r.uuid` ASC, `elementId(r)` ASC LIMIT 200 + 0
        Projection@neo4j dbHits=0 rows=201 totalDbHits=4667593 cache[r.uuid] AS `r.uuid`, elementId(r) AS `elementId(r)`
          Projection@neo4j dbHits=0 rows=201 totalDbHits=4667593 cache[n.uuid] AS n_uuid
            Sort@neo4j dbHits=0 rows=201 totalDbHits=4667593 `n.uuid` ASC, pred_key ASC, `r.uuid` ASC
              Projection@neo4j dbHits=400684 rows=200342 totalDbHits=4667593 cache[n.uuid] AS `n.uuid`, cache[r.uuid] AS `r.uuid`
                Projection@neo4j dbHits=4066567 rows=200342 totalDbHits=4266909 reduce(s = reduce(t = reduce(s = $autostring_13, i IN range($autoint_14, size(toUpper(coalesce(type(r), $autostring_15))) - $autoint_16) | s + CASE
  WHEN substring(toUpper(coalesc
                  DirectedAllRelationshipsScan@neo4j dbHits=200342 rows=200342 totalDbHits=200342 (n)-[r]->(m)
```

## Cypher name/predicate normalization

At 1000 relationships, a 200-row full scan page took 40.265904000023056 ms with 30774 db hits; the name-match page took 61.96321900000612 ms with 31191 db hits. At 10000 relationships, a 200-row full scan page took 97.67810799996823 ms with 245760 db hits; the name-match page took 119.74032000000534 ms with 124701 db hits. At 50000 relationships, a 200-row full scan page took 305.3516859999945 ms with 1179829 db hits; the name-match page took 263.7554010000258 ms with 584215 db hits. At 200000 relationships, a 200-row full scan page took 1223.323640999979 ms with 4667793 db hits; the name-match page took 1014.9596350001957 ms with 2333655 db hits. Both queries compute `pred_key` with nested Cypher `reduce` over each relationship type (uppercase, map non-[A-Z0-9] to `_`, collapse, strip) and then `ORDER BY` that expression. Name matching adds a second per-row `reduce` over `n.name` (lowercase, map whitespace, collapse, trim). Those expressions are not index-backed, so cost grows with relationship count times name/type length rather than with the SKIP/LIMIT page size.

## Cap coverage vs subject UUID order

Seeded gold facts use early company UUIDs, so a truncated 10k-cap full scan can still report recall 1.0. A `zz-late-*` FOUNDED_IN pair inserted after the 200k load was missed by the capped full scan (hit=False, scanned=9676/200344, 74732.8 ms) and found by a scoped ingest scan (hit=True, scanned=2, 4033.1 ms).

## Recommended limits / indexes

- Keep the default `CONFLICT_DETECT_MAX_RELATIONSHIPS=10000` for on-demand full scans. A single pass only sees the first ~10k groups in `(subject_uuid, pred_key)` order; conflicts on later subjects are missed until a cursor continuation or a scoped ingest scan.
- Create a RANGE index on `n.uuid` (all labels that participate in conflict scans). Product persist already `MATCH`es by uuid; without an index, ingest and scoped scans degrade.
- Do not rely on a RANGE index on `n.name` for conflict name matching: the Cypher `reduce` rewrites the value before comparison, so the planner cannot use the index.
- Store a `name_key` / `pred_key` property at write time (Python `normalize_value` / `normalize_predicate`) and index those, instead of normalizing in Cypher on every scan.
- Ingest-time detection (`CONFLICT_DETECT_ON_INGEST`) should stay scoped to the batch's fact/subject uuids. Passing near-duplicate `subject_names` into the Cypher `reduce` matcher is a full relationship scan; at 200k relationships that path was p95 ~54s per ingest.
- Event-hub filler (`HAS_TAG` on a popular EVENT) can push a capped scan past the requested limit via the spine-keep path; treat `truncated=true` plus `scanned_relationships > cap` as expected, not a hard bound.
- Leave leftover-pair judging off unless a batch actually produces leftover pairs; would-be calls are `ceil(min(pairs, 20) / 10)` per scan.
- At the largest tier (200000), default-cap scan loaded 9676 of 200342 relationships in 76933.27509200003 ms (truncated=True). Do not run uncapped scans on graphs that size.
- Safe ingest-on name-match ceiling is below 50k relationships unless `name_key` is stored: scan p50 was 1043.1047949999765 ms at 50k and p95 54198.235035200065 ms at the largest tier.

## Live Neo4j tests

- pytest exit 0; 4 recorded results
- `test_neo4j_alias_predicates_that_straddle_the_cap_stay_in_one_group`: passed
- `test_neo4j_name_normalization_matches_python`: passed
- `test_neo4j_pred_key_matches_normalize_predicate`: passed
- `test_neo4j_mixed_raw_types_stay_in_one_group_across_rotation`: passed

## Bugs

None confirmed beyond the scaling behavior documented above.

