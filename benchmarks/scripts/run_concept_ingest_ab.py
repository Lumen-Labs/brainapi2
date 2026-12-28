#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))
sys.path.insert(0, str(ROOT))

from src.core.saving.concept_ab import (
    classify_event_hub,
    evaluate_v1_ingest_gate,
    evr_full_pct,
    tokens_per_1k_source_chars,
)

BASELINE_PATH = BENCHMARKS / "runs" / "ingest-cost-baseline.json"
OUTPUT_PATH = BENCHMARKS / "runs" / "concept-ingest-ab.json"

PROTOCOL = {
    "sample_id": "conv-26",
    "limit_sessions": 5,
    "source_tokenizer_id": "tiktoken/cl100k_base",
    "fresh_brains_only": True,
    "do_not_mutate_published": [
        "locomoconv26",
        "kimilocf9a",
        "kimilocf9c",
        "published LoCoMo/BEAM brains",
    ],
    "architect": "batch+scratchpad",
    "v1_merge": False,
    "primary_gate": "concept-no-merge median LLM tokens per 1k source chars vs atomic and lightweight",
    "retrieval_gate": "passage EvR must not drop vs atomic; McNemar only; non-significant is not equivalence",
    "identifier_contract": (
        "Amounts, emails, IDs, SKUs, and other identifiers are EVENT/ENTITY properties. "
        "Identifier-only queries must hit via passages/BM25, not graph node names."
    ),
}

FRESH_BRAINS = {
    "atomic": "cab23a",
    "concept": "cab23c",
    "lightweight": "cab23l",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def transcribe_atomic_baseline() -> dict[str, Any]:
    payload = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    arms = {arm["id"]: arm for arm in payload.get("arms") or []}
    atomic = arms.get("cp3-batch-scratchpad") or {}
    total_tokens = atomic.get("total_ingest_llm_tokens")
    source_tokens = atomic.get("source_tokens") or payload.get("source_tokens_total")
    graph = atomic.get("graph") or {}
    return {
        "id": "atomic",
        "status": "transcribed",
        "source": str(BASELINE_PATH.relative_to(ROOT)),
        "run_id": atomic.get("run_id"),
        "brain_id": atomic.get("brain_id"),
        "n_units": atomic.get("n_units"),
        "total_ingest_llm_tokens": total_tokens,
        "source_tokens": source_tokens,
        "llm_source_multiplier": atomic.get("llm_source_multiplier"),
        "escalate_rate": atomic.get("escalate_rate"),
        "event_hubs": graph.get("events"),
        "nodes": graph.get("nodes"),
        "rels": graph.get("rels"),
        "type_named": graph.get("type_named"),
        "median_tokens_per_1k_chars": None,
        "note": (
            "Atomic arm transcribed from CP3 batch+scratchpad. "
            "Source-char denominator is measured on live three-arm ingest; "
            "this row keeps the pinned 4,114 source-token ledger."
        ),
        "env": atomic.get("env"),
        "graph": graph,
    }


def event_hubs_from_summary(summary: dict[str, Any] | None) -> int | None:
    labels = (summary or {}).get("entity_labels") or []
    for row in labels:
        if str(row.get("label") or "").upper() == "EVENT":
            return int(row.get("count") or 0)
    return None


def summarize_ingest_jsonl(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    units = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            units.append(json.loads(line))
    tokens = [
        int(row["total_llm_tokens"])
        for row in units
        if row.get("total_llm_tokens") is not None
    ]
    source_chars = []
    events = 0
    type_named = 0
    histogram: dict[str, int] = {}
    escalations = []
    scout_sizes: list[int] = []
    for row in units:
        cost = row.get("cost") or {}
        if cost.get("source_chars"):
            source_chars.append(int(cost["source_chars"]))
        if cost.get("escalate_rate") is not None:
            escalations.append(float(cost["escalate_rate"]))
        kinds = cost.get("node_kind_histogram") or {}
        for key, value in kinds.items():
            histogram[key] = histogram.get(key, 0) + int(value or 0)
        type_named += int(cost.get("type_named_dropped") or 0)
        events += int(kinds.get("event") or 0)
        for size in cost.get("scout_list_sizes") or []:
            scout_sizes.append(int(size))
    total_tokens = sum(tokens) if tokens else None
    total_chars = sum(source_chars) if source_chars else None
    return {
        "status": "measured",
        "path": str(path),
        "brain_id": units[0].get("brain_id") if units else None,
        "n_units": len(units),
        "total_ingest_llm_tokens": total_tokens,
        "median_unit_llm_tokens": statistics.median(tokens) if tokens else None,
        "source_chars": total_chars,
        "median_tokens_per_1k_chars": tokens_per_1k_source_chars(
            total_tokens, total_chars
        ),
        "escalate_rate": statistics.mean(escalations) if escalations else None,
        "event_hubs": events or None,
        "type_named": type_named,
        "node_kind_histogram": histogram,
        "scout_list_sizes": scout_sizes,
        "scout_list_size_median": (
            statistics.median(scout_sizes) if scout_sizes else None
        ),
    }


def measure_retrieval_evr(
    client,
    brain_id: str,
    sample: dict[str, Any],
    ingested_sessions: set[str],
    *,
    workers: int = 4,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    from locomo.evaluate import extract_context_channels
    from locomo.metrics import evidence_coverage, evidence_session_ids
    from locomo.slices import SLICE_SPECIFIC, retrieval_slice, slice_summary

    jobs = []
    for qa in sample.get("qa") or []:
        needed = evidence_session_ids(qa.get("evidence"))
        if not needed or not needed <= ingested_sessions:
            continue
        jobs.append(qa)

    def _one(qa: dict[str, Any]) -> dict[str, Any]:
        retrieved = client.retrieve_context(
            str(qa.get("question") or ""),
            brain_id,
            historical_limit=0,
            max_passages=8,
            max_facts=40,
            apply_fact_filter=False,
            use_ppr=True,
        )
        channels = extract_context_channels(retrieved.data or {})
        return {
            "question": qa.get("question"),
            "gold": qa.get("answer"),
            "category": qa.get("category"),
            "evidence": qa.get("evidence"),
            "graph_context": channels.get("graph_context") or "",
            "triples": channels.get("triples") or [],
            "paths": channels.get("paths") or [],
            "source_passages": channels.get("source_passages") or [],
            "historical_context": [],
            "retrieved_session_ids_graph": channels.get("retrieved_session_ids_graph")
            or [],
            "retrieved_session_ids_passages": channels.get(
                "retrieved_session_ids_passages"
            )
            or [],
        }

    rows: list[dict[str, Any]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            rows = list(pool.map(_one, jobs))
    passage_pct, n, full = evr_full_pct(
        [evidence_coverage(row, "passages") for row in rows]
    )
    graph_pct, gn, gfull = evr_full_pct(
        [evidence_coverage(row, "graph") for row in rows]
    )
    slices = slice_summary(rows)
    specific_rows = [row for row in rows if retrieval_slice(row) == SLICE_SPECIFIC]
    specific_graph_pct, sn, sfull = evr_full_pct(
        [evidence_coverage(row, "graph") for row in specific_rows]
    )
    specific = (slices.get("by_slice") or {}).get(SLICE_SPECIFIC) or {}
    return {
        "n": n,
        "full": full,
        "passage_evr_full": passage_pct,
        "graph_n": gn,
        "graph_full": gfull,
        "graph_evr_full": graph_pct,
        "specific_non_local": {
            "n": sn,
            "graph_evr_full": specific_graph_pct,
            "graph_full": sfull,
            "graph_only_rate": specific.get("graph_only_rate"),
            "needle_graph_only_rate": specific.get("needle_graph_only_rate"),
            "passage_only_rate": specific.get("passage_only_rate"),
            "needle_passage_only_rate": specific.get("needle_passage_only_rate"),
            "session_attribution": specific.get("session_attribution"),
            "needle_attribution": specific.get("needle_attribution"),
        },
        "slice_summary": slices,
        "rows": rows,
    }


def measure_passage_evr(
    client,
    brain_id: str,
    sample: dict[str, Any],
    ingested_sessions: set[str],
) -> dict[str, Any]:
    measured = measure_retrieval_evr(
        client, brain_id, sample, ingested_sessions, workers=1
    )
    measured.pop("rows", None)
    return measured


def inspect_event_hubs(brain_id: str) -> dict[str, Any]:
    from src.lib.neo4j.client import Neo4jClient

    client = Neo4jClient()
    shared = client._shared_database()
    brain_filter = "AND e.brain_id = $brain_id" if shared else ""
    query = f"""
    MATCH (e:EVENT)
    WHERE true {brain_filter}
    OPTIONAL MATCH (actor)-[made:MADE|INITIATED|PERFORMED|EXPERIENCED|COVERED]->(e)
    OPTIONAL MATCH (e)-[tgt:TARGETED|AFFECTED|RESULTED|RESULTED_IN]->()
    OPTIONAL MATCH (e)-[occ:OCCURRED_WITHIN]->()
    WITH e,
      count(made) > 0 AS has_made,
      count(tgt) > 0 AS has_target,
      count(occ) > 0 AS has_context,
      coalesce(e.name, '') AS name,
      coalesce(e.description, '') AS description
    RETURN name, description, has_made, has_target, has_context
    """
    parameters: dict[str, str] = {}
    if shared:
        parameters["brain_id"] = brain_id
    result = client.driver.execute_query(
        query, parameters_=parameters, database_=brain_id
    )
    kinds = {"triangle": 0, "properties_stuffed": 0, "incomplete": 0}
    samples: dict[str, list[str]] = {
        "triangle": [],
        "properties_stuffed": [],
        "incomplete": [],
    }
    for record in result.records:
        kind = classify_event_hub(
            has_made=bool(record.get("has_made")),
            has_target=bool(record.get("has_target")),
            has_context=bool(record.get("has_context")),
            description=record.get("description"),
        )
        kinds[kind] += 1
        names = samples[kind]
        if len(names) < 5:
            names.append(str(record.get("name") or ""))
    events = sum(kinds.values())
    return {
        "events": events,
        "triangle_hubs": kinds["triangle"],
        "properties_stuffed": kinds["properties_stuffed"],
        "incomplete": kinds["incomplete"],
        "triangle_rate": round(kinds["triangle"] / events, 3) if events else None,
        "samples": samples,
    }


def existing_live_dirs() -> dict[str, Path]:
    dirs: dict[str, Path] = {}
    for arm_id in FRESH_BRAINS:
        path = BENCHMARKS / "runs" / f"concept-ab-{arm_id}"
        if (path / "ingest.jsonl").exists():
            dirs[arm_id] = path
    return dirs


def extras_from_disk(live_dirs: dict[str, Path]) -> dict[str, Any]:
    extras: dict[str, Any] = {}
    for arm_id, run_dir in live_dirs.items():
        path = run_dir / "graph-summary.json"
        if path.exists():
            extras[arm_id] = json.loads(path.read_text(encoding="utf-8"))
    return extras


def load_existing_passage_evr(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "graph-summary.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    kept: dict[str, Any] = {}
    for key in (
        "passage_evr_full",
        "n",
        "full",
        "graph_evr_full",
        "graph_n",
        "graph_full",
        "specific_non_local",
        "hub_shape",
        "slice_summary",
    ):
        if payload.get(key) is not None:
            kept[key] = payload[key]
    return kept


def refresh_graph_summaries(live_dirs: dict[str, Path]) -> dict[str, Any]:
    from src.lib.neo4j.client import Neo4jClient

    graph = Neo4jClient()
    extras: dict[str, Any] = {}
    for arm_id, brain_id in FRESH_BRAINS.items():
        run_dir = live_dirs.get(arm_id)
        if not run_dir:
            continue
        summary = graph.get_graph_summary(brain_id).model_dump()
        row = {
            "brain_id": brain_id,
            "graph_summary": summary,
            "event_hubs_labels": event_hubs_from_summary(summary),
            **load_existing_passage_evr(run_dir),
        }
        extras[arm_id] = row
        (run_dir / "graph-summary.json").write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8"
        )
    return extras


def pending_arm(arm_id: str, brain_id: str, **extra: Any) -> dict[str, Any]:
    row = {
        "id": arm_id,
        "status": "pending_live_ingest",
        "brain_id": brain_id,
        "median_tokens_per_1k_chars": None,
        "escalate_rate": None,
        "event_hubs": None,
        "type_named": None,
    }
    row.update(extra)
    return row


def build_report(live_dirs: dict[str, Path] | None = None) -> dict[str, Any]:
    atomic = transcribe_atomic_baseline()
    concept = pending_arm(
        "concept-no-merge",
        FRESH_BRAINS["concept"],
        ingest_node_policy="concept",
        ingest_pipeline_mode="accurate",
        v1_merge=False,
    )
    lightweight = pending_arm(
        "lightweight",
        FRESH_BRAINS["lightweight"],
        ingest_node_policy="atomic",
        ingest_pipeline_mode="lightweight",
    )
    extras = (live_dirs or {}).get("_extras") if live_dirs else None
    if isinstance(extras, dict) and "_extras" in (live_dirs or {}):
        live_dirs = {k: v for k, v in live_dirs.items() if k != "_extras"}

    def _merge_arm(row: dict[str, Any], arm_key: str, arm_id: str) -> dict[str, Any]:
        if not live_dirs or not live_dirs.get(arm_key):
            return row
        measured = summarize_ingest_jsonl(live_dirs[arm_key] / "ingest.jsonl")
        extra = (extras or {}).get(arm_key) or {}
        event_hubs = extra.get("event_hubs_labels")
        if event_hubs is None:
            event_hubs = measured.get("event_hubs")
        summary = extra.get("graph_summary") or {}
        labels = {
            str(item.get("label")): int(item.get("count") or 0)
            for item in (summary.get("entity_labels") or [])
        }
        return {
            **row,
            **measured,
            "id": arm_id,
            "brain_id": extra.get("brain_id")
            or measured.get("brain_id")
            or FRESH_BRAINS.get(arm_key)
            or row.get("brain_id"),
            "event_hubs": event_hubs,
            "passage_evr_full": extra.get("passage_evr_full"),
            "passage_evr_n": extra.get("n"),
            "graph_evr_full": extra.get("graph_evr_full"),
            "specific_non_local": extra.get("specific_non_local"),
            "hub_shape": extra.get("hub_shape"),
            "graph_summary": summary,
            "graph_health": {
                "nodes": summary.get("nodes"),
                "relationships": summary.get("relationships"),
                "EVENT": labels.get("EVENT", 0),
                "CONCEPT": labels.get("CONCEPT", 0),
                "ENTITY": labels.get("ENTITY", 0),
                "PERSON": labels.get("PERSON", 0),
            },
        }

    if live_dirs:
        atomic = _merge_arm(atomic, "atomic", "atomic")
        concept = _merge_arm(concept, "concept", "concept-no-merge")
        lightweight = _merge_arm(lightweight, "lightweight", "lightweight")
    gate = evaluate_v1_ingest_gate(
        {
            "atomic": atomic,
            "concept": concept,
            "lightweight": lightweight,
        }
    )
    return {
        "recorded_at": _utc_now(),
        "protocol": PROTOCOL,
        "t0_instrumentation": {
            "ledger_fields": [
                "total_llm_tokens",
                "tokens_per_1k_source_chars",
                "escalate_rate",
                "scout_list_sizes",
                "node_kind_histogram",
                "type_named_dropped",
            ],
            "atomic_transcribed": True,
            "lightweight_live": live_dirs is not None and "lightweight" in (live_dirs or {}),
            "concept_live": live_dirs is not None and "concept" in (live_dirs or {}),
        },
        "arms": [atomic, concept, lightweight],
        "gate": gate,
        "go_nogo": (
            "GO for v2 merge"
            if gate.get("start_merge")
            else (
                "GO for concept-no-merge; NO-GO for v2 merge"
                if gate.get("pass")
                else (
                    "NO-GO: concept graph EvR dropped vs atomic; do not flip default or start merge."
                    if gate.get("graph_evr_ok") is False
                    else (
                        "NO-GO for v2 merge and default flip: lightweight is cheaper and still has EVENT hubs; re-evaluate before merge."
                        if gate.get("reevaluate_before_merge")
                        else "NO-GO for v2 merge until concept-no-merge beats atomic on the cost ledger "
                        "with EVENT hubs present (and lightweight is not a cheaper event-hub winner)."
                    )
                )
            )
        ),
    }


def run_live(args: argparse.Namespace) -> dict[str, Path]:
    from locomo.config import Settings
    from locomo.dataset import get_sample, load_dataset, resolve_samples
    from locomo.ingest import ensure_run_dir, ingest_samples, write_manifest
    from locomo.client import BrainAPIClient

    settings = Settings.load()
    samples = resolve_samples(settings, [args.sample])
    sample = get_sample(load_dataset(settings.dataset_path), args.sample)
    ingested = {f"session_{i}" for i in range(1, int(args.limit_sessions) + 1)}
    live_dirs: dict[str, Path] = {}
    extras: dict[str, dict[str, Any]] = {}
    specs = [
        ("atomic", FRESH_BRAINS["atomic"], "atomic", None),
        ("concept", FRESH_BRAINS["concept"], "concept", None),
        ("lightweight", FRESH_BRAINS["lightweight"], "atomic", "lightweight"),
    ]
    with BrainAPIClient(settings, timeout=180.0) as client:
        for arm_id, brain_id, node_policy, pipeline_mode in specs:
            try:
                created = client.create_brain(
                    brain_id,
                    ingest_node_policy=node_policy,
                    ingest_pipeline_mode=pipeline_mode,
                )
                created_payload = created.data or {}
            except Exception as exc:
                created_payload = {"error": str(exc), "brain_id": brain_id}
            run_id, run_dir = ensure_run_dir(settings, f"concept-ab-{arm_id}")
            write_manifest(
                run_dir,
                {
                    "arm": arm_id,
                    "brain_id": brain_id,
                    "ingest_node_policy": node_policy,
                    "ingest_pipeline_mode": pipeline_mode,
                    "sample": args.sample,
                    "limit_sessions": args.limit_sessions,
                    "create_brain": created_payload,
                },
            )
            ingest_samples(
                settings,
                samples,
                run_dir=run_dir,
                granularity="session",
                concurrency=1,
                limit_sessions=args.limit_sessions,
                resume=True,
                brain_override=brain_id,
            )
            summary = (client.get_graph_summary(brain_id).data or {})
            evr = measure_passage_evr(client, brain_id, sample, ingested)
            extras[arm_id] = {
                "graph_summary": summary,
                "event_hubs_labels": event_hubs_from_summary(summary),
                **evr,
            }
            (run_dir / "graph-summary.json").write_text(
                json.dumps(extras[arm_id], indent=2) + "\n", encoding="utf-8"
            )
            live_dirs[arm_id] = run_dir
    live_dirs["_extras"] = extras  # type: ignore[assignment]
    return live_dirs


def measure_graph_evr_on_existing(
    live_dirs: dict[str, Path], args: argparse.Namespace
) -> dict[str, Any]:
    from locomo.client import BrainAPIClient
    from locomo.config import Settings
    from locomo.dataset import get_sample, load_dataset

    extras = extras_from_disk(live_dirs)
    summaries = refresh_graph_summaries(live_dirs)
    settings = Settings.load()
    sample = get_sample(load_dataset(settings.dataset_path), args.sample)
    ingested = {f"session_{i}" for i in range(1, int(args.limit_sessions) + 1)}
    with BrainAPIClient(settings, timeout=180.0) as client:
        for arm_id, brain_id in FRESH_BRAINS.items():
            run_dir = live_dirs.get(arm_id)
            if not run_dir:
                continue
            print(f"graph-evr arm={arm_id} brain={brain_id}", flush=True)
            measured = measure_retrieval_evr(
                client, brain_id, sample, ingested, workers=4
            )
            rows = measured.pop("rows", [])
            (run_dir / "retrieval-evr.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            row = {
                **(extras.get(arm_id) or {}),
                **(summaries.get(arm_id) or {}),
                "brain_id": brain_id,
                **measured,
                "hub_shape": inspect_event_hubs(brain_id),
            }
            extras[arm_id] = row
            (run_dir / "graph-summary.json").write_text(
                json.dumps(row, indent=2) + "\n", encoding="utf-8"
            )
    return extras


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Three-arm concept ingest A/B (atomic vs concept-no-merge vs lightweight)."
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--refresh-summaries", action="store_true")
    parser.add_argument("--graph-evr", action="store_true")
    parser.add_argument("--sample", default="conv-26")
    parser.add_argument("--limit-sessions", type=int, default=5)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    live_dirs = None
    if args.live:
        live_dirs = run_live(args)
    else:
        existing = existing_live_dirs()
        if existing:
            if args.graph_evr:
                extras = measure_graph_evr_on_existing(existing, args)
            elif args.refresh_summaries:
                extras = refresh_graph_summaries(existing)
            else:
                extras = extras_from_disk(existing)
            existing["_extras"] = extras  # type: ignore[assignment]
            live_dirs = existing
    report = build_report(live_dirs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "gate": report["gate"], "go_nogo": report["go_nogo"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
