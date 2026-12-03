from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_BENCH_ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from degraded import (
    DEFAULT_MAX_DEGRADED_RATE,
    degraded_stages,
    row_is_degraded,
    score_degraded_rows,
)

from evals.adapters.base import QueryResult, SystemAdapter
from evals.adapters.brainapi import (
    CONFLICT_ERROR_NOTES,
    CONFLICT_SKIP_NOTES,
    BrainAPIAdapter,
)
from evals.adapters.hybrid import HybridAdapter
from evals.adapters.rawlog import RawLogAdapter
from evals.arms import (
    ALL_ARMS,
    BRAINAPI,
    BRAINAPI_UNDATED,
    HYBRID_METADATA,
    HYBRID_UNDATED,
    RAWLOG,
    expand_systems,
    is_brainapi,
)
from evals.baseline.dates import strip_validity_corpus
from evals.baseline.dense import make_embedder
from evals.baseline.rerank import CrossEncoderReranker
from evals.baseline.tune import SMOKE_GRID, SOTA_TUNE_GRID, TUNE_GRID, tune_hybrid
from evals.config import PUBLIC_REPORTING_DEFAULT, Settings, embedding_dim_for
from evals.preflight import preflight_brainapi_model
from evals.datasets.loader import (
    docs_for_run,
    gold_pair_records_for_run,
    load_judge_labels,
    load_use_case,
    pairs_for_run,
)
from evals.judge import judge_answer
from evals.metrics import (
    cohens_kappa,
    conflict_prf,
    exact_match,
    is_abstention,
    latency_summary,
    pair_key,
    score_prediction,
    slice_label,
    token_cost_usd,
    wilson_ci,
)
from evals.prompts import ANSWER_SYSTEM, prompt_sha256

NATIVE_AS_OF_MODES = {
    "native_as_of",
    "native_as_of+range",
    "native_as_of+include_history",
    "native_as_of+include_history_available",
    "api_field",
    "api_schema",
}


def ensure_run_dir(settings: Settings, run_id: str | None = None) -> tuple[str, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rid = run_id or f"eval-{stamp}"
    run_dir = settings.runs_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    return rid, run_dir


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _degraded_from_result(result: QueryResult) -> list[str]:
    raw = result.raw or {}
    stages = degraded_stages(raw.get("degraded"))
    if stages:
        return stages
    context = raw.get("context")
    if isinstance(context, dict):
        return degraded_stages(context.get("degraded"))
    return []


def _record(
    use_case: str,
    system: str,
    question: dict[str, Any],
    result: QueryResult,
    score: dict[str, Any],
    *,
    settings: Settings | None = None,
    gold_index: dict[tuple[str, str], bool] | None = None,
) -> dict[str, Any]:
    degraded = _degraded_from_result(result)
    usd = token_cost_usd(
        result.prompt_tokens,
        result.completion_tokens,
        input_usd_per_1m=settings.llm_input_usd_per_1m if settings else None,
        output_usd_per_1m=settings.llm_output_usd_per_1m if settings else None,
    )
    return {
        "use_case": use_case,
        "system": system,
        "question_id": question.get("id"),
        "split": question.get("split"),
        "task": question.get("task"),
        "question": question.get("question"),
        "gold": question.get("gold"),
        "prediction": result.answer,
        "conflict_pairs": [list(pair) for pair in result.conflict_pairs],
        "notes": result.notes,
        "as_of_mode": (result.raw or {}).get("as_of_mode"),
        "conflict_mode": (result.raw or {}).get("conflict_mode"),
        "conflict_mapping": (result.raw or {}).get("conflict_mapping"),
        "retrieve_ms": result.retrieve_ms,
        "answer_ms": result.answer_ms,
        "e2e_ms": result.e2e_ms,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "llm_calls": result.llm_calls,
        "http_calls": result.http_calls,
        "usd": usd,
        "slice": slice_label(question, gold_index),
        "gold_method": question.get("gold_method"),
        "gold_pairs": list(question.get("gold_pairs") or []),
        **score,
        "degraded": degraded or None,
        "abstained": bool(
            score.get("unsupported") or is_abstention(result.answer)
        ),
    }


def _score_one(
    question: dict[str, Any],
    result: QueryResult,
    *,
    gold_pairs: list[tuple[str, str]] | None = None,
    settings: Settings | None = None,
    use_judge: bool = False,
) -> dict[str, Any]:
    as_of_mode = (result.raw or {}).get("as_of_mode")
    if as_of_mode == "unsupported" and (
        str(question.get("task") or "") == "changelog" or question.get("date_to")
    ):
        return {
            "unsupported": True,
            "exact_match": False,
            "must_include": False,
            "token_f1": None,
            "correct": None,
            "scoring": "as_of_unsupported",
            "reason": "BrainAPI changelog retrieval has no supported range or history mode",
        }
    if question.get("task") == "conflict_audit":
        notes = result.notes or []
        gold = question.get("gold_pairs")
        if gold is None and gold_pairs is not None:
            gold = gold_pairs
        gold_t = [pair_key(str(a), str(b)) for a, b in (gold or [])]
        pred_t = [pair_key(str(a), str(b)) for a, b in result.conflict_pairs]
        error_note = next((item for item in notes if item in CONFLICT_ERROR_NOTES), None)
        if error_note:
            reasons = {
                "conflict_scan_error": "BrainAPI conflict scan failed",
                "conflict_scan_task_failed": "BrainAPI conflict scan task did not complete",
                "conflict_list_error": "BrainAPI conflict list failed after scan",
            }
            return {
                "unsupported": False,
                "error": reasons.get(error_note, error_note),
                "exact_match": False,
                "must_include": False,
                "token_f1": None,
                "correct": False,
                "scoring": "conflict_scan_error",
                "non_pair_leaks": 0,
                "n_gold": len(gold_t),
                "n_predicted": 0,
                "reason": reasons.get(error_note, error_note),
            }
        mapping_unsupported = any(item in CONFLICT_SKIP_NOTES for item in notes)
        if mapping_unsupported:
            pending = (
                "conflict_capability_pending" in notes
                or "conflict_scan_unavailable" in notes
            )
            return {
                "unsupported": True,
                "exact_match": False,
                "must_include": False,
                "token_f1": None,
                "correct": None,
                "scoring": "conflict_pairs_unsupported",
                "non_pair_leaks": 0,
                "n_gold": len(gold_t),
                "n_predicted": 0,
                "reason": (
                    "BrainAPI conflict scan/list is not available on this deployment"
                    if "conflict_scan_unavailable" in notes
                    else (
                        "BrainAPI conflict pair producer is not available on this deployment"
                        if pending
                        else "BrainAPI conflict identifiers could not be mapped to statement/doc gold ids"
                    )
                ),
            }
        prf = conflict_prf(pred_t, gold_t)
        non_pairs = [pair_key(str(a), str(b)) for a, b in (question.get("non_pairs") or [])]
        leaked = [pair for pair in pred_t if pair in set(non_pairs)]
        if gold_t:
            found = set(pred_t)
            recall_q = sum(1 for pair in gold_t if pair in found) / len(gold_t)
            correct = recall_q >= 1.0 and len(leaked) == 0
            prf["question_recall"] = recall_q
        else:
            correct = len(leaked) == 0
        return {
            **prf,
            "exact_match": False,
            "must_include": False,
            "token_f1": prf["f1"],
            "correct": bool(correct),
            "scoring": "conflict_pairs",
            "non_pair_leaks": len(leaked),
        }
    scored = score_prediction(result.answer, question)
    if scored["correct"] is None or (
        use_judge and settings and str(question.get("scoring") or "") == "llm_judge"
    ):
        if use_judge and settings:
            judged = judge_answer(
                settings,
                str(question.get("question") or ""),
                str(question.get("gold") or ""),
                result.answer,
            )
            scored["correct"] = judged.correct
            scored["judge_reason"] = judged.reason
            scored["judge_model"] = judged.model
            scored["judge_tokens"] = judged.total_tokens
            scored["scoring"] = "llm_judge"
        else:
            scored["correct"] = bool(scored["must_include"] or scored["exact_match"])
    return scored


def _error_record(use_case: str, system: str, question: dict[str, Any], exc: Exception) -> dict[str, Any]:
    return {
        "use_case": use_case,
        "system": system,
        "question_id": question.get("id"),
        "split": question.get("split"),
        "task": question.get("task"),
        "question": question.get("question"),
        "gold": question.get("gold"),
        "error": str(exc),
        "correct": False,
    }


def _query_records(
    adapter: SystemAdapter,
    questions: list[dict[str, Any]],
    *,
    use_case: str,
    gold_pairs: list[tuple[str, str]],
    settings: Settings,
    use_judge: bool,
    gold_index: dict[tuple[str, str], bool] | None = None,
) -> list[dict[str, Any]]:
    pending: list[tuple[dict[str, Any], QueryResult | None, Exception | None]] = []
    for question in questions:
        try:
            pending.append((question, adapter.query(question), None))
        except Exception as exc:
            pending.append((question, None, exc))
    finalize = getattr(adapter, "finalize_conflict_mappings", None)
    if callable(finalize):
        finalize()
    records: list[dict[str, Any]] = []
    for question, result, exc in pending:
        if exc is not None or result is None:
            records.append(_error_record(use_case, adapter.name, question, exc or RuntimeError("query failed")))
            continue
        try:
            score = _score_one(
                question,
                result,
                gold_pairs=gold_pairs if question.get("task") == "conflict_audit" else None,
                settings=settings,
                use_judge=use_judge,
            )
            records.append(
                _record(
                    use_case,
                    adapter.name,
                    question,
                    result,
                    score,
                    settings=settings,
                    gold_index=gold_index,
                )
            )
        except Exception as score_exc:
            records.append(_error_record(use_case, adapter.name, question, score_exc))
    return records


def _aggregate(
    records: list[dict[str, Any]],
    *,
    include_degraded: bool = False,
    max_degraded_rate: float = DEFAULT_MAX_DEGRADED_RATE,
) -> dict[str, Any]:
    n = len(records)
    scored = [row for row in records if row.get("error") is None]
    n_unsupported = sum(1 for row in records if row.get("unsupported") and row.get("error") is None)
    n_errors = sum(1 for row in records if row.get("error"))
    n_degraded = sum(
        1
        for row in records
        if row_is_degraded(row) and row.get("error") is None and not row.get("unsupported")
    )
    excluded = n_unsupported + (0 if include_degraded else n_degraded)
    denom = n - excluded
    answered = [
        row
        for row in records
        if row.get("error") is None and not row.get("unsupported")
    ]
    degraded_stats = score_degraded_rows(
        answered,
        correct_key="correct",
        max_degraded_rate=max_degraded_rate,
    )
    strict_rows = [row for row in records if not row.get("unsupported")]
    strict_stats = score_degraded_rows(
        strict_rows,
        correct_key="correct",
        max_degraded_rate=max_degraded_rate,
    )

    def _counts_for_accuracy(row: dict[str, Any]) -> bool:
        if row.get("error") is not None or row.get("unsupported"):
            return False
        if not include_degraded and row_is_degraded(row):
            return False
        return True

    successes = sum(1 for row in records if row.get("correct") and _counts_for_accuracy(row))
    lo, hi = wilson_ci(successes, denom)
    f1_rows = [
        row
        for row in records
        if not row.get("unsupported") and (include_degraded or not row_is_degraded(row))
    ]
    n_abstained = sum(
        1
        for row in records
        if row.get("error") is None
        and (
            row.get("abstained")
            or row.get("unsupported")
            or is_abstention(str(row.get("prediction") or ""))
        )
    )
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in records)
    completion_tokens = sum(int(row.get("completion_tokens") or 0) for row in records)
    total_tokens = sum(int(row.get("total_tokens") or 0) for row in records)
    return {
        "n": n,
        "n_errors": n_errors,
        "n_unsupported": n_unsupported,
        "n_degraded": n_degraded,
        "n_abstained": n_abstained,
        "abstention_rate": (n_abstained / n) if n else None,
        "degraded_rate": degraded_stats["degraded_rate"],
        "max_degraded_rate": max_degraded_rate,
        "strict_accuracy": strict_stats["strict_accuracy"],
        "exceeded_max_degraded_rate": degraded_stats["exceeded_max_degraded_rate"],
        "include_degraded": include_degraded,
        "accuracy": (successes / denom) if denom else None,
        "wilson_lo": lo,
        "wilson_hi": hi,
        "mean_token_f1": (
            sum(float(row.get("token_f1") or 0.0) for row in f1_rows) / len(f1_rows)
            if f1_rows
            else None
        ),
        "latency": latency_summary(float(row["e2e_ms"]) for row in scored if row.get("e2e_ms") is not None),
        "retrieve_latency": latency_summary(
            float(row["retrieve_ms"]) for row in scored if row.get("retrieve_ms") is not None
        ),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "llm_calls": sum(int(row.get("llm_calls") or 0) for row in records),
        "http_calls": sum(int(row.get("http_calls") or 0) for row in records),
        "seed_count": n,
        "usd_total": (
            sum(float(row["usd"]) for row in records if row.get("usd") is not None)
            if any(row.get("usd") is not None for row in records)
            else None
        ),
        "usd_per_query": (
            (
                sum(float(row["usd"]) for row in records if row.get("usd") is not None)
                / n
            )
            if n and any(row.get("usd") is not None for row in records)
            else None
        ),
    }


def _conflict_headline_unsupported(records: list[dict[str, Any]]) -> bool:
    return any(
        row.get("unsupported")
        or row.get("scoring") == "conflict_pairs_unsupported"
        or any(item in CONFLICT_SKIP_NOTES for item in (row.get("notes") or []))
        for row in records
    )


def _conflict_headline_error(records: list[dict[str, Any]]) -> bool:
    return any(
        row.get("scoring") == "conflict_scan_error"
        or any(item in CONFLICT_ERROR_NOTES for item in (row.get("notes") or []))
        for row in records
    )


def _conflict_headline_reason(records: list[dict[str, Any]]) -> str:
    if any("conflict_scan_unavailable" in (row.get("notes") or []) for row in records):
        for row in records:
            reason = str(row.get("reason") or "").strip()
            if reason:
                return reason
        return "BrainAPI conflict scan/list is not available on this deployment"
    pending = any(
        "conflict_capability_pending" in (row.get("notes") or []) for row in records
    )
    mapping = any(
        "conflict_mapping_unsupported" in (row.get("notes") or []) for row in records
    )
    if pending and not mapping:
        for row in records:
            reason = str(row.get("reason") or "").strip()
            if reason:
                return reason
        return "BrainAPI conflict pair producer is not available on this deployment"
    return "BrainAPI conflict identifiers could not be mapped to statement/doc gold ids"


def _conflict_headline(records: list[dict[str, Any]], gold_pairs: list[tuple[str, str]]) -> dict[str, Any]:
    if _conflict_headline_error(records):
        reason = next(
            (
                str(row.get("error") or row.get("reason") or "").strip()
                for row in records
                if row.get("error") or row.get("reason")
            ),
            "BrainAPI conflict scan failed",
        )
        return {
            "unsupported": False,
            "error": reason or "BrainAPI conflict scan failed",
            "f1": None,
            "precision": None,
            "recall": None,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "n_predicted": 0,
            "n_gold": len(gold_pairs),
            "scoring": "conflict_scan_error",
        }
    if _conflict_headline_unsupported(records):
        return {
            "unsupported": True,
            "reason": _conflict_headline_reason(records),
            "f1": None,
            "precision": None,
            "recall": None,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "n_predicted": 0,
            "n_gold": len(gold_pairs),
        }
    pred: list[tuple[str, str]] = []
    for row in records:
        for pair in row.get("conflict_pairs") or []:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                pred.append(pair_key(str(pair[0]), str(pair[1])))
    unique = list(dict.fromkeys(pred))
    return conflict_prf(unique, [pair_key(a, b) for a, b in gold_pairs])


def judge_agreement(settings: Settings, datasets_dir: Path | None = None) -> dict[str, Any]:
    rows = load_judge_labels(datasets_dir)
    human = [bool(row.get("human_correct")) for row in rows]
    em = [
        exact_match(str(row.get("prediction") or ""), str(row.get("gold") or ""))
        or False
        for row in rows
    ]
    # Exact-match on these rows is a proxy when no LLM judge is invoked.
    kappa_em = cohens_kappa(human, em)
    payload: dict[str, Any] = {
        "n": len(rows),
        "human_positive": sum(human),
        "exact_match_kappa_vs_human": kappa_em,
        "note": (
            "Hand-labeled sample in datasets/judge_agreement.jsonl. "
            "Kappa vs exact-match is reported even without an LLM judge. "
            "Pass --judge to also score the LLM judge on this sample."
        ),
        "items": [
            {
                "id": row.get("id"),
                "human_correct": bool(row.get("human_correct")),
                "exact_match": em[idx],
            }
            for idx, row in enumerate(rows)
        ],
    }
    return payload


def _gold_index(gold_pair_records: list[dict[str, Any]]) -> dict[tuple[str, str], bool]:
    index: dict[tuple[str, str], bool] = {}
    for row in gold_pair_records:
        left = str(row.get("left") or "")
        right = str(row.get("right") or "")
        if left and right:
            index[pair_key(left, right)] = bool(row.get("seeded"))
    return index


def _slice_records(records: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    if label == "combined":
        return list(records)
    return [row for row in records if row.get("slice") == label]


def _conflict_slice_headlines(
    records: list[dict[str, Any]],
    gold_pair_records: list[dict[str, Any]],
) -> dict[str, Any]:
    buckets = {
        "seeded": [row for row in gold_pair_records if row.get("seeded")],
        "natural": [row for row in gold_pair_records if not row.get("seeded")],
        "combined": list(gold_pair_records),
    }
    out: dict[str, Any] = {}
    for label, rows in buckets.items():
        gold = [(str(row["left"]), str(row["right"])) for row in rows if row.get("left") and row.get("right")]
        out[label] = _conflict_headline(records, gold)
        out[label]["n_gold_pairs"] = len(gold)
    return out


def _question_slice_metrics(
    records: list[dict[str, Any]],
    *,
    max_degraded_rate: float,
) -> dict[str, Any]:
    labels = ("seeded", "natural", "mixed", "combined")
    return {
        label: _aggregate(
            _slice_records(records, label) if label != "combined" else records,
            max_degraded_rate=max_degraded_rate,
        )
        for label in labels
    }


def _run_system(
    adapter: SystemAdapter,
    *,
    name: str,
    questions: list[dict[str, Any]],
    gold_pairs: list[tuple[str, str]],
    gold_pair_records: list[dict[str, Any]],
    gold_index: dict[tuple[str, str], bool],
    settings: Settings,
    use_judge: bool,
    max_degraded_rate: float,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records = _query_records(
        adapter,
        questions,
        use_case=name,
        gold_pairs=gold_pairs,
        settings=settings,
        use_judge=use_judge,
        gold_index=gold_index,
    )
    headline = _aggregate(records, max_degraded_rate=max_degraded_rate)
    if gold_pairs or gold_pair_records:
        headline["conflict_pairs"] = _conflict_headline(records, gold_pairs)
        headline["conflict_slices"] = _conflict_slice_headlines(records, gold_pair_records)
        headline["question_slices"] = _question_slice_metrics(
            records, max_degraded_rate=max_degraded_rate
        )
    payload = {
        "capabilities": adapter.capabilities,
        "ingest": getattr(adapter, "ingest_stats", {}),
        "metrics": headline,
        "as_of_mode": (adapter.capabilities or {}).get("as_of_mode"),
    }
    if extra:
        payload.update(extra)
    return payload, records


def _build_hybrid(
    settings: Settings,
    docs: list[dict[str, Any]],
    dev_questions: list[dict[str, Any]],
    *,
    answerer: str,
    tune: bool,
    smoke: bool,
    validity_mode: str = "metadata",
) -> tuple[HybridAdapter, dict[str, Any]]:
    prepared = strip_validity_corpus(docs) if validity_mode == "undated" else list(docs)
    adapter = HybridAdapter(
        settings,
        answerer=answerer,
        smoke=smoke,
        validity_mode=validity_mode,
    )
    tune_info: dict[str, Any] = {"tuned": False, "config": dict(adapter.config)}
    if tune and dev_questions:
        if smoke:
            grid = SMOKE_GRID
        elif settings.baseline_profile == "sota":
            grid = SOTA_TUNE_GRID
        else:
            grid = TUNE_GRID
        if smoke:
            embedder = make_embedder("hash", dim=256)
            cross = None
        else:
            try:
                embedder = make_embedder(
                    settings.embedding_provider,
                    api_key=settings.embedding_api_key,
                    model=settings.embedding_model,
                    base_url=settings.embedding_base_url,
                    dim=embedding_dim_for(settings.embedding_model),
                    region=settings.aws_region,
                )
                cross = None
                if settings.reranker in {"cross-encoder", "ce", "cross_encoder"}:
                    cross = CrossEncoderReranker(settings.cross_encoder_model)
            except ImportError as exc:
                raise SystemExit(str(exc)) from exc
        result = tune_hybrid(
            prepared,
            dev_questions,
            grid=grid,
            embedder=embedder,
            cross_encoder=cross,
            extra_config={"apply_validity_filter": validity_mode == "metadata"},
        )
        adapter.config = dict(result["best_config"])
        adapter.config["apply_validity_filter"] = validity_mode == "metadata"
        if smoke:
            adapter.config["dense"] = "hash"
            adapter.config["reranker"] = "lexical"
            result["best_config"] = dict(adapter.config)
        adapter.index = result["index"].with_config(adapter.config)
        adapter.docs = list(prepared)
        adapter._conflict_cache = None
        adapter.ingest_stats = {
            "docs": len(prepared),
            "chunks": len(result["index"].chunks),
            "ingest_ms": result["index"].build_ms,
            "cost": dict(result["index"].cost),
            "config": dict(adapter.config),
            "validity_mode": validity_mode,
        }
        tune_info = {
            "tuned": True,
            "split": "dev",
            "best_config": result["best_config"],
            "best_dev_score": result["best_score"],
            "n_trials": result["n_trials"],
            "trials": result["trials"],
            "grid": result["grid"],
        }
        return adapter, tune_info
    adapter.ingest(prepared)
    return adapter, tune_info


def evaluate_use_case(
    name: str,
    settings: Settings,
    *,
    split: str,
    systems: list[str],
    answerer: str,
    tune: bool,
    smoke: bool,
    use_judge: bool,
    skip_enrichment: bool,
    include_brainapi: bool,
    max_degraded_rate: float = DEFAULT_MAX_DEGRADED_RATE,
) -> dict[str, Any]:
    bundle = load_use_case(name, settings.datasets_dir)
    questions = bundle["questions"].get(split) or []
    if not questions:
        raise SystemExit(f"No questions for {name} split={split}")
    smoke_run = smoke or split == "smoke"
    docs = docs_for_run(bundle["corpus"], smoke=smoke_run)
    gold_pairs = pairs_for_run(bundle["gold_pairs"], docs, smoke=smoke_run)
    gold_pair_records = gold_pair_records_for_run(
        bundle.get("gold_pair_rows") or [], docs, smoke=smoke_run
    )
    gold_index = _gold_index(gold_pair_records)
    systems = expand_systems(systems)
    system_runs: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    tune_questions = (
        bundle["questions"]["smoke"] if smoke_run else bundle["questions"]["dev"]
    )
    hybrid_tune: dict[str, Any] | None = None

    def _store(adapter: SystemAdapter, extra: dict[str, Any] | None = None) -> None:
        payload, records = _run_system(
            adapter,
            name=name,
            questions=questions,
            gold_pairs=gold_pairs,
            gold_pair_records=gold_pair_records,
            gold_index=gold_index,
            settings=settings,
            use_judge=use_judge,
            max_degraded_rate=max_degraded_rate,
            extra=extra,
        )
        system_runs[adapter.name] = payload
        all_records.extend(records)

    if HYBRID_METADATA in systems:
        hybrid, hybrid_tune = _build_hybrid(
            settings,
            docs,
            tune_questions,
            answerer=answerer,
            tune=tune,
            smoke=smoke_run,
            validity_mode="metadata",
        )
        _store(hybrid, {"tuning": hybrid_tune})
    if HYBRID_UNDATED in systems:
        hybrid_u, undated_tune = _build_hybrid(
            settings,
            docs,
            tune_questions,
            answerer=answerer,
            tune=tune,
            smoke=smoke_run,
            validity_mode="undated",
        )
        if hybrid_tune is None:
            hybrid_tune = undated_tune
        _store(hybrid_u, {"tuning": undated_tune})
    if RAWLOG in systems:
        raw = RawLogAdapter(settings, answerer=answerer)
        raw.ingest(docs)
        _store(raw)
    if include_brainapi and BRAINAPI in systems:
        adapter = BrainAPIAdapter(
            settings,
            brain_id=settings.brain_id_for(name),
            answerer=answerer,
            skip_enrichment=skip_enrichment,
        )
        ingest = adapter.ingest(docs)
        payload, records = _run_system(
            adapter,
            name=name,
            questions=questions,
            gold_pairs=gold_pairs,
            gold_pair_records=gold_pair_records,
            gold_index=gold_index,
            settings=settings,
            use_judge=use_judge,
            max_degraded_rate=max_degraded_rate,
        )
        payload["ingest"] = {
            "docs": ingest.get("docs"),
            "ingest_ms": ingest.get("ingest_ms"),
            "skip_enrichment": ingest.get("skip_enrichment"),
            "brain_id": ingest.get("brain_id"),
            "http_calls": ingest.get("http_calls"),
            "undated_corpus": ingest.get("undated_corpus"),
        }
        system_runs[adapter.name] = payload
        all_records.extend(records)
    if include_brainapi and BRAINAPI_UNDATED in systems:
        adapter_u = BrainAPIAdapter(
            settings,
            brain_id=settings.brain_id_for(f"{name}_undated"),
            answerer=answerer,
            skip_enrichment=skip_enrichment,
            undated=True,
        )
        ingest_u = adapter_u.ingest(docs)
        payload_u, records_u = _run_system(
            adapter_u,
            name=name,
            questions=questions,
            gold_pairs=gold_pairs,
            gold_pair_records=gold_pair_records,
            gold_index=gold_index,
            settings=settings,
            use_judge=use_judge,
            max_degraded_rate=max_degraded_rate,
        )
        payload_u["ingest"] = {
            "docs": ingest_u.get("docs"),
            "ingest_ms": ingest_u.get("ingest_ms"),
            "skip_enrichment": ingest_u.get("skip_enrichment"),
            "brain_id": ingest_u.get("brain_id"),
            "http_calls": ingest_u.get("http_calls"),
            "undated_corpus": ingest_u.get("undated_corpus"),
        }
        system_runs[adapter_u.name] = payload_u
        all_records.extend(records_u)

    comparison = compare_systems(
        system_runs,
        use_case=name,
        records=all_records,
    )
    pairwise: dict[str, Any] = {}
    names = list(system_runs)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            pairwise[f"{left}_vs_{right}"] = compare_systems(
                system_runs,
                use_case=name,
                records=all_records,
                left_name=left,
                right_name=right,
            )
    return {
        "use_case": name,
        "split": split,
        "n_docs": len(docs),
        "n_questions": len(questions),
        "public_reporting": PUBLIC_REPORTING_DEFAULT.get(name, True),
        "gold": {
            "n_pairs": len(gold_pairs),
            "n_seeded_pairs": sum(1 for row in gold_pair_records if row.get("seeded")),
            "n_natural_pairs": sum(1 for row in gold_pair_records if not row.get("seeded")),
        },
        "systems": system_runs,
        "comparison": comparison,
        "comparisons": pairwise,
        "records": all_records,
    }


def _system_key(system_runs: dict[str, Any], *names: str) -> str | None:
    for name in names:
        if name in system_runs:
            return name
    return None


REQUIRED_BRAINAPI_CAPS = {
    "versioned_rules": ("as_of",),
    "policy_conflicts": ("conflict_pairs",),
}


def _system_question_ids(records: list[dict[str, Any]], system: str) -> set[Any]:
    return {
        row.get("question_id")
        for row in records
        if row.get("system") == system
        and not row.get("unsupported")
        and not row_is_degraded(row)
    }


def compare_systems(
    system_runs: dict[str, Any],
    *,
    use_case: str | None = None,
    records: list[dict[str, Any]] | None = None,
    left_name: str | None = None,
    right_name: str | None = None,
) -> dict[str, Any]:
    left_key = left_name or _system_key(system_runs, HYBRID_METADATA, "hybrid_baseline")
    right_key = right_name or _system_key(system_runs, BRAINAPI)
    if not left_key or not right_key or left_key not in system_runs or right_key not in system_runs:
        return {
            "verdict": "incomplete",
            "reason": "Both systems must complete the same items before a win is claimed.",
        }
    caps = (system_runs.get(right_key) or {}).get("capabilities") or {}
    if is_brainapi(right_key) and not caps.get("conflict_error"):
        for cap in REQUIRED_BRAINAPI_CAPS.get(use_case or "", ()):
            if not caps.get(cap):
                return {
                    "verdict": "capability_pending",
                    "reason": (
                        f"BrainAPI {cap} is not available on this run; "
                        "not scored as a loss."
                    ),
                    "missing_capability": cap,
                }
    if is_brainapi(right_key) and use_case == "versioned_rules":
        mode = str(caps.get("as_of_mode") or "")
        if mode not in NATIVE_AS_OF_MODES:
            return {
                "verdict": "capability_pending",
                "reason": (
                    "BrainAPI native as-of is not available on this run; "
                    "include_history is not a date filter and is not scored as a win."
                ),
                "missing_capability": "as_of",
            }
        if records is not None and any(
            row.get("system") == right_key
            and (
                row.get("as_of_mode") == "unsupported"
                or row.get("scoring") == "as_of_unsupported"
            )
            for row in records
        ):
            return {
                "verdict": "capability_pending",
                "reason": (
                    "BrainAPI changelog retrieval had no supported range mode; "
                    "not scored as a win."
                ),
                "missing_capability": "as_of",
            }
    if records is not None:
        left_ids = _system_question_ids(records, left_key)
        right_ids = _system_question_ids(records, right_key)
        if left_ids != right_ids:
            return {
                "verdict": "incomplete",
                "reason": "Systems did not score the same question ids.",
                "hybrid_n": len(left_ids),
                "brainapi_n": len(right_ids),
            }
    h = system_runs[left_key]["metrics"]
    b = system_runs[right_key]["metrics"]
    h_n = (
        int(h.get("n") or 0)
        - int(h.get("n_unsupported") or 0)
        - int(h.get("n_degraded") or 0)
    )
    b_n = (
        int(b.get("n") or 0)
        - int(b.get("n_unsupported") or 0)
        - int(b.get("n_degraded") or 0)
    )
    if h_n != b_n:
        return {
            "verdict": "incomplete",
            "reason": "Systems did not score the same number of items.",
            "hybrid_n": h_n,
            "brainapi_n": b_n,
        }
    if h.get("accuracy") is None or b.get("accuracy") is None:
        return {"verdict": "undecided", "reason": "accuracy unavailable"}
    h_lo, h_hi = h.get("wilson_lo"), h.get("wilson_hi")
    b_lo, b_hi = b.get("wilson_lo"), b.get("wilson_hi")
    overlap = not (
        h_hi is not None
        and b_lo is not None
        and b_lo > h_hi
        or (b_hi is not None and h_lo is not None and h_lo > b_hi)
    )
    payload: dict[str, Any] = {
        "left": left_key,
        "right": right_key,
        "intervals_overlap": overlap,
        "hybrid_accuracy": h.get("accuracy"),
        "brainapi_accuracy": b.get("accuracy"),
        "left_accuracy": h.get("accuracy"),
        "right_accuracy": b.get("accuracy"),
        "left_ci95": [h_lo, h_hi],
        "right_ci95": [b_lo, b_hi],
    }
    if overlap:
        payload.update(
            {
                "verdict": "undecided",
                "reason": "Wilson 95% intervals overlap; no claim.",
                "win_claimed": False,
            }
        )
    else:
        winner = right_key if (b.get("accuracy") or 0) > (h.get("accuracy") or 0) else left_key
        payload.update(
            {
                "verdict": winner,
                "reason": "Wilson 95% intervals do not overlap on this split.",
                "win_claimed": True,
            }
        )
    if use_case == "policy_conflicts":
        payload["slices"] = {}
        for label in ("seeded", "natural", "combined"):
            l_s = ((h.get("conflict_slices") or {}).get(label) or {})
            r_s = ((b.get("conflict_slices") or {}).get(label) or {})
            l_f1 = l_s.get("f1")
            r_f1 = r_s.get("f1")
            payload["slices"][label] = {
                "left_f1": l_f1,
                "right_f1": r_f1,
                "left_n_gold": l_s.get("n_gold") or l_s.get("n_gold_pairs"),
                "right_n_gold": r_s.get("n_gold") or r_s.get("n_gold_pairs"),
            }
        payload["question_slices"] = {}
        for label in ("seeded", "natural", "combined"):
            l_q = ((h.get("question_slices") or {}).get(label) or {})
            r_q = ((b.get("question_slices") or {}).get(label) or {})
            l_lo, l_hi = l_q.get("wilson_lo"), l_q.get("wilson_hi")
            r_lo, r_hi = r_q.get("wilson_lo"), r_q.get("wilson_hi")
            overlap_s = not (
                l_hi is not None
                and r_lo is not None
                and r_lo > l_hi
                or (r_hi is not None and l_lo is not None and l_lo > r_hi)
            )
            l_acc = l_q.get("accuracy")
            r_acc = r_q.get("accuracy")
            payload["question_slices"][label] = {
                "left_accuracy": l_acc,
                "right_accuracy": r_acc,
                "intervals_overlap": overlap_s,
                "win_claimed": (
                    (not overlap_s)
                    and l_acc is not None
                    and r_acc is not None
                    and r_acc != l_acc
                ),
                "left_n": l_q.get("n", 0),
                "right_n": r_q.get("n", 0),
            }
    return payload


def evaluate(
    settings: Settings,
    *,
    use_cases: list[str],
    split: str,
    systems: list[str],
    run_id: str | None,
    answerer: str,
    tune: bool,
    smoke: bool,
    use_judge: bool,
    skip_enrichment: bool,
    max_degraded_rate: float = DEFAULT_MAX_DEGRADED_RATE,
) -> dict[str, Any]:
    systems = expand_systems(systems)
    include_brainapi = any(is_brainapi(name) for name in systems) and bool(
        settings.brainpat_token
    )
    smoke_run = smoke or split == "smoke"
    if include_brainapi and smoke_run:
        skip_enrichment = True
        llm_preflight: dict[str, Any] = {
            "ok": True,
            "mode": "smoke_skip_enrichment",
            "llm_model": settings.llm_model,
            "note": "CI smoke skips BrainAPI graph enrichment and does not call server LLMs.",
        }
    elif include_brainapi:
        if skip_enrichment:
            raise SystemExit(
                "skip-enrichment is CI-smoke only. Staging/real BrainAPI comparisons "
                "must run ingest enrichment (graph extraction) so the arm matches the product."
            )
        llm_preflight = preflight_brainapi_model(settings)
        skip_enrichment = False
    else:
        llm_preflight = {
            "ok": True,
            "mode": "brainapi_not_attempted",
            "llm_model": settings.llm_model,
        }
    rid, run_dir = ensure_run_dir(settings, run_id)
    rows = []
    all_records: list[dict[str, Any]] = []
    for name in use_cases:
        result = evaluate_use_case(
            name,
            settings,
            split=split,
            systems=systems,
            answerer=answerer,
            tune=tune,
            smoke=smoke,
            use_judge=use_judge,
            skip_enrichment=skip_enrichment,
            include_brainapi=include_brainapi,
            max_degraded_rate=max_degraded_rate,
        )
        rows.append({k: v for k, v in result.items() if k != "records"})
        all_records.extend(result["records"])
        write_jsonl(run_dir / f"{name}.jsonl", result["records"])

    agreement = judge_agreement(settings, settings.datasets_dir)
    if use_judge and settings.has_llm_credentials():
        human = []
        judged = []
        for item in load_judge_labels(settings.datasets_dir):
            verdict = judge_answer(
                settings,
                str(item.get("question") or ""),
                str(item.get("gold") or ""),
                str(item.get("prediction") or ""),
            )
            human.append(bool(item.get("human_correct")))
            judged.append(verdict.correct)
        agreement["llm_judge_kappa_vs_human"] = cohens_kappa(human, judged)

    payload = {
        "schema_version": settings.schema_version,
        "run_id": rid,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scale": settings.scale if not smoke else "local/small-scale",
        "split": split,
        "smoke": smoke,
        "seed": settings.seed,
        "preregistration": "evals/PREREGISTRATION.md",
        "public_reporting": dict(PUBLIC_REPORTING_DEFAULT),
        "answerer": answerer,
        "llm_model": settings.llm_model,
        "answer_model": settings.llm_model,
        "judge_model": settings.llm_model,
        "llm_provider": settings.llm_provider,
        "uses_bedrock": settings.uses_bedrock,
        "prompt_budget": dict(settings.prompt_budget),
        "rawlog": {
            "max_steps": settings.rawlog_max_steps,
            "max_sql_rows": settings.rawlog_max_sql_rows,
            "max_tool_chars": settings.rawlog_max_tool_chars,
        },
        "answer_prompt_sha256": prompt_sha256(ANSWER_SYSTEM),
        "env": settings.redacted_env(),
        "claim_policy": (
            "No claim that BrainAPI beats hybrid search unless the numbers show it "
            "on the same scored items with non-overlapping Wilson intervals. "
            "Capability-pending cells are not losses. policy_conflicts reports "
            "seeded, natural, and combined slices; never combined-only."
        ),
        "use_cases": rows,
        "judge_agreement": agreement,
        "brainapi_attempted": include_brainapi,
        "brainapi_skip_enrichment": skip_enrichment,
        "brainapi_llm_preflight": llm_preflight,
        "systems_requested": systems,
        "arms": list(ALL_ARMS),
        "baseline_tier": "smoke_hash" if smoke_run else "strong",
        "baseline_profile": "smoke_hash" if smoke_run else settings.baseline_profile,
        "embedding_model": (
            "hash" if smoke_run else settings.embedding_model
        ),
        "reranker_model": (
            "lexical" if smoke_run else settings.cross_encoder_model
        ),
    }
    write_jsonl(run_dir / "answers.jsonl", all_records)
    (run_dir / "report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload
