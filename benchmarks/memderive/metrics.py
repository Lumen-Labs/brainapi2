from __future__ import annotations

from typing import Any, Iterable

from degraded import binary_strict_accuracy, row_is_degraded
from evals.metrics import mean, percentile, wilson_ci


def latency_summary(values: Iterable[float]) -> dict[str, float | None]:
    vals = [float(item) for item in values]
    return {
        "n": len(vals),
        "mean_ms": mean(vals),
        "p50_ms": percentile(vals, 50),
        "p95_ms": percentile(vals, 95),
    }


def token_summary(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    prompt = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    completion = sum(int(row.get("completion_tokens") or 0) for row in rows)
    total = sum(int(row.get("total_tokens") or 0) for row in rows)
    n = len(rows)
    return {
        "n": n,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "prompt_tokens_per_query": (prompt / n) if n else None,
        "completion_tokens_per_query": (completion / n) if n else None,
        "total_tokens_per_query": (total / n) if n else None,
    }


def usd_per_query(
    rows: list[dict[str, Any]],
    *,
    input_usd_per_1m: float | None,
    output_usd_per_1m: float | None,
) -> float | None:
    if input_usd_per_1m is None or output_usd_per_1m is None or not rows:
        return None
    prompt = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    completion = sum(int(row.get("completion_tokens") or 0) for row in rows)
    total_usd = (prompt / 1_000_000.0) * input_usd_per_1m + (
        completion / 1_000_000.0
    ) * output_usd_per_1m
    return total_usd / len(rows)


def rate_with_ci(successes: int, n: int) -> dict[str, float | int | None]:
    lo, hi = wilson_ci(successes, n)
    return {
        "n": n,
        "successes": successes,
        "rate": (successes / n) if n else None,
        "wilson_lo": lo,
        "wilson_hi": hi,
    }


def summarize_end_state(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ans = sum(1 for row in rows if row.get("ans_acc"))
    ansbl = sum(1 for row in rows if row.get("ansbl_acc"))
    wit = sum(1 for row in rows if row.get("wit_acc"))
    precs = [row["citation_precision"] for row in rows if row.get("citation_precision") is not None]
    recalls = [row["citation_recall"] for row in rows if row.get("citation_recall") is not None]
    f1s = [row["citation_f1"] for row in rows if row.get("citation_f1") is not None]
    return {
        "n": n,
        "ans_acc": rate_with_ci(ans, n),
        "ansbl_acc": rate_with_ci(ansbl, n),
        "wit_acc": rate_with_ci(wit, n),
        "citation_precision_mean": mean(precs),
        "citation_recall_mean": mean(recalls),
        "citation_f1_mean": mean(f1s),
        "strict_accuracy": binary_strict_accuracy(
            rows,
            is_degraded=row_is_degraded,
            is_correct=lambda row: bool(row.get("ans_acc")),
        ),
        "n_degraded": sum(1 for row in rows if row_is_degraded(row)),
        "latency": latency_summary(float(row.get("latency_ms") or 0.0) for row in rows),
        "tokens": token_summary(rows),
    }


def _checkpoint_correct(
    rows: list[dict[str, Any]], query_id: str, checkpoint_id: str
) -> bool | None:
    for row in rows:
        if row.get("query_id") == query_id and row.get("checkpoint_id") == checkpoint_id:
            return bool(row.get("ans_acc"))
    return None


def refresh_rates(
    transitions: list[dict[str, Any]],
    checkpoint_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    buckets = {
        "explicit": {"prev_ok": 0, "stayed_ok": 0},
        "implicit": {"prev_ok": 0, "stayed_ok": 0},
        "unchanged": {"prev_ok": 0, "stayed_ok": 0},
    }
    for trans in transitions:
        kind = "unchanged"
        if trans.get("changed"):
            kind = str(trans.get("kind") or "implicit")
            if kind not in {"explicit", "implicit"}:
                kind = "implicit"
        prev = _checkpoint_correct(
            checkpoint_rows, trans["query_id"], trans["from_checkpoint"]
        )
        nxt = _checkpoint_correct(
            checkpoint_rows, trans["query_id"], trans["to_checkpoint"]
        )
        if prev is None or nxt is None:
            continue
        if not prev:
            continue
        buckets[kind]["prev_ok"] += 1
        if nxt:
            buckets[kind]["stayed_ok"] += 1

    def _rate(name: str) -> dict[str, float | int | None]:
        bucket = buckets[name]
        return rate_with_ci(bucket["stayed_ok"], bucket["prev_ok"])

    return {
        "refresh_explicit": _rate("explicit"),
        "refresh_implicit": _rate("implicit"),
        "preservation": _rate("unchanged"),
    }
