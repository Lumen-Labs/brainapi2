from __future__ import annotations

from typing import Any, Optional

IDENTIFIER_RETRIEVAL_CONTRACT = (
    "Amounts, emails, IDs, SKUs, and other identifiers are EVENT/ENTITY properties. "
    "Identifier-only queries must hit via passages/BM25, not graph node names."
)


def tokens_per_1k_source_chars(
    total_llm_tokens: Optional[float], source_chars: Optional[float]
) -> Optional[float]:
    if not total_llm_tokens or not source_chars or source_chars <= 0:
        return None
    return round(float(total_llm_tokens) / (float(source_chars) / 1000.0), 3)


def _evr_score(arm: dict[str, Any], key: str) -> Optional[float]:
    value = arm.get(key)
    if value is None:
        return None
    return float(value)


def evr_full_pct(
    coverages: list[Optional[str]],
) -> tuple[Optional[float], int, int]:
    scored = [item for item in coverages if item is not None]
    full = sum(1 for item in scored if item == "full")
    n = len(scored)
    pct = round(100.0 * full / n) if n else None
    return pct, n, full


def classify_event_hub(
    *,
    has_made: bool,
    has_target: bool,
    has_context: bool,
    description: Optional[str] = None,
) -> str:
    if has_made and (has_target or has_context):
        return "triangle"
    desc = (description or "").strip()
    if len(desc) >= 80:
        return "properties_stuffed"
    return "incomplete"


def evaluate_v1_ingest_gate(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    atomic = arms.get("atomic") or {}
    concept = arms.get("concept") or {}
    lightweight = arms.get("lightweight") or {}
    missing = [name for name in ("atomic", "concept", "lightweight") if name not in arms]
    atomic_tokens = atomic.get("median_tokens_per_1k_chars")
    concept_tokens = concept.get("median_tokens_per_1k_chars")
    light_tokens = lightweight.get("median_tokens_per_1k_chars")
    concept_events = int(concept.get("event_hubs") or 0)
    light_events = int(lightweight.get("event_hubs") or 0)
    type_named = int(concept.get("type_named") or 0)
    atomic_escalate = atomic.get("escalate_rate")
    concept_escalate = concept.get("escalate_rate")
    cheaper_than_atomic = (
        concept_tokens is not None
        and atomic_tokens is not None
        and concept_tokens < atomic_tokens
    )
    escalate_ok = (
        concept_escalate is None
        or atomic_escalate is None
        or float(concept_escalate) <= float(atomic_escalate)
    )
    event_hubs_ok = concept_events > 0
    type_named_ok = type_named == 0
    lightweight_cheaper = (
        light_tokens is not None
        and concept_tokens is not None
        and light_tokens < concept_tokens
    )
    lightweight_has_hubs = light_events > 0
    atomic_passage = _evr_score(atomic, "passage_evr_full")
    concept_passage = _evr_score(concept, "passage_evr_full")
    atomic_graph = _evr_score(atomic, "graph_evr_full")
    concept_graph = _evr_score(concept, "graph_evr_full")
    light_graph = _evr_score(lightweight, "graph_evr_full")
    passage_evr_ok = (
        atomic_passage is None
        or concept_passage is None
        or concept_passage >= atomic_passage
    )
    graph_evr_ok = (
        atomic_graph is None
        or concept_graph is None
        or concept_graph >= atomic_graph
    )
    lightweight_quality_drop = (
        atomic_graph is not None
        and light_graph is not None
        and light_graph < atomic_graph
    )
    pass_v1 = (
        not missing
        and cheaper_than_atomic
        and escalate_ok
        and event_hubs_ok
        and type_named_ok
        and passage_evr_ok
        and graph_evr_ok
    )
    reevaluate_before_merge = (
        lightweight_cheaper and lightweight_has_hubs and not lightweight_quality_drop
    )
    lightweight_not_a_win = (
        lightweight_cheaper and not lightweight_has_hubs
    ) or lightweight_quality_drop
    passed = bool(pass_v1) and not reevaluate_before_merge
    return {
        "pass": passed,
        "start_merge": passed and not lightweight_quality_drop,
        "missing_arms": missing,
        "cheaper_than_atomic": cheaper_than_atomic,
        "escalate_ok": escalate_ok,
        "event_hubs_ok": event_hubs_ok,
        "type_named_ok": type_named_ok,
        "passage_evr_ok": passage_evr_ok,
        "graph_evr_ok": graph_evr_ok,
        "lightweight_quality_drop": lightweight_quality_drop,
        "reevaluate_before_merge": reevaluate_before_merge,
        "lightweight_not_a_win": lightweight_not_a_win,
        "identifier_retrieval_contract": IDENTIFIER_RETRIEVAL_CONTRACT,
        "judge_note": (
            "Do not quote single-run judge deltas. Paired McNemar only; "
            "non-significant is not equivalence."
        ),
    }
