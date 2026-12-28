from __future__ import annotations

from collections import Counter
from typing import Any

from locomo.metrics import evidence_coverage, evidence_session_ids, gold_in_channel

SLICE_LOCAL = "local_context"
SLICE_SPECIFIC = "specific_non_local"
SLICE_OPEN = "open_domain"
SLICE_ADV = "adversarial"

ATTR_BOTH_FULL = "both_full"
ATTR_GRAPH_ONLY = "graph_only"
ATTR_PASSAGE_ONLY = "passage_only"
ATTR_BOTH_MISS = "both_miss"
ATTR_PARTIAL = "partial"
ATTR_UNKNOWN = "unknown"

NEEDLE_BOTH = "needle_both"
NEEDLE_GRAPH = "needle_graph_only"
NEEDLE_PASSAGE = "needle_passage_only"
NEEDLE_NEITHER = "needle_neither"
NEEDLE_UNKNOWN = "needle_unknown"


def retrieval_slice(row: dict[str, Any]) -> str:
    cat = int(row.get("category") or 0)
    if cat == 5:
        return SLICE_ADV
    if cat == 3:
        return SLICE_OPEN
    needed = evidence_session_ids(row.get("evidence") or row.get("needed"))
    if cat in {1, 2} or len(needed) >= 2:
        return SLICE_SPECIFIC
    return SLICE_LOCAL


def channel_attribution(row: dict[str, Any]) -> str:
    graph = row.get("graph")
    passages = row.get("pass") or row.get("passages")
    if graph in {"full", "partial", "none"} or passages in {"full", "partial", "none"}:
        g_full = graph == "full"
        p_full = passages == "full"
        g_none = graph in {None, "none"}
        p_none = passages in {None, "none"}
    else:
        g = evidence_coverage(row, "graph")
        p = evidence_coverage(row, "passages")
        if g is None and p is None:
            return ATTR_UNKNOWN
        g_full = g == "full"
        p_full = p == "full"
        g_none = g in {None, "none"}
        p_none = p in {None, "none"}
    if g_full and p_full:
        return ATTR_BOTH_FULL
    if g_full and not p_full:
        return ATTR_GRAPH_ONLY
    if p_full and not g_full:
        return ATTR_PASSAGE_ONLY
    if g_none and p_none:
        return ATTR_BOTH_MISS
    return ATTR_PARTIAL


def needle_attribution(row: dict[str, Any]) -> str:
    graph = gold_in_channel(row, "graph")
    passages = gold_in_channel(row, "passages")
    if graph is None and passages is None:
        return NEEDLE_UNKNOWN
    if graph and passages:
        return NEEDLE_BOTH
    if graph and not passages:
        return NEEDLE_GRAPH
    if passages and not graph:
        return NEEDLE_PASSAGE
    return NEEDLE_NEITHER


def slice_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if not r.get("error")]
    by_slice: dict[str, list[dict[str, Any]]] = {}
    for row in scored:
        by_slice.setdefault(retrieval_slice(row), []).append(row)

    def _bucket(items: list[dict[str, Any]]) -> dict[str, Any]:
        attr = Counter(channel_attribution(r) for r in items)
        needles = Counter(needle_attribution(r) for r in items)
        n = len(items)
        graph_only = attr[ATTR_GRAPH_ONLY]
        passage_only = attr[ATTR_PASSAGE_ONLY]
        needle_graph = needles[NEEDLE_GRAPH]
        needle_passage = needles[NEEDLE_PASSAGE]
        return {
            "n": n,
            "session_attribution": dict(attr),
            "needle_attribution": dict(needles),
            "graph_only_rate": (graph_only / n) if n else None,
            "passage_only_rate": (passage_only / n) if n else None,
            "needle_graph_only_rate": (needle_graph / n) if n else None,
            "needle_passage_only_rate": (needle_passage / n) if n else None,
        }

    return {
        "n": len(scored),
        "by_slice": {name: _bucket(items) for name, items in sorted(by_slice.items())},
        "note": (
            "local_context is the RAG-friendly use case (answer sits in one "
            "nearby session). specific_non_local is the product slice: "
            "multi-hop, temporal, or multi-session evidence. session "
            "graph_only means gold sessions were in graph not passages. "
            "needle_graph_only means gold answer tokens were in graph facts "
            "and not in retrieved passages — that is the product signal."
        ),
    }
