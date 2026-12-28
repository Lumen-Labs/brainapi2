from src.core.saving.concept_ab import (
    classify_event_hub,
    evaluate_v1_ingest_gate,
    evr_full_pct,
    tokens_per_1k_source_chars,
)
from src.core.saving.ingest_cost import IngestCostLedger


def test_classify_event_hub_triangle_vs_stuffed():
    assert (
        classify_event_hub(has_made=True, has_target=True, has_context=False)
        == "triangle"
    )
    assert (
        classify_event_hub(
            has_made=False,
            has_target=False,
            has_context=False,
            description="A long narrative dumped onto the event node instead of triangle edges. " * 2,
        )
        == "properties_stuffed"
    )
    assert (
        classify_event_hub(has_made=True, has_target=False, has_context=False)
        == "incomplete"
    )


def test_evr_full_pct_scores_graph_channel():
    graph_pct, n, full = evr_full_pct(["full", "none"])
    passage_pct, pn, pfull = evr_full_pct(["full", "full"])
    assert (graph_pct, n, full) == (50, 2, 1)
    assert (passage_pct, pn, pfull) == (100, 2, 2)


def test_tokens_per_1k_chars():
    assert tokens_per_1k_source_chars(2000, 1000) == 2000.0
    assert tokens_per_1k_source_chars(0, 1000) is None


def test_ledger_records_scout_lists_and_kinds():
    ledger = IngestCostLedger()
    ledger.set_source_text("abc" * 100)
    ledger.record_scout_list(12)
    ledger.record_scout_list(8)
    ledger.record_node_kind_histogram(
        {"entity": 2, "concept": 4, "event": 3, "dropped": 1, "type_named_dropped": 1}
    )
    ledger.architect.add_usage(input_tokens=90, output_tokens=10, calls=1)
    payload = ledger.to_dict()
    assert payload["scout_list_size_median"] == 10
    assert payload["node_kind_histogram"]["event"] == 3
    assert payload["type_named_dropped"] == 1
    assert payload["tokens_per_1k_source_chars"] == ledger.tokens_per_1k_source_chars
    restored = IngestCostLedger.from_dict(payload)
    assert restored.scout_list_sizes == [12, 8]
    assert restored.type_named_dropped == 1


def test_v1_gate_requires_concept_cheaper_with_event_hubs():
    decision = evaluate_v1_ingest_gate(
        {
            "atomic": {
                "median_tokens_per_1k_chars": 3800,
                "escalate_rate": 0.2,
                "event_hubs": 65,
                "type_named": 0,
            },
            "concept": {
                "median_tokens_per_1k_chars": 2100,
                "escalate_rate": 0.1,
                "event_hubs": 40,
                "type_named": 0,
            },
            "lightweight": {
                "median_tokens_per_1k_chars": 900,
                "escalate_rate": 0.0,
                "event_hubs": 0,
                "type_named": 0,
            },
        }
    )
    assert decision["pass"] is True
    assert decision["start_merge"] is True
    assert decision["lightweight_not_a_win"] is True
    assert decision["reevaluate_before_merge"] is False


def test_v1_gate_stops_if_lightweight_wins_with_hubs():
    decision = evaluate_v1_ingest_gate(
        {
            "atomic": {"median_tokens_per_1k_chars": 3800, "escalate_rate": 0.2, "event_hubs": 65, "type_named": 0},
            "concept": {"median_tokens_per_1k_chars": 2100, "escalate_rate": 0.1, "event_hubs": 40, "type_named": 0},
            "lightweight": {"median_tokens_per_1k_chars": 900, "escalate_rate": 0.0, "event_hubs": 12, "type_named": 0},
        }
    )
    assert decision["pass"] is False
    assert decision["start_merge"] is False
    assert decision["reevaluate_before_merge"] is True


def test_v1_gate_rejects_cheaper_lightweight_when_graph_evr_drops():
    decision = evaluate_v1_ingest_gate(
        {
            "atomic": {
                "median_tokens_per_1k_chars": 3378,
                "escalate_rate": 0.11,
                "event_hubs": 117,
                "type_named": 0,
                "passage_evr_full": 65,
                "graph_evr_full": 58,
            },
            "concept": {
                "median_tokens_per_1k_chars": 2656,
                "escalate_rate": 0.0,
                "event_hubs": 116,
                "type_named": 0,
                "passage_evr_full": 65,
                "graph_evr_full": 70,
            },
            "lightweight": {
                "median_tokens_per_1k_chars": 2081,
                "escalate_rate": 0.0,
                "event_hubs": 62,
                "type_named": 0,
                "passage_evr_full": 65,
                "graph_evr_full": 44,
            },
        }
    )
    assert decision["lightweight_quality_drop"] is True
    assert decision["lightweight_not_a_win"] is True
    assert decision["reevaluate_before_merge"] is False
    assert decision["passage_evr_ok"] is True
    assert decision["graph_evr_ok"] is True
    assert decision["pass"] is True
    assert decision["start_merge"] is False


def test_v1_gate_fails_if_concept_passage_evr_drops():
    decision = evaluate_v1_ingest_gate(
        {
            "atomic": {
                "median_tokens_per_1k_chars": 3378,
                "escalate_rate": 0.0,
                "event_hubs": 117,
                "type_named": 0,
                "passage_evr_full": 65,
                "graph_evr_full": 58,
            },
            "concept": {
                "median_tokens_per_1k_chars": 2656,
                "escalate_rate": 0.0,
                "event_hubs": 116,
                "type_named": 0,
                "passage_evr_full": 60,
                "graph_evr_full": 70,
            },
            "lightweight": {
                "median_tokens_per_1k_chars": 2081,
                "escalate_rate": 0.0,
                "event_hubs": 0,
                "type_named": 0,
                "passage_evr_full": 65,
                "graph_evr_full": 40,
            },
        }
    )
    assert decision["passage_evr_ok"] is False
    assert decision["pass"] is False
    assert decision["start_merge"] is False


def test_v1_gate_fails_without_event_hubs_or_when_more_expensive():
    no_hubs = evaluate_v1_ingest_gate(
        {
            "atomic": {"median_tokens_per_1k_chars": 3800, "escalate_rate": 0.0, "event_hubs": 65, "type_named": 0},
            "concept": {"median_tokens_per_1k_chars": 1000, "escalate_rate": 0.0, "event_hubs": 0, "type_named": 0},
            "lightweight": {"median_tokens_per_1k_chars": 900, "escalate_rate": 0.0, "event_hubs": 0, "type_named": 0},
        }
    )
    assert no_hubs["pass"] is False
    expensive = evaluate_v1_ingest_gate(
        {
            "atomic": {"median_tokens_per_1k_chars": 1000, "escalate_rate": 0.0, "event_hubs": 65, "type_named": 0},
            "concept": {"median_tokens_per_1k_chars": 2000, "escalate_rate": 0.0, "event_hubs": 40, "type_named": 0},
            "lightweight": {"median_tokens_per_1k_chars": 900, "escalate_rate": 0.0, "event_hubs": 0, "type_named": 0},
        }
    )
    assert expensive["cheaper_than_atomic"] is False
    assert expensive["pass"] is False
