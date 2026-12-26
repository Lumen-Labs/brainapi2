from __future__ import annotations

import pytest

from test_intent_recall_evidence_filter import collect_fixture

from src.core.intent import retrieve as intent
from src.core.intent.recall_numeric import constraint_state


QUALIFIER_FACTS = [
    (
        "preseed",
        "Northwind is planning a pre-seed round at a target post-money valuation.",
        0.19,
    ),
    (
        "series-a",
        "Northwind Series A valuation was recorded after the last close.",
        0.20,
    ),
    (
        "series-b",
        "Northwind Series B valuation is reserved for the next board packet.",
        0.18,
    ),
    ("office", "Northwind registered office is 12 Harbor Street, Bay City.", 0.21),
    ("noise", "The picnic starts at noon at Elm Park.", 0.72),
]
LICENSE_FACTS = [
    (
        "position",
        "Northwind should be positioned as a memory layer for agents.",
        0.18,
    ),
    (
        "current-license",
        "The core is licensed under Harbor Public License 1.1.",
        0.19,
    ),
    (
        "relicense-plan",
        "The board decided to relicense to Willow Copyleft 3.0 plus a paid commercial licence.",
        0.20,
    ),
    (
        "software-noise",
        "Northwind avoids custom software for internal tools.",
        0.21,
    ),
    (
        "plan-noise",
        "Northwind made a plan for the equity incentive program.",
        0.22,
    ),
    ("noise", "The picnic starts at noon at Elm Park.", 0.72),
]
TYPE_FACTS = [
    ("type-a", "Willowmere crate Type A holds 18 jars.", 0.19),
    ("type-b", "Willowmere crate Type B holds 24 jars.", 0.20),
    ("noise", "The picnic starts at noon at Elm Park.", 0.72),
]


def _ids(facts):
    return [fact.fact_id for fact in facts]


def test_letter_qualifiers_stay_in_recall_anchors():
    anchors = intent._anchors("What is Northwind's Series B valuation?")
    assert "b" in anchors
    assert "series-b" in anchors
    assert "serie" in anchors


def test_versus_splits_contrast_facets():
    facets = intent.split_recall_facets(
        "How should Northwind be positioned, and what is the current "
        "licence versus planned relicensing?"
    )
    joined = " | ".join(facets).casefold()
    assert len(facets) == 3
    assert "positioned" in joined
    assert "current licence" in joined
    assert "planned relicensing" in joined
    assert "versus" not in joined


def test_series_and_seed_stages_conflict():
    query = intent.qualifier_slots("What is Northwind's Series B valuation?")
    preseed = intent.qualifier_slots(
        "Northwind is planning a pre-seed round at a target post-money valuation."
    )
    series_a = intent.qualifier_slots("Northwind Series A valuation was recorded.")
    series_b = intent.qualifier_slots("Northwind Series B valuation is reserved.")
    generic = intent.qualifier_slots("Northwind valuation is under review.")
    assert constraint_state(query, preseed) == "conflict"
    assert constraint_state(query, series_a) == "conflict"
    assert constraint_state(query, series_b) == "match"
    assert constraint_state(query, generic) == "missing"


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_out_of_scope_series_query_ignores_other_funding_stages(monkeypatch, kind):
    question = "What is Northwind's Series B valuation and Kyoto office address?"
    result = collect_fixture(
        monkeypatch,
        kind,
        question,
        QUALIFIER_FACTS[:2] + QUALIFIER_FACTS[3:],
        service=True,
    )
    assert result.facts == []
    assert result.no_match is True
    assert result.matched is False


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_series_query_keeps_matching_stage_only(monkeypatch, kind):
    question = "What is Northwind's Series B valuation?"
    facts, _ = collect_fixture(monkeypatch, kind, question, QUALIFIER_FACTS)
    assert _ids(facts) == ["series-b"]


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_type_letter_query_rejects_the_other_type(monkeypatch, kind):
    facts, _ = collect_fixture(
        monkeypatch,
        kind,
        "How many jars does Willowmere crate Type A hold?",
        TYPE_FACTS,
    )
    assert _ids(facts) == ["type-a"]


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_versus_licence_query_returns_current_and_planned_facts(monkeypatch, kind):
    question = (
        "How should Northwind be positioned, and what is the current "
        "licence versus planned relicensing?"
    )
    facts, _ = collect_fixture(monkeypatch, kind, question, LICENSE_FACTS)
    ids = _ids(facts)
    assert set(ids) >= {"position", "current-license", "relicense-plan"}
    assert "software-noise" not in ids
    assert "plan-noise" not in ids
    assert "noise" not in ids


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_software_licence_query_returns_both_license_facts_ahead_of_noise(
    monkeypatch, kind
):
    question = "What is Northwind's current software licence and relicensing plan?"
    facts, _ = collect_fixture(monkeypatch, kind, question, LICENSE_FACTS)
    ids = _ids(facts)
    assert set(ids) >= {"current-license", "relicense-plan"}
    assert "software-noise" not in ids
    assert "plan-noise" not in ids
    assert "noise" not in ids
