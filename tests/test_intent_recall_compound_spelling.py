from __future__ import annotations

import pytest

from test_intent_recall_evidence_filter import collect_fixture

from src.core.intent import retrieve as intent


COMPOUND_FACTS = [
    ("labs", "Northwind Labs Inc. is a wholly owned subsidiary of Northwind.", 0.19),
    ("addr", "Northwind's registered office is 12 Harbor Street, Bay City.", 0.20),
    ("struct", "Northwind company structure is a two-founder board.", 0.21),
    ("noise", "The picnic starts at noon at Elm Park.", 0.72),
]
SPELLING_FACTS = [
    ("current-license", "Northwind is currently licensed under a source-available license.", 0.19),
    ("relicense-plan", "Northwind plans to relicense under a copyleft license after review.", 0.20),
    ("noise", "The picnic starts at noon at Elm Park.", 0.72),
]
GARDEN_FACTS = [
    ("hours", "Willowmere Garden evening hours begin Thursday 9 April.", 0.19),
    ("workshop", "Willowmere Garden seed workshop runs from 2 May to 16 June.", 0.20),
    ("pricing", "Willowmere Garden ticket pricing uses a 35 percent member discount.", 0.18),
    ("noise", "The picnic starts at noon at Elm Park.", 0.72),
]
BAKERY_FACTS = [
    ("terms", "Hearth and Rye wholesale crate terms include a prepaid deposit.", 0.19),
    ("order", "A Hearth and Rye standing order of 180 loaves was recorded in May.", 0.20),
    ("target", "Hearth and Rye October 2028 pastry target is 72 trays plus 14 tarts.", 0.21),
    ("noise", "The picnic starts at noon at Elm Park.", 0.72),
]


def _ids(facts):
    return [fact.fact_id for fact in facts]


@pytest.mark.parametrize(
    "token,expected",
    [
        ("licence", "license"),
        ("licences", "license"),
        ("license", "license"),
        ("licensed", "license"),
        ("licensing", "license"),
        ("relicense", "license"),
        ("relicensing", "license"),
        ("relicensed", "license"),
        ("organisation", "organization"),
        ("colour", "color"),
        ("currently", "current"),
        ("authorise", "authorize"),
    ],
)
def test_recall_token_normalizes_spelling_and_license_morphology(token, expected):
    assert intent._recall_token(token) == expected


def test_hyphen_folding_is_symmetric_for_query_and_fact_terms():
    query_terms = intent._anchors("What is the re-license plan?")
    fact_terms = intent._anchors("The relicense plan is scheduled.")
    assert "license" in query_terms
    assert "license" in fact_terms
    assert query_terms & fact_terms


def test_numeric_commas_are_not_facet_splits():
    facets = intent.split_recall_facets(
        "Who counted 48,213 amber pebbles at Kestrel Point?"
    )
    assert facets == ["Who counted 48,213 amber pebbles at Kestrel Point?"]


def test_compound_query_splits_into_content_facets():
    facets = intent.split_recall_facets(
        "What is Northwind's company structure, Harbor address, and plan for Northwind Labs Inc.?"
    )
    assert len(facets) == 3
    joined = " ".join(facets).casefold()
    assert "structure" in joined
    assert "harbor" in joined
    assert "labs" in joined


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_compound_query_returns_every_facet(monkeypatch, kind):
    question = (
        "What is Northwind's company structure, Harbor address, "
        "and plan for Northwind Labs Inc.?"
    )
    facts, _ = collect_fixture(monkeypatch, kind, question, COMPOUND_FACTS)
    assert set(_ids(facts)) >= {"labs", "addr", "struct"}
    assert "noise" not in _ids(facts)


@pytest.mark.parametrize("kind", ["passage", "graph"])
@pytest.mark.parametrize(
    "question,expected",
    [
        ("What is the plan for Northwind Labs Inc.?", "labs"),
        ("What is Northwind's Harbor address?", "addr"),
        ("What is Northwind's company structure?", "struct"),
    ],
)
def test_single_topic_queries_still_return_their_facts(
    monkeypatch, kind, question, expected
):
    facts, _ = collect_fixture(monkeypatch, kind, question, COMPOUND_FACTS)
    assert expected in _ids(facts)


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_compound_pricing_query_keeps_non_price_facets(monkeypatch, kind):
    question = (
        "When are the evening hours, when does the seed workshop run, "
        "and what is the ticket pricing and member discount?"
    )
    facts, _ = collect_fixture(monkeypatch, kind, question, GARDEN_FACTS)
    assert set(_ids(facts)) >= {"hours", "workshop", "pricing"}
    assert "noise" not in _ids(facts)


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_compound_order_query_keeps_standing_orders_and_targets(monkeypatch, kind):
    question = (
        "What are the wholesale crate terms, standing loaf orders, "
        "and October 2028 pastry targets?"
    )
    facts, _ = collect_fixture(monkeypatch, kind, question, BAKERY_FACTS)
    assert set(_ids(facts)) >= {"terms", "order", "target"}
    assert "noise" not in _ids(facts)


@pytest.mark.parametrize("kind", ["passage", "graph"])
@pytest.mark.parametrize(
    "question",
    [
        (
            "How should Northwind be positioned, and what is the current "
            "licence versus planned relicensing?"
        ),
        "What is Northwind's current software licence and relicensing plan?",
        "What is Northwind's current software licence?",
        "What is Northwind's current software license and relicensing plan?",
    ],
)
def test_uk_us_spelling_and_relicensing_queries_return_license_facts(
    monkeypatch, kind, question
):
    facts, _ = collect_fixture(monkeypatch, kind, question, SPELLING_FACTS)
    assert set(_ids(facts)) >= {"current-license", "relicense-plan"}
    assert "noise" not in _ids(facts)


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_out_of_scope_compound_query_stays_no_match(monkeypatch, kind):
    question = "What is Northwind's Series C valuation and Kyoto office address?"
    result = collect_fixture(
        monkeypatch,
        kind,
        question,
        COMPOUND_FACTS + SPELLING_FACTS,
        service=True,
    )
    assert result.facts == []
    assert result.no_match is True
    assert result.matched is False


@pytest.mark.parametrize("kind", ["passage", "graph"])
def test_compound_quota_keeps_secondary_facets_on_the_first_page(monkeypatch, kind):
    question = (
        "What is Northwind's company structure, Harbor address, "
        "and plan for Northwind Labs Inc.?"
    )
    crowded = [
        *[
            (
                f"struct-{index}",
                f"Northwind company structure note {index} describes the board.",
                0.19,
            )
            for index in range(8)
        ],
        ("addr", "Northwind's registered office is 12 Harbor Street, Bay City.", 0.20),
        ("labs", "Northwind Labs Inc. is a wholly owned subsidiary of Northwind.", 0.21),
    ]
    facts, _ = collect_fixture(monkeypatch, kind, question, crowded)
    first_page = _ids(facts)[:8]
    assert "addr" in first_page
    assert "labs" in first_page


def test_dense_close_thresholds_are_unchanged():
    assert intent._CLOSE_RECALL_DISTANCE == 0.12
    assert intent._SUPPORTED_RECALL_DISTANCE == 0.16
