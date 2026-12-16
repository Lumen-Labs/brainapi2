from src.core.intent.compact_context import (
    PassageSource,
    _passage_units,
    _query_terms,
    count_context_tokens,
    render_compact_context,
)


def test_list_chunks_retain_intro_heading_items_and_order():
    items = [
        f"{i}. {f'part {i} of the procedure ' * 35}\n    Nested condition {i}."
        for i in range(1, 21)
    ]
    text = "## Procedure\n\nThe operator must complete these steps:\n\n" + "\n\n".join(
        items
    )
    units = list(_passage_units(text))
    assert len(units) > 1
    assert all(heads == ("## Procedure",) for heads, _ in units)
    assert all(
        body.startswith("The operator must complete these steps:\n")
        for _, body in units
    )
    assert all(count_context_tokens(body) <= 710 for _, body in units)
    assert all(sum(item in body for _, body in units) == 1 for item in items)
    result = render_compact_context(
        "What is the procedure?", [text], [], token_budget=9500
    )
    assert [result.index(item) for item in items] == sorted(
        result.index(item) for item in items
    )


def test_atomic_table_is_never_truncated_and_citations_remain_eligible():
    table = (
        "| Status | Deadline |\n| --- | --- |\n| Alert | 72 hours |\n| Hold | 30 days |"
    )
    one_column = "| Key |\n| --- |\n| A |"
    citation = "[91 FR 8642, February 5, 2026]"
    p = f"## Reporting\n\n{table}\n\n{one_column}\n\n{citation}"
    result = render_compact_context(
        "Alert deadline and Federal Register citation", [p], []
    )
    assert table in result and one_column in result and citation in result
    assert "## Reporting" in result
    short = render_compact_context("Alert deadline", [p], [], token_budget=17)
    assert "| Alert" not in short and "72 hours" not in short
    assert count_context_tokens(short) <= 17


def test_one_header_per_source_and_no_repeated_paragraphs():
    a = "## Part A\n\nA repeated paragraph.\n\nAlpha begins here."
    b = "## Part B\n\nA repeated paragraph.\n\nBeta follows alpha."
    c = "## Appendix\n\nA   repeated paragraph.\n\nA separate source."
    sources = {
        a: PassageSource.from_metadata(
            "2",
            {"source_key": "handbook", "source_title": "Handbook", "chunk_index": 0},
        ),
        b: PassageSource.from_metadata(
            "3",
            {"source_key": "handbook", "source_title": "Handbook", "chunk_index": 1},
        ),
        c: PassageSource.from_metadata(
            "4",
            {"source_url": "https://example.test/appendix", "source_title": "Appendix"},
        ),
    }
    out = render_compact_context("Beta", [b, a, c], [], sources=sources)
    assert out.count("A repeated paragraph.") == 1
    assert "A   repeated paragraph." not in out
    assert out.count("[source ") == 2
    assert out.index("Alpha begins") < out.index("Beta follows")
    assert "## Part B\nBeta follows alpha." in out


def test_compact_facts_rank_and_dedup_without_erasing_values_or_status():
    lines = [
        "Actor: Acme | OWNS | Event: unrelated workspace | IN | Target: Paris",
        "[open conflict] Actor: Owen | SIGNED | Event: Renewal | AT | Context: $51 (2 sources)",
        "[open conflict] Actor: Owen | SIGNED | Event: Renewal | AT | Context: $51 (3 sources)",
        "Actor: Owen | SIGNED | Event: Renewal | AT | Target: $52",
    ]
    result = render_compact_context(
        "Owen renewal", ["## Renewal\n\nEvidence rows."], lines
    )
    assert result.index("Owen") < result.index("Acme") < result.index("[source ")
    assert result.count("$51") == 1
    assert "$52" in result and "[open conflict]" in result
    assert all(
        f"{label}:" not in result for label in ("Actor", "Event", "Target", "Context")
    )


def test_token_budget_includes_headers_topics_facts_and_utf8():
    prose = "\n\n".join(
        f"第{i}項: 研修規定の詳細 <|endoftext|> café." for i in range(70)
    )
    facts = [
        f"Actor: Person {i} | Event: Review | Target: quarter {i}" for i in range(130)
    ]
    topics = ["[topic] very long " + "label " * 100]
    for budget in (1, 5, 29, 100, 701):
        result = render_compact_context(
            "研修 Review", [prose], facts, topics=topics, token_budget=budget
        )
        assert count_context_tokens(result) <= budget
    assert count_context_tokens(render_compact_context("Review", [], facts)) <= 600


def test_query_expansion_is_local_and_can_be_disabled():
    terms = _query_terms("Who do we notify?", True)
    assert {
        "means",
        "definition",
        "individuals",
        "media",
        "secretary",
        "notification",
    } <= terms
    assert _query_terms("Who do we notify?", False) == {"who", "do", "we", "notify"}
    for question in ("What is an incident?", "What are these?", "Define incident"):
        assert {"means", "definition"} <= _query_terms(question, True)


def test_heading_candidate_helps_relevant_span_and_restores_document_order():
    filler = "\n\n".join(
        f"Operational standards {i}: " + "arbitrary archive " * 100 for i in range(7)
    )
    relevant = (
        "## Renewal fee\n\nThe amount due is 47 francs.\n\nThe amount includes service."
    )
    result = render_compact_context(
        "Renewal fee", [filler, relevant], [], token_budget=80
    )
    assert "## Renewal fee" in result and "47 francs" in result
    assert result.index("47 francs") < result.index("includes service")


def test_source_header_does_not_expose_raw_url_or_local_filename_directory():
    passage = "A relevant answer."
    source = PassageSource.from_metadata(
        "4",
        {
            "source_url": "https://user:pass@example.test/r?token=secret",
            "filename": "/private/client/guide.md",
        },
    )
    result = render_compact_context("answer", [passage], [], sources={passage: source})
    assert "[source 1] guide.md" in result
    assert not any(term in result for term in ("secret", "/private/", "user:pass"))
