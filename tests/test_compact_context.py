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
    assert all(heads == ("## Procedure",) for heads, _, _, _ in units)
    assert all(
        body.startswith("The operator must complete these steps:\n")
        for _, body, _, _ in units
    )
    assert all(count_context_tokens(body) <= 710 for _, body, _, _ in units)
    assert all(sum(item in body for _, body, _, _ in units) == 1 for item in items)
    result = render_compact_context(
        "What is the procedure?", [text], [], token_budget=9500
    )
    assert [result.index(item) for item in items] == sorted(
        result.index(item) for item in items
    )


def test_atomic_tables_stay_whole_and_only_standalone_fr_citations_are_removed():
    table = (
        "| Status | Deadline |\n| --- | --- |\n| Alert | 72 hours |\n| Hold | 30 days |"
    )
    one_column = "| Key |\n| --- |\n| A |"
    citation = "[91 FR 8642, February 5, 2026]"
    inline = "See 91 FR 8642 for the applicable date."
    p = f"## Reporting\n\n{table}\n\n{one_column}\n\n{citation}\n\n{inline}"
    result = render_compact_context(
        "Alert deadline and Federal Register citation", [p], []
    )
    assert table in result and one_column in result and citation not in result
    assert "## Reporting" in result and inline in result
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
    assert _query_terms("Who do we notify?", False) == {"notify"}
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


def test_cfr_nested_list_keeps_flight_crew_rule_with_eight_hour_evidence():
    passage = (
        "§ 91.17 Alcohol or drugs.\n\n"
        "(a) No person may act as a civil aircraft crewmember—\n\n"
        "(1) Within 8 hours after the consumption of any alcoholic beverage;\n\n"
        "(2) While under the influence of alcohol; or\n\n"
        "(3) While using any drug that affects the person's faculties.\n\n"
        "(b) Separate carriage requirements."
    )
    facts = ["Actor: Air carrier | Event: routine records | Target: Civil aircraft"]
    distractors = [
        f"## Appendix {i}\n\n"
        + "\n\n".join(
            f"Item {i}-{j}: The person may act and there are records; " * 12
            for j in range(8)
        )
        for i in range(7)
    ]
    output = render_compact_context(
        "How many hours after consuming alcohol can a crewmember act?",
        [*distractors[:5], passage, *distractors[5:]],
        facts,
        token_budget=55,
    )
    assert "§ 91.17 Alcohol or drugs." in output
    assert (
        "(a) No person may act as a civil aircraft crewmember—\n(1) Within 8 hours"
        in output
    )
    assert count_context_tokens(output) <= 55


def test_cfr_roman_uppercase_and_large_sibling_lists_keep_all_ancestors():
    items = [
        f"({chr(65 + i)}) " + (f"required entry number {i} " * 39) for i in range(12)
    ]
    passage = (
        "## Records\n\nThe operator reports the following—\n\n"
        "(a) A flight record is required—\n"
        "(1) For the principal log—\n"
        "(i) List these fields—\n"
        + "\n".join(items)
        + "\n(c) Non-recordkeeping requirement."
    )
    units = list(_passage_units(passage))
    required = [
        (heading, text) for heading, text, _, _ in units if "required entry" in text
    ]
    assert len(required) > 1
    for headings, body in required:
        assert headings == ("## Records",)
        assert "(a) A flight record is required—" in body
        assert "(1) For the principal log—" in body
        assert "(i) List these fields—" in body
        assert "The operator reports the following—" in body
        assert "(c)" not in body
        assert count_context_tokens(body) <= 710
    root_sibling = next(
        text for _, text, _, _ in units if "(c) Non-recordkeeping requirement." in text
    )
    assert root_sibling.endswith("(c) Non-recordkeeping requirement.")
    assert "(a) A flight record" not in root_sibling
    assert all(
        sum(item.rstrip() in body for _, body in required) == 1 for item in items
    )


def test_embedded_headers_dedup_without_exposing_urls_or_erasing_labels():
    boilerplate = "[Source: Example Rules | https://example.test/long?token=redacted]"
    full = [
        "## Part A\n\nFirst operative rule.\n\n[78 FR 5695, Jan. 25, 2013]\n"
        + boilerplate,
        "## Part B\n\nSecond operative rule. See 78 FR 5695 for context.\n"
        + boilerplate,
    ]
    out = render_compact_context("operative rule", full, [])
    assert out.count("Example Rules") == 1
    assert "[Source:" not in out and "token=redacted" not in out
    assert "[78 FR" not in out and "See 78 FR 5695" in out
    assert "First operative rule." in out and "Second operative rule." in out


def test_cjk_bigrams_rank_answer_over_unrelated_text():
    unrelated = "## 東京観光\n\n美術館は火曜日に閉まります。"
    answer = "## 経費申請\n\n領収書を添付してください。"
    out = render_compact_context(
        "経費申請には領収書が必要ですか", [unrelated, answer], [], token_budget=35
    )
    assert "領収書を添付" in out


def test_adjacent_evidence_can_survive_a_tied_distractor():
    first = "## Quality\n\nReview the inspection threshold."
    second = "\n\nThe limit is 28 millimeters."
    unrelated = "The size is 19 millimeters."
    out = render_compact_context(
        "inspection threshold millimeters",
        [unrelated, first + second],
        [],
        token_budget=22,
    )
    assert "28 millimeters" in out
    assert "19 millimeters" not in out


def test_hipaa_replay_retains_distinct_recipients_thresholds_and_section_citations():
    # Synthetic wording, based on 45 CFR §§ 164.406 and 164.408. This tests
    # preservation of the governing text, not legal conclusions or answer quality.
    media = (
        "§ 164.406 Notification to the media.\n\n"
        "(a) Notification must go to media outlets serving that State or jurisdiction "
        "if more than 500 residents of that State or jurisdiction are affected.\n\n"
        "[74 FR 42767, Aug. 24, 2009]\n"
        "[Source: Breach notification rule | https://example.test/164.406]"
    )
    secretary = (
        "§ 164.408 Notification to the Secretary.\n\n"
        "(a) Breaches involving 500 or more individuals require notice to the Secretary.\n\n"
        "(b) Maintain a log for incidents below that threshold.\n"
        "[Source: Breach notification rule | https://example.test/164.408]"
    )
    distractors = [
        f"## Notice timing and general records {i}\n\n"
        + "\n\n".join(
            f"Records {i}-{j}. An office may report attendance and maintain notice history. "
            * 18
            for j in range(10)
        )
        for i in range(6)
    ]
    passages = [*distractors[:3], media, distractors[3], secretary, *distractors[4:]]
    full = "\n".join(f"[passage] {p}" for p in passages)
    for count in (500, 501):
        question = f"Who must be notified if a breach affects exactly {count} residents of one state: the Secretary, local media, or both?"
        for expand in (True, False):
            compact = render_compact_context(
                question, passages, [], expand_query=expand
            )
            for block in (full, compact):
                assert "§ 164.406 Notification to the media." in block
                assert (
                    "more than 500 residents of that State or jurisdiction are affected"
                    in block
                )
                assert "§ 164.408 Notification to the Secretary." in block
                assert (
                    "500 or more individuals require notice to the Secretary" in block
                )
            assert count_context_tokens(compact) <= 3000


def test_category_overview_keeps_three_distinct_cfr_headings_at_3000():
    titles = (
        "§ 164.308 Administrative safeguards.",
        "§ 164.310 Physical safeguards.",
        "§ 164.312 Technical safeguards.",
    )
    passages = [
        f"{title}\n\n"
        + "\n\n".join(
            f"Security Rule process {i} for provision {title[2:9]}. " * 22
            for i in range(20)
        )
        for title in titles
    ]
    compact = render_compact_context(
        "What are the Security Rule safeguard categories?",
        passages,
        [],
        token_budget=3000,
    )
    assert all(title in compact for title in titles)
    assert count_context_tokens(compact) <= 3000


def test_edition_preserves_bounded_metadata_and_a_late_embedded_source_label():
    passages = [
        "Federal regulations and publication procedure. " * 1100
        + "\n\n" * 1
        + "\n".join("More context" for _ in range(20))
        + "\n[Source: HIPAA regulations, 2025 edition | https://example.test/secret?token=redacted]",
        "HIPAA text. " * 2600 + "\n\n",
    ]
    compact = render_compact_context(
        "Which edition of the HIPAA regulations is in this brain?",
        passages,
        [],
        sources={
            passages[1]: PassageSource.from_metadata(
                "archive", {"source_title": "Archive", "edition_year": 2024}
            )
        },
        token_budget=3000,
    )
    assert "HIPAA regulations, 2025 edition" in compact
    assert "Archive — Edition year: 2024" in compact
    assert "token=redacted" not in compact
    assert count_context_tokens(compact) <= 3000


def test_addressable_implementation_item_keeps_its_condition_at_3000():
    section = "§ 164.312 Technical safeguards."
    parent = "(a) Access control."
    clause = "(iv) Encryption and decryption (Addressable). Implement a mechanism to encrypt and decrypt electronic protected health information."
    distractors = "\n".join(
        f"({marker}) Log Security Rule access and record ePHI access keys. " * 90
        for marker in ("i", "ii", "iii")
    )
    compact = render_compact_context(
        "Is encryption of ePHI at rest required under the Security Rule as published in the CFR?",
        [
            f"{section}\n\n{parent}\n(1) Implementation specifications—\n{distractors}\n{clause}"
        ],
        [],
        token_budget=3000,
    )
    assert clause in compact
    assert section in compact and parent in compact
    assert count_context_tokens(compact) <= 3000
