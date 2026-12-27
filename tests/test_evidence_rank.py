"""Small synthetic fixtures for the public evidence search ranker."""

from src.core.search.evidence import rank_evidence, search_terms


def test_comparison_recovers_distinct_definitions_past_the_prefix():
    rows = [
        ("other", "Coastal science " * 200 + "The tide affected another crossing."),
        ("ebb", "Almanac " * 1200 + "Ebb tide means the outgoing tide."),
        ("flood", "Almanac " * 1100 + "Flood tide means the incoming tide."),
    ]
    query = "How does Coastal Science distinguish ebb tide from flood tide?"
    hits = rank_evidence(query, rows, 2)
    assert {key for key, _, _ in hits} == {"ebb", "flood"}
    for key, _, excerpt in hits:
        assert excerpt in dict(rows)[key]
        assert "tide means" in excerpt and len(excerpt) <= 2150


def test_lexical_matching_ignores_search_operators_and_citation_headers():
    assert search_terms('What does "Near-field" OR (sensor)? mean?') == [
        "near",
        "field",
        "sensor",
    ]
    rows = [
        ("other", "[Source: Near-field Sensor Handbook]\nArbitrary sidebar"),
        ("proper", "Near-field sensors detect a nearby object."),
    ]
    assert [r[0] for r in rank_evidence("near field sensor", rows, 8)] == ["proper"]
    assert rank_evidence("???", rows, 8) == []
    assert rank_evidence("nearby", [], 8) == []


def test_term_limit_and_multiword_phrases():
    assert len(search_terms(" ".join("item" + str(i) for i in range(500)))) == 32
    rows = [
        ("list", "hydraulic " * 10 + "equipment " * 14 + "pressure " * 10),
        ("clause", "Release hydraulic pressure on the equipment first."),
    ]
    hits = rank_evidence("hydraulic pressure equipment", rows, 2)
    assert hits[0][0] == "clause"


def test_repeated_chapters_do_not_fill_the_result_set():
    repeat = "Spring runoff is seasonal. " * 140
    rows = [
        ("one", repeat),
        ("two", repeat + "second edition"),
        ("three", "To measure runoff, start with the stream gauge."),
    ]
    hits = rank_evidence("runoff seasonal", rows, 5)
    assert len(hits) == 2 and hits[-1][0] == "three"
    assert hits == rank_evidence("runoff seasonal", list(reversed(rows)), 5)


def test_matching_preserves_the_original_source_and_id():
    text = "  ## Plan\n\nLa città di Milano · 12.5 percent.  "
    [(key, _, snippet)] = rank_evidence("città 12.5", [("page", text)], 1)
    assert key == "page" and snippet == text.strip()


def test_compound_question_needs_more_than_one_incidental_match():
    rows = [
        ("catalogue", "The Carter collection has a large catalogue of paintings."),
        ("caption", "A bronze statue in a museum."),
        ("repeated", "Carter " * 120),
    ]
    assert not rank_evidence("Who played Carter in the bronze orchestra?", rows, 8)
    assert not rank_evidence("What is Carter's orchestra?", rows, 8)
    assert rank_evidence("Carter", rows, 1)


def test_separated_terms_do_not_establish_a_local_match():
    rows = [("book", "Lunar " + "filler " * 180 + "eclipse")]
    assert not rank_evidence("lunar eclipse", rows, 2)
    assert not rank_evidence("!!! ???", rows, 1)


def test_single_term_and_acronym_glossary_entries():
    rows = [
        ("related", "The private ferry means a chartered boat. " * 8),
        ("definition", "Ferry (FB) means a vessel carrying passengers across a river."),
    ]
    assert rank_evidence("What counts as a ferry?", rows, 1)[0][0] == "definition"
    rows = [
        ("intro", "The marsh habitat is an example of a wetland."),
        ("glossary", "Marsh habitat\n[Ecology Manual]\nA seasonally flooded area."),
    ]
    assert rank_evidence("What is marsh habitat?", rows, 1)[0][0] == "glossary"


def test_numbered_heading_beats_a_cross_reference_and_preserves_a_long_list():
    section = (
        "### § 417.13 Scope\n"
        + "Include all application forms. " * 80
        + "(h) Sign here."
    )
    rows = [
        ("index", "See 417.13 for scope and criteria. " * 14),
        ("chapter", "Preface " * 500 + "\n" + section + "\n" + "Appendix " * 200),
    ]
    [(key, _, text)] = rank_evidence("What is the scope of 417.13?", rows, 1)
    assert key == "chapter"
    assert section in text
    assert len(text) <= 3000 and text in dict(rows)[key]


def test_distinct_rules_can_share_a_source_but_keep_their_own_excerpts():
    book = (
        "### Pump inspection\nThe pump inspection is required every 4 months.\n"
        + "Other provisions. " * 340
        + "\n### Pump inspection\nAfter a flood, the pump inspection is due within 3 days."
    )
    hits = rank_evidence("When is a pump inspection due?", [("book", book)], 8)
    assert len(hits) == 2
    assert all(key == "book" and snippet in book for key, _, snippet in hits)
    assert all(any(value in t for _, _, t in hits) for value in ("4 months", "3 days"))


def test_timing_question_prefers_an_explicit_time_window():
    rows = [
        ("directory", "File renewal applications using the renewal applications form."),
        ("rule", "Renewal applications must be filed within 45 calendar days."),
    ]
    assert rank_evidence("When are renewal applications due?", rows, 1)[0][0] == "rule"


def test_negative_constraint_keeps_the_preceding_instruction():
    passage = "### Manual start\nTurn the crank clockwise. " + "Reference. " * 54
    rows = [
        ("summary", "Start the generator with these steps. " * 8),
        (
            "manual",
            "Index " * 600
            + "\n"
            + passage
            + "Start the generator without electricity. "
            + "End. " * 700,
        ),
    ]
    [(key, _, text)] = rank_evidence(
        "How can I start the generator without electricity?", rows, 1
    )
    assert key == "manual" and "Turn the crank" in text


def test_comparison_can_draw_on_separate_entries_but_requires_both():
    rows = [
        ("up", "Upland means the higher area."),
        ("low", "Lowland means the lower area."),
    ]
    query = "Distinguish upland from lowland"
    assert len(rank_evidence(query, rows, 2)) == 2
    assert not rank_evidence(query, rows[:1], 2)


def test_inflections_keep_the_subject_with_its_requirement():
    rows = [
        ("chapter", "License registration requires a notification within 30 days."),
        ("index", "See the index for a notice."),
    ]
    hits = rank_evidence("When do we register and give notice?", rows, 1)
    assert hits and hits[0][0] == "chapter"


def test_common_inflections_retain_literal_prefixes():
    for word in ("reliability", "availability", "portability", "portable"):
        assert rank_evidence(word, [("entry", word)], 1)
    assert rank_evidence("reliability", [("entry", "reliable")], 1)


def test_single_word_glossary_entry_cannot_outrank_the_compound_subject():
    rows = [
        ("other", "Lunar means belonging to the Moon."),
        ("actual", "A lunar eclipse occurs when Earth blocks sunlight."),
    ]
    assert rank_evidence("What is a lunar eclipse?", rows, 1)[0][0] == "actual"


def test_unrelated_decimal_heading_does_not_override_abstention():
    rows = [("book", "### 12.5 Model history\nOverview of the product.")]
    assert not rank_evidence("What does 12.5 percent of an estate mean?", rows, 1)
    assert rank_evidence("What is in section 12.5?", rows, 1)


def test_long_snippet_keeps_the_subject_before_a_later_definition():
    header = "### Pump inspection\n"
    text = (
        header
        + "Record results. " * 26
        + "Pressure means load per area. "
        + "Details. " * 420
    )
    [(key, _, snippet)] = rank_evidence(
        "What is pump inspection pressure?", [("rule", text)], 1
    )
    assert key == "rule" and header in snippet and "Pressure means" in snippet


def test_utf16_budget_preserves_the_match_on_either_edge():
    for text in ("### Topic\n" + "🦋" * 2900, "🦋" * 2900 + "\n### Topic"):
        [(_, _, snippet)] = rank_evidence("Topic", [("entry", text)], 1)
        assert snippet in text and "Topic" in snippet
        assert len(snippet.encode("utf-16-le")) <= 6000


def test_section_number_beats_same_words_in_an_unrelated_introduction():
    query = "What is the subject of section 215 on coastal navigation?"
    rows = [
        (
            "other",
            "Navigation software is a subject of section 2150 on coastal charts.",
        ),
        ("chapter", "### 215 Navigation\nCoastal shipping must keep clear of buoys."),
        ("preface", "The subject of section 22 is a new coastal navigation system."),
    ]
    first = rank_evidence(query, rows, 1)
    assert first[0][0] == "chapter"
    assert first == rank_evidence(query, list(reversed(rows)), 3)[:1]


def test_top_three_include_both_sides_of_a_glossary_comparison():
    rows = [
        ("index", "Brine and vapor. See tables of brine and vapor."),
        ("ref", "Brine and vapor: A review of industrial practice."),
        ("intro", "Brine and vapor: Further reading."),
        ("entry1", "Brine means a solution of salt in water."),
        ("entry2", "Vapor means a substance in the gas phase."),
    ]
    hits = rank_evidence("Distinguish brine from vapor", rows, 3)
    assert {"entry1", "entry2"} <= {key for key, _, _ in hits}


def test_measurement_in_full_excerpt_beats_title_only_mentions():
    query = "What is the temperature limit for wax storage?"
    rule = (
        "Temperature limit for wax storage. "
        + "See detailed instructions. " * 28
        + "Keep the container at 25 °C or below."
    )
    rows = [
        ("a", "Temperature limit for wax storage. See section 15."),
        ("b", "Temperature limit for wax storage. See section 26."),
        ("c", "Temperature limit for wax storage. See section 34."),
        ("d", rule),
    ]
    hits = rank_evidence(query, rows, 8)
    assert hits[0][0] == "d" and hits[0][2] == rule
    assert [score for _, score, _ in hits] == sorted(
        (score for _, score, _ in hits), reverse=True
    )
    assert hits[:3] == rank_evidence(query, rows, 3)


def test_reference_list_cannot_displace_the_instruction_it_cites():
    rows = [
        ("a", "Hydraulic seal inspection. " + "https://doi.org/10.9999/example " * 4),
        ("b", "Hydraulic seal inspection. Check the gasket for cracks."),
    ]
    assert rank_evidence("Hydraulic seal inspection", rows, 1)[0][0] == "b"


def test_title_terms_cannot_outweigh_a_named_function():
    rows = [
        (
            "summary",
            "Solar controller handbook. Basic wiring. Solar controller handbook.",
        ),
        (
            "detail",
            "Solar controller bypass. The bypass routes power around the switch.",
        ),
    ]
    [(key, _, _)] = rank_evidence(
        "In the solar controller handbook, what is the purpose of bypass?", rows, 1
    )
    assert key == "detail"


def test_title_number_prefix_does_not_consume_a_dotted_clause():
    rows = [
        ("other", "### § 241.30 Alternate requirements\nSee 2 CFR 241.3 for details."),
        ("ref", "Limits under 2 CFR 241.3 are discussed in 2 CFR chapter II."),
        ("rule", "### § 241.3 Scope\nProjects must receive written approval."),
    ]
    for query in ("2 CFR 241.3", "What are the requirements under 2 CFR 241.3?"):
        assert rank_evidence(query, rows, 1)[0][0] == "rule"


def test_clarifying_route_and_underscored_setting_are_searchable():
    rows = [
        ("route", "GET /v2/read-status\nReturns job progress."),
        ("generic", "This route returns a response."),
        ("flags", 'EXPORT_USE_PARQUET="true"\nEXPORT_USE_JSON="false"'),
    ]
    assert (
        rank_evidence("What does the read-status route show for my account?", rows, 1)[
            0
        ][0]
        == "route"
    )
    assert (
        rank_evidence(
            "Which configuration switches control parquet and JSON export?", rows, 1
        )[0][0]
        == "flags"
    )
    assert not rank_evidence("read status", [("longer", "readable statuses")], 1)


def test_alternate_terms_retrieve_candidates_without_double_counting():
    assert "promise" in search_terms("Are delivery guarantees enforceable?")
    assert "datetime" in search_terms("Set a cutoff date")
    assert not rank_evidence("Guarantee period", [("one", "Promise and guarantee")], 1)
    rows = [("one", "A promised delivery date must be honored.")]
    assert rank_evidence("Is a delivery guarantee enforceable?", rows, 1)[0][0] == "one"


def test_abbreviation_requires_repeated_expansion_and_preserves_original_text():
    text = (
        "### Backup circuit relay\nA backup circuit relay requires inspection within 15 months. "
        + "Other text. " * 270
        + "The BCR has an inspection label."
    )
    rows = [("other", "The monthly inspection is due within 30 days."), ("guide", text)]
    hits = rank_evidence("When is the BCR inspection due?", rows, 3)
    assert hits[0][0] == "guide" and "15 months" in hits[0][2]
    assert hits == rank_evidence("When is the BCR inspection due?", rows[::-1], 3)
    assert not rank_evidence(
        "BCR inspection",
        [("wrong", "Blue carpet room inspection day. Blue carpet room.")],
        1,
    )


def test_complete_enumeration_outranks_index_and_stays_contiguous():
    items = "\n\n".join(
        f"{letter}. A written statement of the applicable policy."
        for letter in "ABCDEFGHI"
    )
    rule = (
        "R703.4 Emergency procedures. Staff shall distribute the following:\n\n"
        + items
        + "\n\nEXCEPTION: Staff working off site."
    )
    source = (
        "Other information. " * 300
        + "\n\n"
        + rule
        + "\n\n"
        + "Additional details. " * 180
    )
    rows = [
        (
            "index",
            "## R703.4 Emergency procedures\nSee also staff procedures and emergency equipment.",
        ),
        ("chapter", source),
    ]
    hit = rank_evidence(
        "Which staff procedures are required by R703.4 in an emergency?", rows, 1
    )[0]
    assert hit[0] == "chapter" and rule in hit[2] and hit[2] in source
    assert len(hit[2].encode("utf-16-le")) <= 6000


def test_record_fields_are_not_displaced_by_generic_glossaries():
    rule = (
        "(a) Service history. (1) Maintenance records must include the serial number, "
        + "service details, " * 75
        + "and the inspection date."
    )
    rows = [
        (
            "glossary",
            "Maintenance means the work necessary to operate an installation. Records means all documents.",
        ),
        (
            "chapter",
            "Prior chapter. " * 205 + "\n\n" + rule + "\n\n" + "Appendix. " * 310,
        ),
    ]
    hit = rank_evidence(
        "What are the required elements of maintenance records?", rows, 1
    )[0]
    assert rule in hit[2]


def test_generic_matches_do_not_silently_drop_a_named_place():
    rows = [
        ("notice", "State offices require a special vehicle permit for registration."),
        ("index", "List of state offices and vehicle permit forms."),
    ]
    assert not rank_evidence(
        "Which state offices issue vehicle permits in Ontario?", rows, 8
    )
    rows.append(("ontario", "Ontario state offices issue vehicle permits."))
    assert (
        rank_evidence("Which state offices issue vehicle permits in Ontario?", rows, 1)[
            0
        ][0]
        == "ontario"
    )


def test_long_questions_require_more_than_unrelated_terms():
    rows = [
        (
            "other",
            "Phones may be used for company business. A federal rule authorizes this.",
        )
    ]
    assert not rank_evidence(
        "Which federal lodging reimbursement rate covers company business overseas?",
        rows,
        8,
    )
    assert rank_evidence("Which rule allows phones for company business?", rows, 1)


def test_joint_explanation_outranks_discussion_of_single_factor():
    rows = [
        ("guide", "A forecast combines humidity with pressure to estimate storm risk."),
        (
            "glossary",
            "Forecast means a prediction. A forecast may vary with humidity. " * 4,
        ),
    ]
    result = rank_evidence(
        "How does the forecast combine humidity and pressure?", rows, 1
    )
    assert result[0][0] == "guide"


def test_hyphenation_alone_does_not_identify_a_technical_reference():
    rows = [("yard", "Four-wheel baggage carts may be stored in this yard.")]
    assert not rank_evidence(
        "Why do four-wheel drive engines stall during tornadoes?", rows, 1
    )
    assert not rank_evidence(
        "How do I preserve gluten-free truffles on Mars?",
        [("cafe", "A gluten-free menu is available.")],
        1,
    )


def test_short_subjects_cannot_rely_on_broad_synonyms():
    assert not rank_evidence(
        "What is a hospital manager?",
        [("car-park", "A facility manager runs the parking garage.")],
        1,
    )
    assert not rank_evidence(
        "What is wine?", [("clinic", "Alcohol is a disinfectant.")], 1
    )
    assert not rank_evidence(
        "BCR inspection",
        [
            (
                "unrelated",
                "[Source: BCR]\nBlue carpet room inspection day. Blue carpet room.",
            )
        ],
        1,
    )


def test_unrelated_source_cannot_validate_a_missing_local_qualifier():
    rows = [
        ("one", "Texas state offices issue vehicle permits."),
        ("two", "Ontario offers tourism information."),
    ]
    assert not rank_evidence(
        "Which state offices issue vehicle permits in Ontario?", rows, 8
    )
    rows.append(("three", "Ontario state offices issue permits for vehicles."))
    assert [
        key
        for key, _, _ in rank_evidence(
            "Which state offices issue vehicle permits in Ontario?", rows, 8
        )
    ] == ["three"]


def test_a_mandatory_action_is_not_a_list_of_fields():
    assert not rank_evidence(
        "What are the fields of a customer account export CSV for tax returns?",
        [("one", "Customer account names must be verified before closing a card.")],
        8,
    )


def test_unrequested_codes_do_not_outrank_direct_requirements():
    rows = [
        ("reference", "Annual payment (AA.BB): see pricing chapter two."),
        ("requirement", "The annual payment is due within 4 weeks."),
    ]
    assert (
        rank_evidence("When is the annual payment due?", rows, 1)[0][0] == "requirement"
    )


def test_dense_repetition_marks_incomplete_without_inventing_support(monkeypatch):
    from src.core.search import evidence
    from src.core.search.health import partial_search

    monkeypatch.setattr(evidence, "_MAX_MATCHES", 50)
    marker = []
    token = partial_search.set(marker)
    try:
        assert not rank_evidence("2 missing", [("table", "2 " * 200)], 1)
        assert marker == [True]
        marker.clear()
        hits = rank_evidence(
            "2 control", [("first", "2 control"), ("table", "2 " * 200)], 1
        )
        assert hits[0][0] == "first" and marker == [True]
    finally:
        partial_search.reset(token)


def test_requested_list_beats_a_questionnaire_or_unrelated_list():
    rows = [
        ("quiz", "Which tools must a visitor declare at the station? Tools? Visitor?"),
        (
            "other",
            "A visitor must declare tools at the station. The following sites: A, B.",
        ),
        (
            "rule",
            "A visitor must declare the following tools: saws, pliers and cutters at the station.",
        ),
    ]
    assert (
        rank_evidence("Which tools must a visitor declare at the station?", rows, 1)[0][
            0
        ]
        == "rule"
    )


def test_current_deadline_prefers_codified_text_but_history_keeps_its_own_scope():
    rows = [
        (
            "guide",
            "[Source: Archive | guidance]\nPermits must be filed within 20 days.",
        ),
        (
            "rule",
            "[Source: Code of Federal Regulations | annual edition]\nPermits must be filed within 30 days.",
        ),
    ]
    for query, first in [
        ("When are permits filed?", "rule"),
        ("When were permits filed?", "guide"),
    ]:
        assert rank_evidence(query, rows, 1)[0][0] == first
    assert (
        rank_evidence(
            "When are permits filed?",
            [
                (
                    "unrelated",
                    "[Source: CFR annual edition | permits filed]\nYou must call within 30 days.",
                )
            ],
            1,
        )
        == []
    )


def test_metric_and_outcome_preferred_over_isolated_popularity():
    rows = [
        ("counts", "Track weekly views for performance. View counts change daily."),
        (
            "paired",
            "Track weekly views for performance. Compare views against revenue.",
        ),
    ]
    query = "Do weekly views measure performance?"
    assert rank_evidence(query, rows, 1)[0][0] == "paired"


def test_personal_question_prefers_named_service_and_self_check():
    rows = [
        ("generic", "People see the results, people see the listings."),
        ("notice", "People see their listings on Atlas every week."),
        ("guide", "People see their listings on Atlas. Check for yourself."),
    ]
    assert rank_evidence("Can people see me on Atlas?", rows, 1)[0][0] == "guide"


def test_nested_paragraph_keeps_the_first_sibling_and_matched_clause():
    intro = "(c)(1) Standard: Alternate delivery requirements. (i) A warehouse must accept eligible requests."
    rule = intro + " Additional conditions apply." * 7
    rule += "\n\n(ii) A carrier may ask for documentation." + " See instructions." * 41
    rule += " Please include an alternate shipping address or pickup point."
    text = "Preamble. " * 330 + "\n\n" + rule + " Other instructions." * 180
    hit = rank_evidence(
        "Which alternate shipping address can I supply?", [("rule", text)], 1
    )
    excerpt = hit[0][2]
    assert intro in excerpt and "alternate shipping address" in excerpt
    assert excerpt in text and len(excerpt.encode("utf-16-le")) <= 6000


def test_metric_contrast_survives_shortlisting_only_with_supported_context():
    query = "Do weekly views measure performance?"
    rows = [
        (str(i), f"Week {i}. Track weekly views for performance.") for i in range(24)
    ]
    contrast = (
        "explanation",
        "Weekly report. Views do not guarantee paying customers.",
    )
    unrelated = ("aside", "Weekly views. Do not delete the sales ledger.")
    results = rank_evidence(query, rows + [unrelated, contrast], 3)
    assert "explanation" in {r[0] for r in results}
    assert "aside" not in {r[0] for r in results}
    assert rank_evidence(query, [("weak", "Views do not guarantee sales.")], 3) == []
