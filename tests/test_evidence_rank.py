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
