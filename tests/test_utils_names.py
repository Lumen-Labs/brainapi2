"""Tests pinning current behaviour of src/utils/nlp/names.py."""

import pytest

from src.utils.nlp.names import (
    find_most_similar_names,
    labels_similarity,
    levenshtein_similarity,
    most_similar_name_with_labels_or_none,
)


def test_levenshtein_similarity_identical_and_disjoint():
    assert levenshtein_similarity("alice", "alice") == 1.0
    assert levenshtein_similarity("abc", "xyz") == 0.0


def test_levenshtein_similarity_empty_strings():
    assert levenshtein_similarity("", "") == 1.0
    assert levenshtein_similarity("", "abc") == 0.0


def test_levenshtein_similarity_partial_match_is_between_zero_and_one():
    score = levenshtein_similarity("kitten", "sitting")
    assert 0.0 < score < 1.0


def test_labels_similarity_both_empty_is_one():
    assert labels_similarity([], []) == 1.0


def test_labels_similarity_one_empty_is_zero():
    assert labels_similarity(["A"], []) == 0.0
    assert labels_similarity([], ["A"]) == 0.0


def test_labels_similarity_is_jaccard():
    assert labels_similarity(["A", "B"], ["B", "C"]) == pytest.approx(1 / 3)
    assert labels_similarity(["A", "B"], ["A", "B"]) == 1.0
    assert labels_similarity(["A"], ["B"]) == 0.0


def test_labels_similarity_ignores_duplicates_and_order():
    assert labels_similarity(["A", "A", "B"], ["B", "A"]) == 1.0


def test_find_most_similar_names_no_candidates():
    assert find_most_similar_names("alice", [], ["Person"], []) == (None, 0)


def test_find_most_similar_names_picks_best_and_applies_weights():
    names = ["bob", "alice"]
    labels = [["Person"], ["Person"]]
    best, score = find_most_similar_names("alice", names, ["Person"], labels)
    assert best == "alice"
    assert score == pytest.approx(1.0 * 0.6 + 1.0 * 0.4)


def test_find_most_similar_names_label_overlap_contributes_forty_percent():
    best, score = find_most_similar_names("abc", ["abc"], ["X"], [["Y"]])
    assert best == "abc"
    assert score == pytest.approx(0.6)


def test_find_most_similar_names_zero_similarity_returns_none():
    assert find_most_similar_names("abc", ["xyz"], ["X"], [["Y"]]) == (None, 0)


def test_find_most_similar_names_tie_keeps_first_candidate():
    best, _ = find_most_similar_names(
        "abc", ["abc", "abc"], ["L"], [["L"], ["L"]]
    )
    assert best == "abc"
    first, _ = find_most_similar_names("ab", ["ac", "ad"], [], [[], []])
    assert first == "ac"


def test_find_most_similar_names_stops_at_shorter_of_names_and_labels():
    best, _ = find_most_similar_names("b", ["a", "b"], [], [[]])
    assert best == "a"


def test_most_similar_name_returns_match_above_threshold():
    result = most_similar_name_with_labels_or_none(
        "alice", ["bob", "alice"], ["Person"], [["Person"], ["Person"]]
    )
    assert result == "alice"


def test_most_similar_name_returns_none_below_threshold():
    result = most_similar_name_with_labels_or_none(
        "alice", ["zzzzz"], ["Person"], [["Other"]]
    )
    assert result is None


def test_most_similar_name_threshold_is_strictly_greater_than_075():
    # Identical name (0.6) + labels Jaccard 3/4 (0.4 * 0.75 = 0.3) -> 0.9, above.
    above = most_similar_name_with_labels_or_none(
        "abc", ["abc"], ["A", "B", "C"], [["A", "B", "C", "D"]]
    )
    assert above == "abc"
    # Exactly 0.75 is not enough: name 1.0*0.6 + labels 0.375*0.4 = 0.75.
    _, score = find_most_similar_names(
        "abc", ["abc"], ["A", "B", "C"], [["A", "B", "C", "D", "E", "F", "G", "H"]]
    )
    assert score == pytest.approx(0.75)
    at_threshold = most_similar_name_with_labels_or_none(
        "abc", ["abc"], ["A", "B", "C"], [["A", "B", "C", "D", "E", "F", "G", "H"]]
    )
    assert at_threshold is None


def test_most_similar_name_no_candidates_is_none():
    assert most_similar_name_with_labels_or_none("a", [], [], []) is None
