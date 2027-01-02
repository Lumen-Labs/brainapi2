"""Tests for the entity name threshold study."""

# pylint: disable=missing-function-docstring

import json
from collections import Counter

import pytest

from scripts.studies.entity_name_thresholds import (
    CURRENT_SETTINGS,
    DEFAULT_PAIRS,
    DEFAULT_SEED,
    NAME_WEIGHTS,
    THRESHOLDS,
    Metrics,
    accept_everything,
    build_report,
    choose_best,
    evaluate,
    evaluate_by_category,
    find_errors,
    load_pairs,
    split_pairs,
    sweep,
)
from src.utils.nlp.names import most_similar_name_with_labels_or_none


def make_pair(name_a, name_b, same, category="test", labels=("X", "X")):
    return {
        "name_a": name_a,
        "name_b": name_b,
        "labels_a": [labels[0]],
        "labels_b": [labels[1]],
        "same_entity": same,
        "category": category,
    }


# Scores at name weight 0.6: 0.85, 0.55, 0.88 and 0.60.
FALSE_POSITIVE = make_pair("Iran", "Iraq", False, "lookalike")
FALSE_NEGATIVE = make_pair("USA", "United States", True, "alias")
TRUE_POSITIVE = make_pair("Apple", "apple", True, "alias")
TRUE_NEGATIVE = make_pair("Apple", "Apple", False, "lookalike", ("Company", "Fruit"))
PAIRS = [FALSE_POSITIVE, FALSE_NEGATIVE, TRUE_POSITIVE, TRUE_NEGATIVE]


def test_metrics_match_hand_calculation():
    metrics = Metrics(tp=6, fp=2, fn=4, tn=8)
    assert metrics.total == 20
    assert metrics.precision == pytest.approx(0.75)
    assert metrics.recall == pytest.approx(0.6)
    assert metrics.f1 == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))


def test_metrics_are_undefined_without_a_denominator():
    only_different = Metrics(fp=1, tn=3)
    assert only_different.precision == 0
    assert only_different.recall is None
    assert only_different.f1 is None
    nothing_accepted = Metrics(fn=2)
    assert nothing_accepted.precision is None
    assert nothing_accepted.recall == 0
    assert nothing_accepted.f1 == 0


def test_evaluate_counts_each_outcome():
    assert evaluate(PAIRS, 0.6, 0.75) == Metrics(tp=1, fp=1, fn=1, tn=1)
    assert find_errors(PAIRS, 0.6, 0.75) == [FALSE_POSITIVE, FALSE_NEGATIVE]
    assert evaluate_by_category(PAIRS, 0.6, 0.75) == {
        "alias": Metrics(tp=1, fn=1),
        "lookalike": Metrics(fp=1, tn=1),
    }


def test_accept_everything_baseline():
    assert accept_everything(PAIRS) == Metrics(tp=2, fp=2)


def test_score_equal_to_threshold_is_rejected():
    # Iran / Iraq has a Levenshtein ratio of exactly 0.75.
    assert evaluate([FALSE_POSITIVE], 1.0, 0.75) == Metrics(tn=1)
    assert evaluate([FALSE_POSITIVE], 1.0, 0.70) == Metrics(fp=1)


def test_current_settings_agree_with_names_module():
    for pair in load_pairs(DEFAULT_PAIRS):
        product_answer = most_similar_name_with_labels_or_none(
            pair["name_a"], [pair["name_b"]], pair["labels_a"], [pair["labels_b"]]
        )
        metrics = evaluate([pair], *CURRENT_SETTINGS)
        assert (product_answer is not None) == bool(metrics.tp + metrics.fp), pair


def test_sweep_covers_the_requested_grid():
    assert NAME_WEIGHTS == [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    assert THRESHOLDS == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    results = sweep(PAIRS)
    assert len(results) == 110
    assert CURRENT_SETTINGS in results


def test_choose_best_uses_f1_then_precision_then_distance():
    good = Metrics(tp=8, fp=2, fn=2)
    worse = Metrics(tp=5, fp=5, fn=5)
    assert choose_best({(0.6, 0.75): worse, (1.0, 0.5): good}) == (1.0, 0.5)
    # Same F1 (0.8), but the second one has the higher precision.
    precise = Metrics(tp=8, fp=1, fn=3)
    assert choose_best({(0.6, 0.75): good, (1.0, 0.5): precise}) == (1.0, 0.5)
    assert choose_best({(1.0, 0.5): good, (0.6, 0.8): good}) == (0.6, 0.8)


def test_split_is_reproducible_balanced_and_complete():
    pairs = load_pairs(DEFAULT_PAIRS)
    dev, held_out = split_pairs(pairs, DEFAULT_SEED)
    assert (dev, held_out) == split_pairs(pairs, DEFAULT_SEED)
    assert dev != split_pairs(pairs, DEFAULT_SEED + 1)[0]
    as_text = [json.dumps(pair) for pair in dev + held_out]
    assert sorted(as_text) == sorted(json.dumps(pair) for pair in pairs)
    dev_counts = Counter(pair["category"] for pair in dev)
    held_out_counts = Counter(pair["category"] for pair in held_out)
    assert dev_counts.keys() == held_out_counts.keys()
    for category, count in dev_counts.items():
        assert abs(count - held_out_counts[category]) <= 1


def test_load_pairs_rejects_bad_rows(tmp_path):
    path = tmp_path / "pairs.jsonl"
    swapped = {
        **TRUE_POSITIVE,
        "name_a": TRUE_POSITIVE["name_b"],
        "name_b": TRUE_POSITIVE["name_a"],
    }
    path.write_text(f"{json.dumps(TRUE_POSITIVE)}\n{json.dumps(swapped)}\n", "utf-8")
    with pytest.raises(ValueError, match="line 2: repeated pair"):
        load_pairs(path)
    path.write_text(json.dumps({**TRUE_POSITIVE, "same_entity": "yes"}), "utf-8")
    with pytest.raises(ValueError, match="line 1: same_entity must be bool"):
        load_pairs(path)


def test_dataset_meets_the_study_protocol():
    pairs = load_pairs(DEFAULT_PAIRS)
    counts = Counter(pair["category"] for pair in pairs)
    different = [pair for pair in pairs if not pair["same_entity"]]
    assert len(pairs) >= 200
    assert len(different) / len(pairs) >= 0.4
    assert counts["similar_name_different_entity"] >= 30
    assert {
        "case_punctuation",
        "abbreviation",
        "word_order",
        "accents",
        "typo",
        "similar_name_different_entity",
    } <= counts.keys()


def test_report_is_deterministic_and_shows_current_settings():
    pairs = load_pairs(DEFAULT_PAIRS)
    report = build_report(pairs, DEFAULT_SEED)
    assert report == build_report(pairs, DEFAULT_SEED)
    assert "| held-out, current |" in report
    assert "| held-out, best on dev |" in report
    assert "| 0.6, 0.75 (current) |" in report
