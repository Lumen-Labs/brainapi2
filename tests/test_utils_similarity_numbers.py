"""Tests pinning current behaviour of src/utils/similarity/numbers.py."""

import pytest

from src.utils.similarity.numbers import wmean, wsim


def test_wsim_docstring_examples():
    assert wsim(0.25, 0.25) == pytest.approx(0.25**0.75)
    assert round(wsim(0.25, 0.25), 2) == 0.35
    assert round(wsim(0.25, 0.75), 2) == 0.71
    assert round(wsim(0.25, -0.25), 2) == 0.18
    assert round(wsim(0.25, -0.75), 2) == 0.09


def test_wsim_zero_weight_is_identity():
    assert wsim(0.4, 0.0) == pytest.approx(0.4)


def test_wsim_full_weight_returns_one_for_positive_similarity():
    assert wsim(0.4, 1.0) == pytest.approx(1.0)


def test_wsim_boundaries():
    assert wsim(1.0, 0.5) == pytest.approx(1.0)
    assert wsim(0.0, 0.5) == 0.0


def test_wsim_positive_weight_raises_negative_weight_lowers():
    assert wsim(0.5, 0.5) > 0.5
    assert wsim(0.5, -0.5) < 0.5


def test_wmean_empty_returns_zero():
    assert wmean([], 0.5) == 0.0


def test_wmean_single_value_returned_unchanged():
    assert wmean([0.37], 0.9) == 0.37


def test_wmean_two_values_use_half_weight():
    # effective weight for n=2 is weight * 1 / 2
    expected = (0.25 ** (1 - 0.25) + 0.64 ** (1 - 0.25)) / 2
    assert wmean([0.25, 0.64], 0.5) == pytest.approx(expected)


def test_wmean_three_values_only_first_two_are_weighted():
    # effective weight for n=3 is weight * 1 / 3
    eff = 0.9 / 3
    expected = (0.25 ** (1 - eff) + 0.36 ** (1 - eff) + 0.5) / 3
    assert wmean([0.25, 0.36, 0.5], 0.9) == pytest.approx(expected)


def test_wmean_four_values_weight_scales_with_length():
    # effective weight for n=4 is weight * 2 / 4
    eff = 0.6 * 2 / 4
    expected = (0.2 ** (1 - eff) + 0.3 ** (1 - eff) + 0.4 + 0.5) / 4
    assert wmean([0.2, 0.3, 0.4, 0.5], 0.6) == pytest.approx(expected)


def test_wmean_zero_weight_is_plain_mean():
    assert wmean([0.2, 0.4, 0.6], 0.0) == pytest.approx(0.4)
