# Covers scripts/get_csw_metrics.py.

import math

import numpy as np
import pytest

from get_csw_metrics import cmi, m_index, i_index, burstiness, memory, matrix


def test_m_index_two_languages_50_50_no_independent_is_1():
    assert m_index(["en", "en", "hi", "hi"]) == pytest.approx(1.0)


def test_m_index_single_language_is_0():
    assert m_index(["en", "en", "en"]) == 0
    assert m_index(["INDEPENDENT", "en", "en"]) == 0


def test_m_index_two_languages_with_independent_tokens():
    lids = ["en", "en", "hi", "hi", "INDEPENDENT", "INDEPENDENT"]
    assert m_index(lids) == pytest.approx(1.0)


def test_m_index_three_languages_with_independent_tokens():
    lids = ["en"] * 3 + ["hi"] * 3 + ["sw"] * 3 + ["INDEPENDENT"] * 3
    assert m_index(lids) == pytest.approx(1.0)


def test_memory_matches_pearson_correlation_of_consecutive_spans():
    lids = (["a"] * 1) + (["b"] * 2) + (["a"] * 3) + (["b"] * 4)
    assert memory(lids) == pytest.approx(1.0)


def test_memory_three_spans_matches_hand_derivation():
    lids = (["a"] * 2) + (["b"] * 5) + (["a"] * 1)
    span_lengths = np.array([2.0, 5.0, 1.0])
    a, b = span_lengths[:-1], span_lengths[1:]
    expected = np.mean((a - a.mean()) * (b - b.mean())) / (a.std() * b.std())
    assert memory(lids) == pytest.approx(expected)


def test_memory_ignores_independent_tokens():
    lids = ["INDEPENDENT"] + (["a"] * 1) + ["INDEPENDENT"] + (["b"] * 2) + (["a"] * 3) + (["b"] * 4)
    assert memory(lids) == pytest.approx(1.0)


def test_burstiness_uses_population_standard_deviation():
    lids = (["a"] * 1) + (["b"] * 2) + (["a"] * 3) + (["b"] * 4)
    span_lengths = np.array([1.0, 2.0, 3.0, 4.0])
    s_r, m_r = span_lengths.std(), span_lengths.mean()
    expected = (s_r - m_r) / (s_r + m_r)
    assert burstiness(lids) == pytest.approx(expected)


def test_cmi_all_independent_tokens_returns_0():
    assert cmi(["INDEPENDENT", "INDEPENDENT"]) == 0


def test_burstiness_all_independent_tokens_is_nan_not_a_crash():
    assert math.isnan(burstiness(["INDEPENDENT", "INDEPENDENT"]))


def test_burstiness_empty_input_is_nan_not_a_crash():
    assert math.isnan(burstiness([]))


def test_memory_all_independent_tokens_is_nan():
    assert math.isnan(memory(["INDEPENDENT", "INDEPENDENT", "INDEPENDENT"]))
