# test_csw_metrics.py
#
# Covers scripts/get_csw_metrics.py. See CLAUDE.md for the TDD convention these
# tests follow.
#
# Three bugs, found by checking the implementation against the CALCS paper
# (Srivastava & Singh, 2021, "Challenges and Limitations with the Metrics
# Measuring the Complexity of Code-Mixed Text") and the sources it cites:
#
# 1. m_index's final-formula denominator (k - 1) used k = len(set(lids)), which
#    counts "INDEPENDENT" as a language. Barnett et al.'s redistribution step
#    (dividing INDEPENDENT tokens evenly across the *real* languages) happened to
#    use the right divisor already, since len(set(lids)) - 1 == the number of real
#    languages whenever INDEPENDENT is present -- but the *final* formula's (k - 1)
#    should always be (real_k - 1), and instead came out as real_k when
#    INDEPENDENT tokens were present. This halved (2 real languages) or shrank by
#    2/3 (3 real languages) the M-index whenever a trace had any punctuation,
#    numbers, or other INDEPENDENT tokens.
#
# 2. memory() and burstiness() computed the standard deviation of language spans
#    with the *sample* formula (dividing by n-1) inside Goh & Barabási's
#    population-based normalization. For memory specifically, this returns
#    r * (n-2)/(n-1) instead of the Pearson correlation r the paper defines --
#    shrinking memory toward 0 more the fewer spans a trace has.
#
# 3. cmi() and burstiness() crashed (instead of returning the paper's defined
#    values) on an edge case that does occur in real traces: every reasoning
#    "word" is language-independent (e.g. a trace consisting only of math/numbers).
#    cmi's own Eq. 1 defines CMI = 0 when n = u; burstiness has < 2 spans, so it
#    is undefined (NaN), the same as any monolingual trace.
#
# NOTE ON THE CALCS PAPER'S OWN TEST TABLE (Table 2): those expected values are
# NOT used here as ground truth. The paper's own worked examples are internally
# inconsistent with the metrics it cites -- its I-index and burstiness numbers
# only match if "INDEPENDENT" tokens are treated as their own language (contra
# Guzman et al., whom it cites, and contra this codebase's convention of ignoring
# them), and its single-span "monolingual" example reports defined memory/
# burstiness values where those metrics are undefined. Tests below use
# hand-derived expected values under this codebase's own conventions instead.

import math

import numpy as np
import pytest

from get_csw_metrics import cmi, m_index, i_index, burstiness, memory, matrix


# --- m_index: INDEPENDENT-redistribution divisor fix -----------------------

def test_m_index_two_languages_50_50_no_independent_is_1():
    # Unaffected by the bug (no INDEPENDENT tokens): sanity check only.
    assert m_index(["en", "en", "hi", "hi"]) == pytest.approx(1.0)


def test_m_index_single_language_is_0():
    assert m_index(["en", "en", "en"]) == 0
    assert m_index(["INDEPENDENT", "en", "en"]) == 0


def test_m_index_two_languages_with_independent_tokens():
    # 2 real languages (en, hi), 2 INDEPENDENT. Redistributing the 2 INDEPENDENT
    # tokens evenly across the 2 real languages gives each language a count of 3
    # out of 6 total tokens (p=0.5 each) -- a perfectly even split, so M-index
    # should be 1.0 (its maximum), independent of INDEPENDENT tokens being present
    # at all. The buggy version returns 0.5 here (see module docstring point 1).
    lids = ["en", "en", "hi", "hi", "INDEPENDENT", "INDEPENDENT"]
    assert m_index(lids) == pytest.approx(1.0)


def test_m_index_three_languages_with_independent_tokens():
    # 3 real languages (en, hi, sw), each with 3 tokens, plus 3 INDEPENDENT.
    # Redistributing evenly gives each language 4/12 = 1/3 -- again a perfectly
    # even split, so M-index should be 1.0 regardless of k. The buggy version
    # returns 2/3 here.
    lids = ["en"] * 3 + ["hi"] * 3 + ["sw"] * 3 + ["INDEPENDENT"] * 3
    assert m_index(lids) == pytest.approx(1.0)


# --- memory: population (not sample) standard deviation ---------------------

def test_memory_matches_pearson_correlation_of_consecutive_spans():
    # 4 spans of lengths 1, 2, 3, 4 (built from 4 alternating-language tokens
    # so each length forms its own span). Consecutive-span pairs (1,2), (2,3),
    # (3,4) are perfectly linearly related, so memory (a Pearson r) should be
    # exactly 1.0. The sample-SD bug returns r * (n-2)/(n-1) = 1.0 * 2/3 = 0.667.
    lids = (["a"] * 1) + (["b"] * 2) + (["a"] * 3) + (["b"] * 4)
    assert memory(lids) == pytest.approx(1.0)


def test_memory_three_spans_matches_hand_derivation():
    # 3 spans -- the smallest case where memory is defined at all.
    lids = (["a"] * 2) + (["b"] * 5) + (["a"] * 1)
    span_lengths = np.array([2.0, 5.0, 1.0])
    a, b = span_lengths[:-1], span_lengths[1:]
    expected = np.mean((a - a.mean()) * (b - b.mean())) / (a.std() * b.std())
    assert memory(lids) == pytest.approx(expected)


def test_memory_ignores_independent_tokens():
    lids = ["INDEPENDENT"] + (["a"] * 1) + ["INDEPENDENT"] + (["b"] * 2) + (["a"] * 3) + (["b"] * 4)
    assert memory(lids) == pytest.approx(1.0)


# --- burstiness: population (not sample) standard deviation -----------------

def test_burstiness_uses_population_standard_deviation():
    lids = (["a"] * 1) + (["b"] * 2) + (["a"] * 3) + (["b"] * 4)
    span_lengths = np.array([1.0, 2.0, 3.0, 4.0])
    s_r, m_r = span_lengths.std(), span_lengths.mean()  # population std, ddof=0
    expected = (s_r - m_r) / (s_r + m_r)
    assert burstiness(lids) == pytest.approx(expected)


# --- edge case: every token is language-independent -------------------------

def test_cmi_all_independent_tokens_returns_0():
    # Eq. 1: CMI = 0 when n = u (all tokens are language-independent).
    assert cmi(["INDEPENDENT", "INDEPENDENT"]) == 0


def test_burstiness_all_independent_tokens_is_nan_not_a_crash():
    assert math.isnan(burstiness(["INDEPENDENT", "INDEPENDENT"]))


def test_burstiness_empty_input_is_nan_not_a_crash():
    assert math.isnan(burstiness([]))


def test_memory_all_independent_tokens_is_nan():
    assert math.isnan(memory(["INDEPENDENT", "INDEPENDENT", "INDEPENDENT"]))
