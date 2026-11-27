# get_csw_metrics.py
# Usage: python scripts/get_csw_metrics.py <input> 
import argparse
import json
import os
import numpy as np
import re
import string
import tqdm

def cmi(lids: list) ->  float:
    lang_counts = {}
    for lid in lids:
        if lid not in lang_counts:
            lang_counts[lid] = 0
        lang_counts[lid] += 1

    u = 0

    if "INDEPENDENT" in lang_counts:
        u = lang_counts["INDEPENDENT"]
        del lang_counts["INDEPENDENT"]

    # Eq. 1 (Das and Gambäck, 2014): CMI = 0 when n = u, i.e. every token is
    # language-independent. lang_counts is empty in that case.
    if not lang_counts:
        return 0.0

    max_lang_count = max(lang_counts.values())
    cmi_value = 100 * (1 - (max_lang_count / (len(lids) - u)))

    return cmi_value

def m_index(lids: list) -> float:
    """
    p_j: proportion of words that are in language j
    k: number of (real, non-INDEPENDENT) languages
    """

    k = len(set(lid for lid in lids if lid != "INDEPENDENT"))

    if k <= 1:
        return 0.0

    lang_counts = {}
    for lid in lids:
        if lid not in lang_counts:
            lang_counts[lid] = 0
        lang_counts[lid] += 1

    # Evenly distribute INDEPENDENT tokens across the k real languages
    # (Barnett et al.'s suggestion).
    indep_toks = lang_counts.get("INDEPENDENT", 0)
    if indep_toks > 0:
        for lang in lang_counts:
            if lang != "INDEPENDENT":
                lang_counts[lang] += indep_toks / k
        del lang_counts["INDEPENDENT"]

    sum_pj_squared = sum((count / len(lids)) ** 2 for count in lang_counts.values())

    m_index_value = (1 - sum_pj_squared) / ((k - 1) * sum_pj_squared)

    return m_index_value

def i_index(lids: list) -> float:
    # as suggested by Guzman et al., ignore language-independent tags
    lids = [lid for lid in lids if lid != "INDEPENDENT"]

    # n: number of tokens
    n = len(lids)
    
    if n <= 1:
        return 0
    
    # s: number of language switches
    s = sum(1 for i in range(1, n) if lids[i] != lids[i-1])
    
    i_index_value = s / (n - 1)
    
    return i_index_value

def burstiness(lids: list) -> float:
    # as suggested by Guzman et al., ignore language-independent tags
    lids = [lid for lid in lids if lid != "INDEPENDENT"]
    
    # s_r = s.d. of language spans
    # m_r = mean of language spans
    
    # calculate language spans
    # "span" = sequence of consecutive tokens in same language
    spans = []
    current_span = []
    for lid in lids:
        if not current_span or lid == current_span[-1]:
            current_span.append(lid)
        else:
            spans.append(current_span)
            current_span = [lid]
    if current_span:
        spans.append(current_span)

    # calculate s_r and m_r
    span_lengths = [len(span) for span in spans]

    # <= 1 (not == 1): also covers the empty-input case (0 spans), which
    # previously fell through to a ZeroDivisionError in the mean below instead
    # of returning the NaN that an undefined/monolingual burstiness should be.
    if len(span_lengths) <= 1:
        return np.nan

    m_r = sum(span_lengths) / len(span_lengths)
    # Population standard deviation (divide by n, not n-1): Goh & Barabási's
    # burstiness/memory formulas are defined over the population of spans, not
    # a sample drawn from some larger population.
    s_r = (sum((x - m_r) ** 2 for x in span_lengths) / len(span_lengths)) ** 0.5

    burstiness_value = (s_r - m_r) / (s_r + m_r)

    return burstiness_value

def parse_lid(lid_str: str):
    lines = lid_str.split("\n")
    words = []
    lids = []
    non_word = []
    
    print(f"Parsing LID string with {len(lines)} lines")
    bad_lines = 0
    for line in lines:
        if len(line.strip()) != 0:
            pattern = r"\[\s*([^|\]\s]+)\s*\|\s*([^|\]\s]+)\s*\]"
            
            matches = re.findall(pattern, line.strip())
            
            for match in matches:
                if match[0] not in string.punctuation:
                    words.append(match[0])
                    lids.append(match[1])
                else:
                    non_word.append(match[0])
        
    print(f"Skipped {bad_lines / len(lines) * 100:.2f}% lines during LID parsing")
    return words, lids, non_word

def matrix(lids: list[str]) -> dict:
    lids = [lid for lid in lids if lid != "INDEPENDENT"]

    if not lids:
        return {"top_languages": [], "max_count": 0}

    lang_counts = {}
    for lid in lids:
        lang_counts[lid] = lang_counts.get(lid, 0) + 1

    max_count = max(lang_counts.values())
    top = [lang for lang, count in lang_counts.items() if count == max_count]

    return {
        "top_languages": top,
        "max_count": max_count
    }
    
def memory(lids: list) -> float:
    # as suggested by Guzman et al., ignore language-independent tags
    lids = [lid for lid in lids if lid != "INDEPENDENT"]
    
    # n = number of language spans
    # t = a given language span
    # s1, m1 = s.d. and mean of language spans excluding the last
    # s2, m2 = s.d. and mean of language spans excluding the first

    spans = []
    current_span = []
    for lid in lids:
        if not current_span or lid == current_span[-1]:
            current_span.append(lid)
        else:
            spans.append(current_span)
            current_span = [lid]
    if current_span:
        spans.append(current_span)

    # calculate s_r and m_r
    span_lengths = [len(span) for span in spans]
    
    n = len(span_lengths)
    
    if n <= 2:
        return np.nan
    
    m1 = sum(span_lengths[:-1]) / (n - 1)
    m2 = sum(span_lengths[1:]) / (n - 1)

    # Population standard deviation (divide by count, not count-1): with the
    # sample-SD divisor this returned r * (n-2)/(n-1) instead of the Pearson
    # correlation of consecutive span lengths that Eq. 6 defines -- shrinking
    # memory toward 0 more the fewer spans a trace has.
    s1 = (sum((x - m1) ** 2 for x in span_lengths[:-1]) / len(span_lengths[:-1])) ** 0.5
    s2 = (sum((x - m2) ** 2 for x in span_lengths[1:]) / len(span_lengths[1:])) ** 0.5

    if s1 * s2 == 0:
        return np.nan
    
    summand = 0
    for i in range(0, n - 1):
        summand += (span_lengths[i] - m1) * (span_lengths[i+1] - m2) / (s1 * s2)
        
    memory = (1 / (n - 1)) * summand

    return memory

# NOTE: this module used to end with a TESTS list of worked Hinglish examples
# from the CALCS paper (Srivastava & Singh, 2021) and a main() that printed each
# metric next to that paper's reported value, for manual comparison. Real
# regression tests, with expected values derived independently of that paper
# (whose own worked examples are internally inconsistent -- see
# tests/test_csw_metrics.py's module docstring), now live in
# tests/test_csw_metrics.py.