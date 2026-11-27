# test_answer_parsing.py
#
# Tests for scripts/answer_parsing.py: the dependency-free primitives shared by
# the Global PIQA parser (scripts/global_piqa_prompts.py) and the Global MMLU
# parser (scripts/annotate_accuracy.py). Like global_piqa_prompts.py, this
# module only imports re/unicodedata/functools, so it's importable directly
# under conftest.py without annotate_accuracy.py's load_dataset-at-import-time
# problem.
import math

import pytest


# --- Global MMLU letter parsing ----------------------------------------------

def test_boxed_letter_wins_over_no_other_signal():
    from answer_parsing import parse_mmlu_letter

    assert parse_mmlu_letter(r"\boxed{C}") == "C"


def test_parenthesized_letter_is_accepted():
    from answer_parsing import parse_mmlu_letter

    assert parse_mmlu_letter("(B) something else on this line") == "B"


def test_cyrillic_lookalike_letters_are_remapped_to_latin():
    from answer_parsing import parse_mmlu_letter

    # "\u0410" and "\u0414" are Cyrillic А and Д, which look identical to Latin
    # A and D but are different codepoints -- a plausible OCR-style artifact.
    assert parse_mmlu_letter("\\boxed{\u0410}") == "A"
    assert parse_mmlu_letter("\\boxed{\u0414}") == "D"


def test_last_boxed_or_paren_match_wins():
    from answer_parsing import parse_mmlu_letter

    assert parse_mmlu_letter(r"\boxed{A} ... on reflection, \boxed{C}") == "C"


def test_no_longer_grabs_a_bare_standalone_capital_letter():
    # This is the flagship regression: the removed bare \b([A-J])\b alternative
    # used to parse "I" out of ordinary prose, at barely-above-chance accuracy
    # (32.6% over 3,087 rows measured against real generations; chance is 25%).
    from answer_parsing import parse_mmlu_letter

    assert parse_mmlu_letter("I think the options are unclear.") is None
    assert parse_mmlu_letter("A large number of possibilities exist here.") is None


def test_english_answer_announcing_phrases_are_accepted():
    from answer_parsing import parse_mmlu_letter

    assert parse_mmlu_letter("The answer is **C**.") == "C"
    assert parse_mmlu_letter("Final Answer: D") == "D"
    assert parse_mmlu_letter("**Answer: C**") == "C"


@pytest.mark.parametrize("language,text,expected", [
    ("am", "**የመጨረሻ መልስ:** B", "B"),
    ("te", "**సమాధానం:** A", "A"),
    ("sw", "Jibu: C", "C"),
])
def test_native_answer_nouns_are_accepted_per_language(language, text, expected):
    from answer_parsing import parse_mmlu_letter

    assert parse_mmlu_letter(text, language=language) == expected


def test_extract_boxed_is_brace_depth_aware():
    from answer_parsing import extract_boxed

    assert extract_boxed(r"\boxed{\text{Momentum}}") == r"\text{Momentum}"
    assert extract_boxed("no boxed answer here") is None


# --- Global MMLU exact-text fallback (tier 3) --------------------------------

def test_mmlu_text_match_recovers_a_boxed_option_stated_as_text():
    from answer_parsing import mmlu_text_match_letter

    options = {"A": "Uongo, Kweli", "B": "Benar, Salah", "C": "Eziokwu, Eziokwu", "D": "foo"}
    assert mmlu_text_match_letter(r"\boxed{Eziokwu, Eziokwu}", options) == "C"


def test_mmlu_text_match_works_without_boxed_too():
    # This is the new behavior: previously match_global_mmlu_answer_text only
    # ever looked inside a \boxed{...} span.
    from answer_parsing import mmlu_text_match_letter

    options = {"A": "The mitochondria", "B": "The nucleus", "C": "The ribosome", "D": "The Golgi apparatus"}
    assert mmlu_text_match_letter("I believe the answer is The nucleus", options) is None  # not an EXACT match
    assert mmlu_text_match_letter("The nucleus", options) == "B"


def test_mmlu_text_match_tolerates_latex_spacing_differences():
    from answer_parsing import mmlu_text_match_letter

    options = {"A": "4Z, 2+4Z", "B": "something else"}
    assert mmlu_text_match_letter(r"\boxed{4\mathbb{Z}, 2+4\mathbb{Z}}", options) == "A"


def test_mmlu_text_match_returns_none_for_unrelated_prose():
    from answer_parsing import mmlu_text_match_letter

    options = {"A": "Uongo, Kweli", "B": "Benar, Salah"}
    assert mmlu_text_match_letter("Some unrelated prose that matches nothing at all.", options) is None


def test_mmlu_text_match_returns_none_when_no_option_text_is_available():
    # The bug this guards: the old match_global_mmlu_answer_text left
    # answer_text == "" whenever `reference` wasn't exactly "A"/"B"/"C"/"D",
    # and "" in cleaned was always True, silently grading every such row correct.
    from answer_parsing import mmlu_text_match_letter

    options = {"A": "", "B": None}
    assert mmlu_text_match_letter(r"\boxed{anything}", options) is None


# --- generic exact option-text matching --------------------------------------

def test_match_exact_option_text_requires_full_equality_not_substring():
    from answer_parsing import match_exact_option_text

    options = {"A": "correct", "B": "incorrect"}
    assert match_exact_option_text("this is definitely correct", options) is None


def test_match_exact_option_text_matches_the_tail_after_a_marker_colon():
    from answer_parsing import match_exact_option_text

    options = {"A": "Kò rí bẹ́ẹ̀", "B": "Kò tọ́"}
    assert match_exact_option_text("Ìdáhùn tí ó dára jùlọ ni: Kò tọ́", options) == "B"


def test_match_exact_option_text_tolerates_missing_diacritics():
    from answer_parsing import match_exact_option_text

    options = {"A": "Kò rí bẹ́ẹ̀", "B": "Kò tọ́"}
    assert match_exact_option_text("Ko to", options) == "B"


def test_match_exact_option_text_is_none_when_both_options_match():
    from answer_parsing import match_exact_option_text

    options = {"A": "same text", "B": "same text"}
    assert match_exact_option_text("same text", options) is None


def test_match_exact_option_text_is_none_for_an_empty_answer():
    from answer_parsing import match_exact_option_text

    assert match_exact_option_text("", {"A": "x", "B": "y"}) is None
    assert match_exact_option_text(None, {"A": "x", "B": "y"}) is None


# --- LaTeX normalization ------------------------------------------------------

def test_blackboard_bold_variants_all_normalize_the_same():
    from answer_parsing import normalize_latex_answer

    assert normalize_latex_answer(r"\Bbb{Z}") == normalize_latex_answer(r"\mathbb{Z}") == "z"
    assert normalize_latex_answer(r"4\mathbb{Z}") == normalize_latex_answer("4Z") == "4z"


def test_latex_spacing_commands_become_a_single_space_not_a_comma():
    from answer_parsing import normalize_latex_answer

    # The version this replaces turned "\," into ",", so "594\,\text{Hz}"
    # cleaned to "594,Hz" instead of "594 Hz".
    assert normalize_latex_answer(r"594\,\text{Hz}") == normalize_latex_answer("594 Hz") == "594 hz"


def test_digit_grouping_commas_and_thin_spaces_do_not_block_a_match():
    from answer_parsing import normalize_latex_answer

    assert normalize_latex_answer(r"30\,000") == normalize_latex_answer("30,000") == "30000"


def test_escaped_dollar_sign_is_unescaped():
    # The pattern this replaces, r"\\$" in scripts/annotate_accuracy.py, is an
    # end-of-string anchor ("backslash at end of string"), not an escaped
    # dollar sign, so it never actually fired.
    from answer_parsing import normalize_latex_answer

    assert normalize_latex_answer(r"\$5") == normalize_latex_answer("$5") == "$5"


def test_text_and_frac_commands_reduce_to_their_contents():
    from answer_parsing import normalize_latex_answer

    assert normalize_latex_answer(r"\text{Momentum}") == "momentum"
    assert normalize_latex_answer(r"\frac{1}{2}") == "1/2"


# --- classify_parse_failure ---------------------------------------------------

def test_bare_think_tag_is_classified_as_no_thinking_terminator():
    from answer_parsing import classify_parse_failure

    content = "<think>the model got cut off mid-reasoning and never closed the tag"
    answer = content  # get_answer's </think> split found nothing, so answer == content
    assert classify_parse_failure(content, answer, "Qwen/Qwen3-8B") == "no_thinking_terminator"


def test_a_closed_thinking_block_with_no_marker_is_no_marker():
    from answer_parsing import classify_parse_failure

    content = "<think>reasoning here</think>Ọnọdụ:"
    assert classify_parse_failure(content, "Ọnọdụ:", "Qwen/Qwen3-8B") == "no_marker"


def test_degenerate_repetition_is_classified_as_repetition():
    from answer_parsing import classify_parse_failure

    content = "<think>...</think>" + ("kwa kufikiria na kufikiria " * 60)
    answer = ("kwa kufikiria na kufikiria " * 60).strip()
    assert classify_parse_failure(content, answer, "deepseek-ai/DeepSeek-R1-Distill-Llama-8B") == "repetition"


def test_a_refusal_is_classified_as_refusal():
    from answer_parsing import classify_parse_failure

    content = "<think>...</think>The correct answer is either A or B."
    answer = "The correct answer is either A or B."
    assert classify_parse_failure(content, answer, "microsoft/Phi-4-reasoning") == "refusal"


def test_empty_answer_is_classified_as_empty():
    from answer_parsing import classify_parse_failure

    assert classify_parse_failure("<think>...</think>", "", "Qwen/Qwen3-8B") == "empty"


def test_a_model_with_no_known_terminator_is_never_misclassified_as_truncated():
    from answer_parsing import classify_parse_failure

    assert classify_parse_failure("some content", "Ọnọdụ:", "some-unlisted-model") == "no_marker"


# --- fold() and build_marker_pattern -----------------------------------------

def test_fold_strips_tone_marks_and_subdots_and_casefolds():
    from answer_parsing import fold

    assert fold("Ìdáhùn") == fold("Idahun") == "idahun"
    assert fold("Azịza") == fold("Aziza") == "aziza"
    assert fold("THE BEST ANSWER IS") == "the best answer is"


def test_build_marker_pattern_tolerates_bold_and_an_optional_colon():
    import re

    from answer_parsing import build_marker_pattern, fold

    pattern = re.compile(build_marker_pattern("Jibu bora ni"))
    assert pattern.search(fold("Jibu bora ni: **A**")).group(1) == "a"
    assert pattern.search(fold("Jibu bora ni **B**")).group(1) == "b"


def test_build_marker_pattern_still_requires_a_letter_boundary():
    import re

    from answer_parsing import build_marker_pattern, fold

    pattern = re.compile(build_marker_pattern("The best answer is"))
    assert pattern.search(fold("The best answer is: Apple")) is None


# --- MMLU ProX Lite letter parsing (taxonomy re-score) -------------------------

def test_mmlu_prox_arabic_suffix_parses():
    from answer_parsing import parse_mmlu_prox_letter

    assert parse_mmlu_prox_letter("\n\nالإجابة هي (C).", "ar") == "C"


def test_mmlu_prox_thai_suffix_with_markdown_parses():
    from answer_parsing import parse_mmlu_prox_letter

    assert parse_mmlu_prox_letter("\n\n**คำตอบคือ (J)**", "th") == "J"


def test_mmlu_prox_last_match_wins_over_restated_instruction():
    from answer_parsing import parse_mmlu_prox_letter

    text = 'finish your answer with "the answer is (X)"... so the answer is (A). Wait, the answer is (D).'
    assert parse_mmlu_prox_letter(text, "en") == "D"


def test_mmlu_prox_is_case_insensitive_and_parentheses_optional():
    from answer_parsing import parse_mmlu_prox_letter

    assert parse_mmlu_prox_letter("The answer is B", "en") == "B"
    assert parse_mmlu_prox_letter("la réponse est (e)", "fr") == "E"


def test_mmlu_prox_tolerates_missing_space_before_letter():
    from answer_parsing import parse_mmlu_prox_letter

    assert parse_mmlu_prox_letter("答案是(G)", "zh") == "G"


def test_mmlu_prox_no_suffix_returns_none():
    from answer_parsing import parse_mmlu_prox_letter

    assert parse_mmlu_prox_letter("I think it's (C) but the options are unclear.", "en") is None
    assert parse_mmlu_prox_letter("", "ar") is None


def test_mmlu_prox_letter_outside_a_to_j_is_not_accepted():
    from answer_parsing import parse_mmlu_prox_letter

    assert parse_mmlu_prox_letter("the answer is (K)", "en") is None


def test_mmlu_prox_suffixes_match_annotate_accuracy_lang_libs():
    # annotate_accuracy.py can't be imported under conftest (load_dataset at import
    # time), so compare against its source text.
    import ast
    import os
    import re

    from answer_parsing import MMLU_PROX_ANSWER_SUFFIXES

    src_path = os.path.join(os.path.dirname(__file__), "..", "scripts", "annotate_accuracy.py")
    src = open(src_path, encoding="utf-8").read()
    libs = ast.literal_eval(re.search(r"MMLU_PROX_LANG_LIBS = (\{.*?\n\})", src, re.S).group(1))
    assert MMLU_PROX_ANSWER_SUFFIXES == {lang: parts[-1] for lang, parts in libs.items()}


# --- Global MMLU letter parsing, v2 (paper rescoring) --------------------------
#
# parse_mmlu_letter_v2 is a NEW function used only by the rescoring scripts
# (scripts/rescore_global_mmlu.py, scripts/rescore_taxonomy_correctness.py).
# parse_mmlu_letter itself must not change: SFT curation calls it. Cases below are
# taken from real disagreements between the old bare-letter parser and
# parse_mmlu_letter on the Section 4 generations.

_V2_OPTIONS = {"A": "186 pm", "B": "Orde kedua", "C": "345.0 MHz", "D": "1024 bait"}


@pytest.mark.parametrize("text,expected", [
    (r"Jawapan Akhir" "\n\n$$\n" r"\boxed{\text{C}}" "\n$$", ("C", "boxed")),
    (r"\boxed{\textbf{B}}", ("B", "boxed")),
    (r"\boxed{\mathrm{D}}", ("D", "boxed")),
    (r"\boxed{(A)}", ("A", "boxed")),
    (r"\boxed{\text{(A)}}", ("A", "boxed")),
    (r"\boxed{ C }", ("C", "boxed")),
    ("\\boxed{\u0410}", ("A", "boxed")),
])
def test_v2_boxed_letter_is_unwrapped(text, expected):
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2(text) == expected


@pytest.mark.parametrize("text,letter", [
    (r"\boxed{A. separuh ketinggian anda}", "A"),
    (r"\boxed{C) ìdúróṣinṣin}", "C"),
    (r"\boxed{(B) the nucleus}", "B"),
    (r"\boxed{D \text{ (Arthrocentesis)}}", "D"),
    (r"\boxed{\text{B: the nucleus}}", "B"),
])
def test_v2_boxed_letter_followed_by_its_text(text, letter):
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2(text) == (letter, "boxed")


@pytest.mark.parametrize("text", [
    r"The correct statements are (C) and (D). \boxed{C, D}",
    r"\boxed{B, C, D}",
    r"\boxed{C D}",
    r"\boxed{B \text{ dan } C}",
    r"\boxed{B,C}",
    r"\boxed{A and B}",
])
def test_v2_several_boxed_letters_are_unparsed(text):
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2(text, "ms", _V2_OPTIONS) == (None, "boxed_unparsed")


def test_v2_empty_box_is_unparsed_even_with_echoed_options():
    # An echoed instruction: "(D) ... put your final answer in \boxed{}". The echoed
    # option list must not be read as an answer.
    from answer_parsing import parse_mmlu_letter_v2

    text = "(A) one\n(B) two\n(D) four\n\nBiko tinye azịza ikpeazụ gị n'ime \\boxed{}."
    assert parse_mmlu_letter_v2(text, "ig", _V2_OPTIONS) == (None, "boxed_unparsed")


def test_v2_boxed_option_text_is_matched_against_the_last_box():
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2(r"Jadi, jawaban akhir adalah: \boxed{Orde\ kedua}", "id", _V2_OPTIONS) == ("B", "boxed_text")
    assert parse_mmlu_letter_v2(r"\boxed{345.0\ \text{MHz}}.", "ms", _V2_OPTIONS) == ("C", "boxed_text")
    # first box matches option A, last box matches option C: the last one decides
    assert parse_mmlu_letter_v2(r"\boxed{186 pm} ... \boxed{345.0 MHz}", "ms", _V2_OPTIONS) == ("C", "boxed_text")


def test_v2_stray_paren_letter_does_not_override_a_text_box():
    # parse_mmlu_letter returns D here (the "(D)" in the explanation); the model
    # answered with option C's text.
    from answer_parsing import parse_mmlu_letter, parse_mmlu_letter_v2

    text = r"(D) talks about something else. \boxed{345.0 MHz}"
    assert parse_mmlu_letter(text) == "D"
    assert parse_mmlu_letter_v2(text, "ms", _V2_OPTIONS) == ("C", "boxed_text")


def test_v2_numeric_box_that_matches_no_option_is_unparsed():
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2(r"jawapan akhir adalah: \boxed{4096}", "ms", _V2_OPTIONS) == (None, "boxed_unparsed")
    assert parse_mmlu_letter_v2(r"\boxed{1024}") == (None, "boxed_unparsed")


def test_v2_last_box_wins():
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2(r"\boxed{A} ... on reflection, \boxed{\text{C}}") == ("C", "boxed")
    assert parse_mmlu_letter_v2(r"\boxed{B} then \boxed{}") == (None, "boxed_unparsed")


def test_v2_phi_disclaimer_i_is_not_an_answer():
    from answer_parsing import parse_mmlu_letter_v2

    text = "\\boxed{A}\n\nDisclaimer: I am not a lawyer, and this explanation should not be considered legal advice."
    assert parse_mmlu_letter_v2(text) == ("A", "boxed")
    assert parse_mmlu_letter_v2("Disclaimer: I am not a lawyer.") == (None, None)


def test_v2_no_bare_letter_fallback():
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2("I think the options are unclear.") == (None, None)
    assert parse_mmlu_letter_v2("A large number of possibilities exist here.") == (None, None)
    assert parse_mmlu_letter_v2("") == (None, None)
    assert parse_mmlu_letter_v2(None) == (None, None)


def test_v2_answer_phrase_without_a_box():
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2("The answer is **C**.") == ("C", "phrase")
    assert parse_mmlu_letter_v2("Jibu: C", "sw") == ("C", "phrase")
    assert parse_mmlu_letter_v2("**Answer:** B) 5, 5") == ("B", "phrase")


def test_v2_answer_phrase_beats_an_earlier_or_later_enumerated_paren_letter():
    from answer_parsing import parse_mmlu_letter_v2

    text = "(A) is wrong because x.\n**Answer:** B) 5, 5\n(D) is also wrong."
    assert parse_mmlu_letter_v2(text) == ("B", "phrase")


def test_v2_paren_letter_without_a_box():
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2("pilihan yang paling sesuai adalah pilihan (A).") == ("A", "paren")


def test_v2_option_x_without_a_box():
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2("Thus, the correct reasoning is given in option D.") == ("D", "option")
    assert parse_mmlu_letter_v2("Kwa uwezekano zaidi, **Option A** ina ujasiri zaidi.") == ("A", "option")
    assert parse_mmlu_letter_v2("One optional Apple.") == (None, None)


def test_v2_line_initial_letter_paren_text_without_a_box():
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2("Here is my pick:\n\n**C) ìdúróṣinṣin**\n\nAfter consulting the ancestors...") == ("C", "line")
    # mid-line "x) y" is not line-initial
    assert parse_mmlu_letter_v2("so either way B) holds here") == (None, None)


def test_v2_plain_option_text_without_a_box():
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2("Orde kedua", "id", _V2_OPTIONS) == ("B", "text")


def test_v2_does_not_change_parse_mmlu_letter():
    # Frozen outputs of the SFT-facing parser on the v2 inputs above.
    from answer_parsing import parse_mmlu_letter

    assert parse_mmlu_letter(r"\boxed{\text{C}}") is None
    assert parse_mmlu_letter(r"\boxed{C, D}") is None
    assert parse_mmlu_letter(r"(C) and (D). \boxed{C, D}") == "C"
    assert parse_mmlu_letter("**C) text**") is None
    assert parse_mmlu_letter("given in option D.") is None
    assert parse_mmlu_letter(r"\boxed{A}" "\n\nDisclaimer: I am not a lawyer.") == "A"
    assert parse_mmlu_letter(r"\boxed{A} ... \boxed{C}") == "C"


def test_v2_letters_restricts_what_counts_as_an_answer_letter():
    # Global MMLU has four options; "(I)" / "\boxed{I}" is a roman numeral or a
    # variable there, not an answer. The default stays A-J (MMLU ProX).
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2("as in case (I) above") == ("I", "paren")
    assert parse_mmlu_letter_v2("as in case (I) above", letters="ABCD") == (None, None)
    assert parse_mmlu_letter_v2("(B) holds, as in case (I) above", letters="ABCD") == ("B", "paren")
    assert parse_mmlu_letter_v2(r"\boxed{I}", letters="ABCD") == (None, "boxed_unparsed")
    assert parse_mmlu_letter_v2("The answer is E.", letters="ABCD") == (None, None)


@pytest.mark.parametrize("box,options,expected", [
    (r"HBr(g) \to H(g) + Br(g)", {"A": "H(g) + Br(g) → HBr(g)", "B": "HBr(g) → H(g) + Br(g)"}, "B"),
    (r"-9", {"A": "–12", "B": "–9", "C": "0", "D": "8"}, "B"),
    (r"2A", {"A": "ihe dịka 1 A", "B": "2 A"}, "B"),
    (r"N \supset \sim O", {"A": "P", "B": "N ⊃ ~O", "C": "O ∨ S", "D": "~P"}, "B"),
    (r"\$340,000", {"A": "$260,000", "D": "340000"}, "D"),
    (r"24000", {"A": "$9,000", "B": "$19,000", "C": "$24,000", "D": "34000"}, "C"),
])
def test_v2_boxed_text_match_tolerates_notation_differences(box, options, expected):
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2(r"\boxed{" + box + "}", options=options) == (expected, "boxed_text")


@pytest.mark.parametrize("box,options,expected", [
    (r"9.0", {"A": "sekunde 9.0", "B": "sekunde 10.5", "C": "sekunde 12.0"}, "A"),
    (r"32\%", {"A": "16 peratus", "B": "32 peratus"}, "B"),
    (r"62.50", {"A": "60.20 ዶላር", "B": "62.10 ዶላር", "C": "62.50 ዶላር", "D": "65"}, "C"),
    (r"6.0\text{ eV}", {"A": "6.0 e", "B": "6.8 eV"}, "A"),
])
def test_v2_boxed_single_number_matches_the_one_option_with_that_number(box, options, expected):
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2(r"\boxed{" + box + "}", options=options) == (expected, "boxed_number")


@pytest.mark.parametrize("box,options", [
    (r"5", {"A": "5 m", "B": "5 m/s"}),                       # two options carry the number
    (r"3 \times 5", {"A": "3", "B": "5", "C": "15"}),         # two numbers in the box
    (r"12", {"A": "12 and 13", "B": "14"}),                   # the option has other numbers too
    (r"tidak ada", {"A": "1", "B": "2"}),                     # no number at all
    (r"7", {"A": "1", "B": "2"}),                             # no option has it
])
def test_v2_boxed_number_is_unparsed_when_not_unique(box, options):
    from answer_parsing import parse_mmlu_letter_v2

    assert parse_mmlu_letter_v2(r"\boxed{" + box + "}", options=options) == (None, "boxed_unparsed")
