# test_global_piqa_prompts.py
#
# Tests for scripts/global_piqa_prompts.py: the Global PIQA prompt builder and
# answer parser, including the variant whose instructions are translated into
# the language of the situation/options. The module is dependency-free (unlike
# evaluate_reasoning.py / annotate_accuracy.py, which import vllm / load
# datasets at import time), so it is importable directly under conftest.py.
#
# The English path must stay byte-identical to the template that produced all
# past results, and past results must parse exactly as before.
import pytest

# Rendered output of the original template in scripts/evaluate_reasoning.py
# (note the trailing newline).
LEGACY_ENGLISH = (
    'Given the following situation, which option is more likely to be correct?\n\n'
    'Situation:\nSIT\n\n'
    'Option A: S0\n\n'
    'Option B: S1\n\n'
    'Your response should end with "The best answer is: [answer_letter]" '
    'where [answer_letter] is one of A or B.\n'
)


def test_english_prompt_is_byte_identical_to_the_legacy_template():
    from global_piqa_prompts import build_global_piqa_nonparallel_prompt

    assert build_global_piqa_nonparallel_prompt("SIT", "S0", "S1", 0) == LEGACY_ENGLISH


def test_explicit_eng_latn_matches_the_default():
    from global_piqa_prompts import build_global_piqa_nonparallel_prompt

    assert build_global_piqa_nonparallel_prompt(
        "SIT", "S0", "S1", 0, instruction_language="eng_latn"
    ) == LEGACY_ENGLISH


def test_gold_label_never_leaks_into_the_prompt():
    from global_piqa_prompts import build_global_piqa_nonparallel_prompt

    assert build_global_piqa_nonparallel_prompt("SIT", "S0", "S1", "B") == LEGACY_ENGLISH


# --- answer parsing: English behavior must match annotate_accuracy.py's regex ---

def test_parses_english_marker_case_insensitively():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("blah\nTHE BEST ANSWER IS: a") == "A"
    assert parse_global_piqa_answer_letter("The  best answer is :B") == "B"


def test_last_marker_wins():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter(
        "The best answer is: A ... on reflection, The best answer is: B") == "B"


def test_returns_none_for_prose_without_an_answer_marker():
    # No PIQA option-text matching and no "last bare letter" fallback: prose
    # that never announces an answer stays null, even with an "A" or "B" in it.
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("I think option A.") is None
    assert parse_global_piqa_answer_letter("The answer seems to be the first one.") is None


def test_marker_requires_a_word_boundary_after_the_letter():
    # Now load-bearing for a second reason: the colon between marker and letter
    # became optional (DECORATION), so this is what stops "The best answer is"
    # from matching the "A" inside "Apple" once nothing else blocks it.
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("The best answer is: Apple") is None


def test_swahili_marker_is_accepted_even_without_an_instruction_language():
    # Previously this was NaN: an English-scaffolded Swahili run whose model
    # happened to answer "Jibu bora ni: A" parsed as unanswerable. The parser
    # now applies one tiered pipeline to every run (translated instructions or
    # not) -- every language's marker is tried at tier 2 regardless of
    # instruction_language, since models cross languages regardless of what
    # they were asked in. Measured against real scored data, this specific
    # change affects zero existing English-instruction rows either way (models
    # essentially never write a translated marker under English instructions);
    # it exists for the runs where they do.
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("Jibu bora ni: A") == "A"
    assert parse_global_piqa_answer_letter("Jibu bora ni: A", instruction_language="eng_latn") == "A"


# --- translated instructions ---

import string

TRANSLATED = ["amh_ethi", "hin_deva", "ibo_latn", "ind_latn", "swh_latn", "yor_latn", "zsm_latn"]


def test_unknown_instruction_language_raises():
    from global_piqa_prompts import build_global_piqa_nonparallel_prompt

    with pytest.raises(ValueError, match="xxx_latn"):
        build_global_piqa_nonparallel_prompt("SIT", "S0", "S1", 0, instruction_language="xxx_latn")


def test_every_language_has_a_template_and_markers():
    from global_piqa_prompts import GLOBAL_PIQA_ANSWER_MARKERS, GLOBAL_PIQA_TEMPLATES

    assert set(GLOBAL_PIQA_TEMPLATES) == set(TRANSLATED) | {"eng_latn"}
    assert set(GLOBAL_PIQA_ANSWER_MARKERS) == set(TRANSLATED)


@pytest.mark.parametrize("code", TRANSLATED)
def test_every_template_has_exactly_the_three_slots(code):
    from global_piqa_prompts import GLOBAL_PIQA_TEMPLATES

    fields = {f for _, f, _, _ in string.Formatter().parse(GLOBAL_PIQA_TEMPLATES[code]) if f is not None}
    assert fields == {"prompt", "solution0", "solution1"}


@pytest.mark.parametrize("code", TRANSLATED)
def test_translated_prompt_embeds_situation_and_both_options(code):
    from global_piqa_prompts import build_global_piqa_nonparallel_prompt

    out = build_global_piqa_nonparallel_prompt("SIT-X", "OPT0-X", "OPT1-X", 0, instruction_language=code)
    assert "SIT-X" in out and "OPT0-X" in out and "OPT1-X" in out


@pytest.mark.parametrize("code", TRANSLATED)
def test_translated_prompt_has_no_english_scaffolding(code):
    from global_piqa_prompts import build_global_piqa_nonparallel_prompt

    out = build_global_piqa_nonparallel_prompt("S", "S0", "S1", 0, instruction_language=code)
    for phrase in ["Given the following", "Situation", "Your response should end", "The best answer is", "Option"]:
        assert phrase not in out


@pytest.mark.parametrize("code", TRANSLATED)
def test_translated_prompt_keeps_letters_and_marker(code):
    from global_piqa_prompts import GLOBAL_PIQA_ANSWER_MARKERS, build_global_piqa_nonparallel_prompt

    out = build_global_piqa_nonparallel_prompt("S", "S0", "S1", 0, instruction_language=code)
    assert GLOBAL_PIQA_ANSWER_MARKERS[code][0] + ":" in out
    assert " A:" in out and " B:" in out and "A" in out.splitlines()[-1] and "B" in out.splitlines()[-1]


# --- parsing translated markers ---

@pytest.mark.parametrize("code", TRANSLATED)
def test_translated_marker_is_accepted_for_its_own_language(code):
    from global_piqa_prompts import GLOBAL_PIQA_ANSWER_MARKERS, parse_global_piqa_answer_letter

    marker = GLOBAL_PIQA_ANSWER_MARKERS[code][0]
    assert parse_global_piqa_answer_letter(f"... {marker}: B", instruction_language=code) == "B"
    assert parse_global_piqa_answer_letter(f"... {marker}: A", instruction_language=code) == "A"


@pytest.mark.parametrize("code", TRANSLATED)
def test_translated_marker_is_accepted_without_its_instruction_language(code):
    # See test_swahili_marker_is_accepted_even_without_an_instruction_language:
    # every language's marker is tried at tier 2 regardless of
    # instruction_language.
    from global_piqa_prompts import GLOBAL_PIQA_ANSWER_MARKERS, parse_global_piqa_answer_letter

    marker = GLOBAL_PIQA_ANSWER_MARKERS[code][0]
    assert parse_global_piqa_answer_letter(f"{marker}: A") == "A"


@pytest.mark.parametrize("code", TRANSLATED)
def test_english_marker_is_still_accepted_under_a_translated_instruction_language(code):
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("The best answer is: B", instruction_language=code) == "B"


def test_last_marker_wins_across_english_and_translated():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    text = "Jibu bora ni: A ... The best answer is: B"
    assert parse_global_piqa_answer_letter(text, instruction_language="swh_latn") == "B"
    text = "The best answer is: B ... Jibu bora ni: A"
    assert parse_global_piqa_answer_letter(text, instruction_language="swh_latn") == "A"


def test_yoruba_marker_matches_without_tone_marks():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("Idahun ti o dara julo ni: A", instruction_language="yor_latn") == "A"


def test_igbo_marker_matches_without_subdots():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("Aziza kacha mma bu: B", instruction_language="ibo_latn") == "B"


def test_amharic_and_fullwidth_colons_are_accepted():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("የተሻለው መልስ፡ A", instruction_language="amh_ethi") == "A"
    assert parse_global_piqa_answer_letter("Jibu bora ni： B", instruction_language="swh_latn") == "B"


# --- validating the --instruction_language flag against --language ---

def test_instruction_language_none_is_allowed():
    from global_piqa_prompts import validate_instruction_language

    assert validate_instruction_language(None, "swh_latn") is None


def test_supported_matching_instruction_language_is_returned():
    from global_piqa_prompts import validate_instruction_language

    assert validate_instruction_language("swh_latn", "swh_latn") == "swh_latn"


def test_unsupported_instruction_language_raises():
    from global_piqa_prompts import validate_instruction_language

    with pytest.raises(ValueError, match="xxx_latn"):
        validate_instruction_language("xxx_latn", "xxx_latn")


def test_instruction_language_must_match_the_dataset_language():
    from global_piqa_prompts import validate_instruction_language

    with pytest.raises(ValueError, match="hin_deva"):
        validate_instruction_language("hin_deva", "swh_latn")


# --- translated templates follow the English template as closely as possible ---

@pytest.mark.parametrize("code", TRANSLATED)
def test_translated_template_has_the_english_line_layout(code):
    from global_piqa_prompts import GLOBAL_PIQA_TEMPLATES

    en, tr = GLOBAL_PIQA_TEMPLATES["eng_latn"].split("\n"), GLOBAL_PIQA_TEMPLATES[code].split("\n")
    assert len(tr) == len(en)
    assert [l == "" for l in tr] == [l == "" for l in en]  # same blank-line positions
    assert tr[2].endswith(":") and tr[3] == "{prompt}"


@pytest.mark.parametrize("code", TRANSLATED)
def test_option_labels_keep_their_letters(code):
    from global_piqa_prompts import GLOBAL_PIQA_TEMPLATES

    lines = GLOBAL_PIQA_TEMPLATES[code].split("\n")
    assert lines[5].endswith(" A: {solution0}") and lines[7].endswith(" B: {solution1}")
    assert lines[5].split(" A:")[0] == lines[7].split(" B:")[0]  # same translated "Option" word


@pytest.mark.parametrize("code", TRANSLATED)
def test_final_instruction_keeps_the_placeholder_and_the_letters(code):
    from global_piqa_prompts import GLOBAL_PIQA_ANSWER_MARKERS, GLOBAL_PIQA_TEMPLATES

    final = GLOBAL_PIQA_TEMPLATES[code].split("\n")[9]
    marker = GLOBAL_PIQA_ANSWER_MARKERS[code][0]
    assert f'"{marker}: [answer_letter]"' in final           # quoted answer format, as in English
    assert final.count("[answer_letter]") == 2               # ... and the "where [answer_letter] is ..." clause
    assert "A" in final.split("[answer_letter]")[-1] and "B" in final.split("[answer_letter]")[-1]


# --- decoration tolerance: markdown, brackets, the [answer_letter] family ---
#
# Together these are the biggest recoverable failure bucket in parsing-out/:
# ~1,712 of 15,631 "No answer parsed" warnings were a correct marker with
# nothing wrong except markdown/bracket decoration between the colon and the
# letter, which the previous single strict regex (colon then only \s*) rejected.

@pytest.mark.parametrize("code", TRANSLATED)
def test_bold_between_the_marker_and_the_letter_is_tolerated(code):
    from global_piqa_prompts import GLOBAL_PIQA_ANSWER_MARKERS, parse_global_piqa_answer_letter

    marker = GLOBAL_PIQA_ANSWER_MARKERS[code][0]
    assert parse_global_piqa_answer_letter(f"{marker}: **A**", instruction_language=code) == "A"


def test_bold_marker_and_letter_on_separate_lines_are_both_tolerated():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter(
        "Azịza kacha mma bụ:\n\n**B**", instruction_language="ibo_latn") == "B"


def test_bracketed_letters_are_accepted():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("सबसे अच्छा उत्तर है: [B]", instruction_language="hin_deva") == "B"
    assert parse_global_piqa_answer_letter("Answer: [B]") == "B"
    assert parse_global_piqa_answer_letter("The best answer is: [A]") == "A"


@pytest.mark.parametrize("text,expected", [
    ("Answer: [answer_letter]B", "B"),
    ("E: [answer_letter] B", "B"),
    ("[answer_letter]B[/answer_letter]", "B"),
    ("**Final Answer:** [answer_letter] B [/answer_letter]", "B"),
])
def test_answer_letter_placeholder_wrappers_are_tolerated(text, expected):
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter(text) == expected


def test_explicit_answer_letter_equals_annotation_is_authoritative():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("[answer_letter=B]") == "B"


@pytest.mark.parametrize("text,expected", [
    ("The correct answer is **A**.", "A"),
    ("The answer is: A.", "A"),
    ("The best answer is **B**.", "B"),
    ("The best answer is: Option B.", "B"),
    ("I think the best answer is B.", "B"),
    ("The correct answer is **Option A**.", "A"),
    ("**Answer Letter:** A", "A"),
    ("**Answer_letter A**", "A"),
    ("The answer is **A: The Works of God**.", "A"),
    ("The correct answer is \\boxed{A}.", "A"),
])
def test_alternate_english_phrasings_are_accepted(text, expected):
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter(text) == expected


def test_a_literal_answer_letter_placeholder_with_no_real_letter_stays_none():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    text = "**ỌMỌLÚÀBÍNÌ YÉ É TÌ ÌDÁHÙN TÍ Ó DÁRA JÚLỌ NI [ANSWER_LETTER]**"
    assert parse_global_piqa_answer_letter(text, instruction_language="yor_latn") is None


# --- refusals stay null -------------------------------------------------------

@pytest.mark.parametrize("text,language", [
    ("The correct answer is either A or B, as both are equally described as correct.", None),
    ("Answer: Both A and B are correct, but the question expects one letter.", None),
    ("The best answer is: [both A and B are correct]", None),
    ("Ìdáhùn tí ó dára jùlọ ni: Neither A nor B", "yor_latn"),
    ("**Answer:**", None),
])
def test_refusals_and_non_answers_stay_none(text, language):
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter(text, instruction_language=language) is None


# --- echoed instructions are masked, not mistaken for the answer -----------

@pytest.mark.parametrize("text,language", [
    ('Azịza gị kwesịrị iji "Azịza kacha mma bụ: **B**"', "ibo_latn"),
    ('Azịza gị kwesịrị iji "Azịza kacha mma bụ: [answer_letter]" kwụsị, ebe [answer_letter] bụ **A**.', "ibo_latn"),
    ('Ìdáhùn rẹ yẹ kí ó parí pẹ̀lú "Ìdáhùn tí ó dára jùlọ ni: **B**" nibiti **B** jẹ́ A tàbí B.', "yor_latn"),
    ("**[answer_letter] A ወይም B ነው**", "amh_ethi"),
])
def test_an_echoed_instruction_is_not_mistaken_for_the_answer(text, language):
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter(text, instruction_language=language) is None


def test_echo_masking_does_not_swallow_a_real_answer_that_follows_it():
    # Regression guard for the echo mask's \n\n / +300-char cap: it must not
    # extend far enough to blank out a genuine answer later in the same response.
    from global_piqa_prompts import parse_global_piqa_answer_letter

    text = ('Azịza gị kwesịrị iji "Azịza kacha mma bụ: B"\n\nAzịza kacha mma bụ: B')
    assert parse_global_piqa_answer_letter(text, instruction_language="ibo_latn") == "B"


# --- prompt restatement (not an answer) stays null --------------------------

@pytest.mark.parametrize("text,language", [
    ("Ọnọdụ:", "ibo_latn"),
    ("**Ọnọdụ:**", "ibo_latn"),
    ("ሁኔታ: A", "amh_ethi"),  # highest-risk false positive: the Situation label, not an answer noun
])
def test_prompt_restatement_is_not_mistaken_for_an_answer(text, language):
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter(text, instruction_language=language) is None


# --- tier ordering -------------------------------------------------------------

def test_tier_one_wins_even_when_tier_twos_hit_is_later_in_the_text():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    text = "The best answer is: A ... The answer is: B"
    assert parse_global_piqa_answer_letter(text) == "A"


# --- shortened native markers and code-switched/crossed markers -------------

@pytest.mark.parametrize("text,expected", [
    ("መልስ: B", "B"),
    ("መልስዎ: A", "A"),
    ("### መጨረሻ መልስ: B", "B"),
])
def test_shortened_amharic_markers_are_accepted(text, expected):
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter(text, instruction_language="amh_ethi") == expected


def test_a_bare_shortened_marker_with_no_letter_stays_none():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter("### መልስ:", instruction_language="amh_ethi") is None


@pytest.mark.parametrize("text,language", [
    ("Answer terbaik adalah: A", "ind_latn"),
    ("Jawaban terbaik ialah: A", "zsm_latn"),
    ("Sबस्ता उत्तर है: A", "hin_deva"),
])
def test_code_switched_markers_are_accepted(text, language):
    from global_piqa_prompts import parse_global_piqa_answer_letter

    assert parse_global_piqa_answer_letter(text, instruction_language=language) == "A"


# --- exact option-text fallback ----------------------------------------------
#
# When solution0/solution1 are supplied, an answer that exactly restates one
# option's text instead of giving its letter is accepted too -- but only when
# it matches exactly one of the two options, never by substring or fuzzy match.

def test_exact_option_text_is_accepted_when_no_marker_matched():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    text = "Ìdáhùn tí ó dára jùlọ ni: Kò tọ́"
    assert parse_global_piqa_answer_letter(
        text, instruction_language="yor_latn", solution0="Kò rí bẹ́ẹ̀", solution1="Kò tọ́") == "B"


def test_exact_option_text_match_is_skipped_when_solutions_are_not_given():
    # Backward compatible: omitting solution0/solution1 just skips this tier.
    from global_piqa_prompts import parse_global_piqa_answer_letter

    text = "Ìdáhùn tí ó dára jùlọ ni: Kò tọ́"
    assert parse_global_piqa_answer_letter(text, instruction_language="yor_latn") is None


def test_exact_option_text_match_requires_a_letter_marker_to_have_failed_first():
    # Tier ordering: an explicit letter marker always wins over an
    # incidentally-matching option text.
    from global_piqa_prompts import parse_global_piqa_answer_letter

    text = "Ìdáhùn tí ó dára jùlọ ni: A"
    assert parse_global_piqa_answer_letter(
        text, instruction_language="yor_latn", solution0="Kò rí bẹ́ẹ̀", solution1="Kò tọ́") == "A"


def test_exact_option_text_match_is_none_when_both_options_have_the_same_text():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    text = "the same thing either way"
    assert parse_global_piqa_answer_letter(
        text, solution0="the same thing either way", solution1="the same thing either way") is None


def test_exact_option_text_match_does_not_fire_on_prose_that_merely_mentions_an_option():
    from global_piqa_prompts import parse_global_piqa_answer_letter

    text = "I was thinking about Kò tọ́ for a while before deciding it wasn't right."
    assert parse_global_piqa_answer_letter(
        text, instruction_language="yor_latn", solution0="Kò rí bẹ́ẹ̀", solution1="Kò tọ́") is None
