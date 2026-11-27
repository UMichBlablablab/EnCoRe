# test_prep_lmer_parse_score.py
#
# scripts/prep_lmer_data.py's parse_score() crashed on a real judge output: the LLM
# judge sometimes writes a long chain-of-thought explanation before its final score,
# rather than emitting the score alone. See postprocessed-results-test-reparsed/
# launch-logs/prep-lmer/llama-mt.log, which shows scripts/prep_lmer_data.py dying with
# `ValueError: Unknown score format: ...` on row 107 (professional_law/test/1023) of
# .../sft_data/mt/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/accuracy-outputs-mt-csw-ids.jsonl,
# which left mt-hi-deepseek-llama8b-test-v13-post.jsonl missing from that directory.
import pytest


# A shortened copy of the real row's ending (see llama-mt.log above): a long prose
# explanation that ends in a \boxed{...} score rather than being just the score.
REAL_TRAILING_BOXED = (
    'g room) - Correct.\n- "मुकदमा दायर किया" (Filed a lawsuit) - Correct.\n\n'
    'The text appears to be a high-quality translation/transliteration where the '
    '"code-switched" elements (loanwords) are used exactly as they would be in '
    "natural, educated Hindi speech or writing. There are no grammatical errors "
    "related to these terms, nor are they semantically incorrect.\n\n"
    "Therefore, the accuracy is high.\n\n\\boxed{3}"
)


def test_prose_ending_in_boxed_score_parses_to_the_boxed_value():
    import prep_lmer_data

    assert prep_lmer_data.parse_score(REAL_TRAILING_BOXED) == 3


def test_prose_ending_in_score_tag_parses_to_the_tagged_value():
    import prep_lmer_data

    s = "Some lengthy reasoning about the translation.\n\n<score>2</score>"

    assert prep_lmer_data.parse_score(s) == 2


@pytest.mark.parametrize(
    "s,expected",
    [
        (1, 1),
        ("2", 2),
        ("<3>", 3),
        ("<score>1</score>", 1),
        ("<score>2", 2),
        ("\\boxed{3}", 3),
    ],
)
def test_existing_formats_still_parse_unchanged(s, expected):
    import prep_lmer_data

    assert prep_lmer_data.parse_score(s) == expected


def test_prose_with_no_trailing_score_still_raises():
    import prep_lmer_data

    with pytest.raises(ValueError):
        prep_lmer_data.parse_score("This translation looks accurate to me overall.")


def test_trailing_score_outside_one_to_three_still_raises():
    import prep_lmer_data

    with pytest.raises(ValueError):
        prep_lmer_data.parse_score("A lengthy explanation of a bad score.\n\n\\boxed{5}")
