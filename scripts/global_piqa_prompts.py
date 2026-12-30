# Prompt builder and answer parser for Global PIQA (nonparallel).
import functools
import re

from answer_parsing import (
    COLON,
    COLON_CHARS,
    DECORATION,
    build_marker_pattern,
    echo_mask_spans,
    find_explicit_answer_letter,
    fold,
    mask_spans,
    match_exact_option_text,
    normalize_answer_text,
    parse_letter_tiered,
)

_ENGLISH_TEMPLATE = """Given the following situation, which option is more likely to be correct?\n \
                    \n \
                    Situation:\n{prompt}\n \
                    \n \
                    Option A: {solution0}\n \
                    \n \
                    Option B: {solution1}\n \
                    \n \
                    Your response should end with "The best answer is: [answer_letter]" where [answer_letter] is one of A or B.\n \
                    """

_TRANSLATED_PARTS = {
    "amh_ethi": ("የሚከተለውን ሁኔታ ስንመለከት፣ የትኛው አማራጭ ትክክል የመሆን ዕድሉ ከፍ ያለ ነው?",
                 "ሁኔታ", "አማራጭ", "የተሻለው መልስ",
                 'መልስዎ በ"{marker}: [answer_letter]" መጨረስ አለበት፣ [answer_letter] A ወይም B ነው።'),
    "hin_deva": ("निम्नलिखित स्थिति को देखते हुए, कौन सा विकल्प सही होने की अधिक संभावना है?",
                 "स्थिति", "विकल्प", "सबसे अच्छा उत्तर है",
                 'आपकी प्रतिक्रिया का अंत "{marker}: [answer_letter]" के साथ होना चाहिए, जहाँ [answer_letter] A या B में से एक है।'),
    "ibo_latn": ("N'ileba anya n'ọnọdụ a, olee nhọrọ nwere ike ịbụ nke ziri ezi?",
                 "Ọnọdụ", "Nhọrọ", "Azịza kacha mma bụ",
                 'Azịza gị kwesịrị iji "{marker}: [answer_letter]" kwụsị, ebe [answer_letter] bụ A ma ọ bụ B.'),
    "ind_latn": ("Berdasarkan situasi berikut, opsi mana yang lebih mungkin benar?",
                 "Situasi", "Opsi", "Jawaban terbaik adalah",
                 'Respons Anda harus diakhiri dengan "{marker}: [answer_letter]" di mana [answer_letter] adalah A atau B.'),
    "swh_latn": ("Kwa kuzingatia hali ifuatayo, ni chaguo lipi lina uwezekano mkubwa wa kuwa sahihi?",
                 "Hali", "Chaguo", "Jibu bora ni",
                 'Jibu lako linapaswa kuishia na "{marker}: [answer_letter]" ambapo [answer_letter] ni A au B.'),
    "yor_latn": ("Ní ìwòye sí ipò tí ó tẹ̀lé e yìí, èwo nínú àwọn àṣàyàn ni ó ṣeé ṣe kí ó tọ́?",
                 "Ipò", "Àṣàyàn", "Ìdáhùn tí ó dára jùlọ ni",
                 'Ìdáhùn rẹ yẹ kí ó parí pẹ̀lú "{marker}: [answer_letter]" nibiti [answer_letter] jẹ́ A tàbí B.'),
    "zsm_latn": ("Berdasarkan situasi berikut, pilihan manakah yang lebih mungkin betul?",
                 "Situasi", "Pilihan", "Jawapan terbaik ialah",
                 'Respons anda hendaklah diakhiri dengan "{marker}: [answer_letter]" di mana [answer_letter] ialah A atau B.'),
}


def _translated_template(question, situation, option, marker, closing):
    return (f"{question}\n\n{situation}:\n{{prompt}}\n\n"
            f"{option} A: {{solution0}}\n\n{option} B: {{solution1}}\n\n"
            + closing.format(marker=marker) + "\n")


GLOBAL_PIQA_TEMPLATES = {
    "eng_latn": "\n".join(t.strip() for t in _ENGLISH_TEMPLATE.split("\n")),
    **{code: _translated_template(*parts) for code, parts in _TRANSLATED_PARTS.items()},
}

GLOBAL_PIQA_ANSWER_MARKERS = {code: [parts[3]] for code, parts in _TRANSLATED_PARTS.items()}

GLOBAL_PIQA_SHORT_MARKERS = {
    "amh_ethi": ["መልስ", "መልስዎ"],
    "hin_deva": ["उत्तर"],
    "ibo_latn": ["azịza kacha mma", "azịza"],
    "ind_latn": ["jawaban", "jawapan"],
    "swh_latn": ["jibu"],
    "yor_latn": ["ìdáhùn"],
    "zsm_latn": ["jawapan", "jawaban"],
}

_ENGLISH_TIER1_MARKERS = ("The best answer is",)
_ENGLISH_TIER2_PHRASES = (
    "the correct answer is", "the final answer is", "the right answer is",
    "the answer is", "final answer", "correct answer", "best answer",
    "answer letter", "answer",
)
_GENERIC_OPTION_WORDS = ("option", "answer", "choice", "letter")


def build_global_piqa_nonparallel_prompt(prompt, solution0, solution1,
                                         answer_letter=None, instruction_language=None):
    """answer_letter is accepted for backward compatibility and ignored (it always was: the
    template's [answer_letter] is a literal, not a format field)."""
    language = instruction_language or "eng_latn"
    if language not in GLOBAL_PIQA_TEMPLATES:
        raise ValueError(f"Unsupported instruction_language: {language}. "
                         f"Choose from: {sorted(GLOBAL_PIQA_TEMPLATES)}")
    template = GLOBAL_PIQA_TEMPLATES[language]
    return template.format(prompt=prompt, solution0=solution0, solution1=solution1)


@functools.lru_cache(maxsize=None)
def _option_words_for(language):
    words = list(_GENERIC_OPTION_WORDS)
    if language in _TRANSLATED_PARTS:
        words.append(_TRANSLATED_PARTS[language][2])
    return tuple(words)


@functools.lru_cache(maxsize=None)
def _tier1_patterns(language):
    markers = list(_ENGLISH_TIER1_MARKERS) + list(GLOBAL_PIQA_ANSWER_MARKERS.get(language, []))
    option_words = _option_words_for(language)
    return tuple(re.compile(build_marker_pattern(m, letters="ab", option_words=option_words)) for m in markers)


@functools.lru_cache(maxsize=None)
def _tier2_patterns(language):
    markers = list(_ENGLISH_TIER2_PHRASES) + list(GLOBAL_PIQA_SHORT_MARKERS.get(language, []))
    for code, ms in GLOBAL_PIQA_ANSWER_MARKERS.items():
        if code != language:
            markers += ms
    option_words = _option_words_for(language)
    return tuple(re.compile(build_marker_pattern(m, letters="ab", option_words=option_words)) for m in markers)


@functools.lru_cache(maxsize=None)
def _tier3_patterns(language):
    nouns = ["answer"] + list(GLOBAL_PIQA_SHORT_MARKERS.get(language, []))
    if language in GLOBAL_PIQA_ANSWER_MARKERS:
        nouns.append(GLOBAL_PIQA_ANSWER_MARKERS[language][0].split()[0])
    folded_nouns = list(dict.fromkeys(fold(n) for n in nouns))
    noun_re = "|".join(re.escape(n) for n in folded_nouns)
    pattern = (r"(?:" + noun_re + r")[^\n" + COLON_CHARS + r"]{0,30}" + COLON
               + DECORATION + r"([ab])(?![^\W\d_])")
    return (re.compile(pattern),)


def _prefix_words(closing_sentence, n=6):
    """The folded first ≤n words of `closing_sentence` up to its opening quote -- e.g. 'Your
    response should end with "The best answer is: ...' becomes "your response should end
    with"."""
    prefix = closing_sentence.split('"')[0]
    words = fold(prefix).split()
    return " ".join(words[:n]) if words else None


@functools.lru_cache(maxsize=None)
def _frame_prefixes(language):
    prefixes = [_prefix_words(GLOBAL_PIQA_TEMPLATES["eng_latn"].rstrip("\n").splitlines()[-1])]
    if language in _TRANSLATED_PARTS:
        prefixes.append(_prefix_words(_TRANSLATED_PARTS[language][4]))
    return tuple(p for p in prefixes if p)


def parse_global_piqa_answer_letter(text, instruction_language=None, solution0=None, solution1=None):
    """Return "A"/"B" for the model's answer, or None if unparseable."""
    if instruction_language is not None and instruction_language not in GLOBAL_PIQA_TEMPLATES:
        raise ValueError(f"Unsupported instruction_language: {instruction_language}. "
                         f"Choose from: {sorted(GLOBAL_PIQA_TEMPLATES)}")
    language = instruction_language or "eng_latn"

    explicit = find_explicit_answer_letter(text, letters="ab")
    if explicit:
        return explicit

    folded = fold(normalize_answer_text(text))

    spans = []
    for prefix in _frame_prefixes(language):
        spans += echo_mask_spans(folded, frame_prefix=prefix)
    spans += echo_mask_spans(folded, where_clause=True)
    masked = mask_spans(folded, spans)

    letter = parse_letter_tiered(masked, [_tier1_patterns(language), _tier2_patterns(language),
                                           _tier3_patterns(language)])
    if letter:
        return letter

    if solution0 is not None or solution1 is not None:
        return match_exact_option_text(text, {"A": solution0, "B": solution1})

    return None


def validate_instruction_language(instruction_language, language):
    """Check the --instruction_language flag against the dataset --language."""
    if instruction_language is None:
        return None
    if instruction_language not in GLOBAL_PIQA_TEMPLATES:
        raise ValueError(f"Unsupported instruction_language: {instruction_language}. "
                         f"Choose from: {sorted(GLOBAL_PIQA_TEMPLATES)}")
    if instruction_language != language:
        raise ValueError(f"instruction_language {instruction_language} does not match "
                         f"the dataset language {language}")
    return instruction_language
