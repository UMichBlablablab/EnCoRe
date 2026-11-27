# answer_parsing.py
#
# Shared, dependency-free (re + unicodedata only) answer-extraction primitives used
# by scripts/global_piqa_prompts.py (Global PIQA) and scripts/annotate_accuracy.py
# (Global MMLU). Kept dependency-free, like global_piqa_prompts.py, so tests/ can
# import it directly: annotate_accuracy.py calls load_dataset(...) at import time,
# and tests/conftest.py stubs that to raise, so anything living there is untestable.
import functools
import re
import unicodedata

# ASCII, fullwidth, Ethiopic word-space, and Ethiopic full-stop colons.
COLON_CHARS = ":\uff1a\u1361\u1364"
COLON = "[" + COLON_CHARS + "]"

# Characters that may sit between an answer marker and the letter it announces
# (or around an exact-text answer) without meaning anything: markdown emphasis,
# quotes, brackets, punctuation, the colon variants above, and whitespace.
# Letters and digits are deliberately excluded -- that's what stops prose from
# "decorating" its way through and keeps refusals/echoes null (see
# tests/test_global_piqa_prompts.py's refusal/echo cases).
_DECORATION_CHARS = " \t\n*_`~\"'\u201c\u201d\u2018\u2019[]{}()#>.\\-\u2013\u2014"
DECORATION = r"(?:[" + re.escape(_DECORATION_CHARS) + r"]|" + COLON + r"){0,24}"


def fold(text):
    """NFD-decompose, drop combining marks (tone marks, subdots), casefold. Lets
    "Ìdáhùn"/"Idahun" and "Azịza"/"Aziza" match; applied to both sides."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


# --- decoration normalization -----------------------------------------------

_BOXED_LETTER_RE = re.compile(r"\\boxed\s*\{\s*([a-jA-J])\s*\}")
_ANSWER_LETTER_EQ_RE = re.compile(r"\[\s*/?\s*answer[_ ]letter\s*=\s*([a-jA-J])\s*\]", re.IGNORECASE)
_ANSWER_LETTER_TAG_RE = re.compile(r"\[\s*/?\s*answer[_ ]letter\s*\]", re.IGNORECASE)
_EMPHASIS_RE = re.compile(r"[*`~_]")


def strip_emphasis(text):
    """Turn markdown emphasis characters into spaces (`**A**` -> `  A  `) without
    touching anything else, so offsets used for last-match-wins stay stable."""
    return _EMPHASIS_RE.sub(" ", text)


def find_explicit_answer_letter(text, letters="ab"):
    """Return the last `[answer_letter=X]`-style explicit annotation's letter
    (uppercased, restricted to `letters`), or None. Unlike a bare `[answer_letter]`
    placeholder (which only means "a letter goes here" -- see
    normalize_answer_text), the `=X` form unambiguously names the answer, so
    callers can treat it as authoritative and check it before any marker tier."""
    hits = [m.group(1).upper() for m in _ANSWER_LETTER_EQ_RE.finditer(text)
            if m.group(1).upper() in letters.upper()]
    return hits[-1] if hits else None


def normalize_answer_text(text):
    """Rewrite decorations that would otherwise block marker matching into plain
    text: `\\boxed{X}` and the `[answer_letter]` / `[answer_letter=X]` /
    `[/answer_letter]` placeholder family become the bare letter (or the words
    "answer letter"), and markdown emphasis characters become spaces. Used by
    the Global PIQA parser, which has no dedicated `\\boxed{}` tier of its own;
    Global MMLU's `\\boxed{}` handling runs on the raw text first instead (see
    parse_mmlu_letter), so it uses strip_emphasis alone for its phrase tier."""
    text = _BOXED_LETTER_RE.sub(lambda m: f" {m.group(1)} ", text)
    text = _ANSWER_LETTER_EQ_RE.sub(lambda m: f" {m.group(1)} ", text)
    text = _ANSWER_LETTER_TAG_RE.sub(" answer letter ", text)
    return strip_emphasis(text)


# --- marker/tier matching ----------------------------------------------------

def build_marker_pattern(marker, letters="ab", option_words=()):
    """A regex (matched against fold()ed text) for `marker` followed by optional
    decoration, an optional answer-noun word (from option_words), more
    decoration, and a bare letter from `letters` with no letter immediately
    after it. The colon between marker and letter is NOT required -- it is just
    one more member of DECORATION, which is what lets "Jibu bora ni: **A**",
    "Jibu bora ni **A**", and "Jibu bora ni:\\n\\n**A**" all match."""
    words = [re.escape(w) for w in fold(marker).split()]
    marker_re = r"\s+".join(words)
    noun_re = ""
    nouns = "|".join(re.escape(fold(w)) for w in option_words if w)
    if nouns:
        noun_re = r"(?:(?:" + nouns + r")" + DECORATION + r")?"
    return marker_re + DECORATION + noun_re + r"([" + letters + r"])(?![^\W\d_])"


def parse_letter_tiered(text, tiers):
    """tiers: a list of lists of compiled patterns, most specific/trustworthy
    first. Returns the uppercased letter from the last (highest start-offset)
    match in the first tier that has any match at all, or None -- a later tier
    is only consulted when every pattern in every earlier tier found nothing.
    Last-match-wins WITHIN a tier mirrors the historical `max(hits)[1]`
    semantics this replaces."""
    for patterns in tiers:
        hits = [(m.start(), m.group(1).upper()) for pat in patterns for m in pat.finditer(text)]
        if hits:
            return max(hits)[1]
    return None


def mask_spans(text, spans):
    """Blank out each (start, end) span with spaces (newlines preserved), so
    every other character keeps its offset -- masking an echoed instruction
    can't shift where a real answer that follows it is found."""
    if not spans:
        return text
    chars = list(text)
    for start, end in spans:
        for i in range(max(start, 0), min(end, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


_WHERE_CLAUSE_RE = re.compile(r"answer\s*letter.{0,60}?\ba\b.{0,25}?\bb\b", re.DOTALL)


def echo_mask_spans(folded_text, frame_prefix=None, where_clause=False, cap=300):
    """Find spans of `folded_text` (already fold()ed) that look like the model
    quoting the instruction back at itself -- e.g. `Azịza gị kwesịrị iji "Azịza
    kacha mma bụ: B"` -- rather than answering, so a letter inside them isn't
    mistaken for the answer. `frame_prefix` is the folded first few words of the
    instruction's closing sentence, up to its opening quote. Each frame match is
    masked from its start to the next blank line, capped at `cap` characters so
    a genuine answer further down the same response is not swallowed (see
    tests/test_global_piqa_prompts.py's echo-then-real-answer regression case).
    `where_clause=True` additionally masks the "...answer letter... A ... B..."
    shape of the closing sentence's "where [answer_letter] is one of A or B"
    clause, wherever it's echoed."""
    spans = []
    if frame_prefix:
        frame_re = re.compile(r"\s+".join(re.escape(w) for w in frame_prefix.split()))
        for m in frame_re.finditer(folded_text):
            newline = folded_text.find("\n\n", m.start())
            end = m.end() + cap if newline == -1 else min(newline, m.start() + cap)
            spans.append((m.start(), end))
    if where_clause:
        for m in _WHERE_CLAUSE_RE.finditer(folded_text):
            spans.append((m.start(), m.end()))
    return spans


# --- exact option-text matching ----------------------------------------------

_STRIP_TEXT_MATCH_CHARS = " \t\n\"'\u201c\u201d\u2018\u2019.,;:!\uff01\uff1a\uff0c"


def normalize_for_text_match(text):
    """Normalize text for an EXACT (not substring, not fuzzy) comparison between
    a model's stated answer and an option's text: strip markdown emphasis and
    [answer_letter]-style placeholders, fold diacritics/case the same way marker
    matching does, collapse whitespace, and strip surrounding quotes/
    punctuation. Deliberately conservative -- this backs an exact-match
    fallback, so it must not make two different sentences equal."""
    text = fold(normalize_answer_text(text))
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(_STRIP_TEXT_MATCH_CHARS)
    return re.sub(r"\s+", " ", text).strip()


def match_exact_option_text(answer, options, normalizer=normalize_for_text_match):
    """Return the label of the option in `options` (a {label: text} dict) whose
    text EXACTLY equals -- after `normalizer` -- either the model's whole answer
    or the text following its last marker-like colon, or None if zero or more
    than one option matches. A deliberately narrow fallback for answers that
    state the option's words instead of its letter (e.g. "Jibu bora ni: Kò
    tọ́"): exact equality only, so it can't mistake one prose paragraph for
    another the way a substring or fuzzy match could."""
    if not answer or not str(answer).strip():
        return None
    answer = str(answer)
    candidates = {normalizer(answer)}
    tail = re.split(COLON, answer)[-1]
    if tail != answer:
        candidates.add(normalizer(tail))
    candidates.discard("")
    if not candidates:
        return None
    hits = {label for label, text in options.items()
            if text and str(text).strip() and normalizer(str(text)) in candidates}
    return next(iter(hits)) if len(hits) == 1 else None


# --- parse-failure classification (used by compute_metrics.py) --------------

# Mirrors compute_metrics.get_answer's model -> thinking-terminator dispatch,
# without duplicating its extraction logic: this only needs to know whether the
# terminator a model is expected to use is present in the raw content at all,
# to tell a truncated generation (no parse is possible) apart from a genuine
# parser gap. Keep in sync with get_answer if its model list changes.
_THINK_TAG_MODELS = {
    "Qwen/QwQ-32B", "microsoft/Phi-4-mini-reasoning", "microsoft/Phi-4-reasoning",
    "nvidia/Llama-3.1-Nemotron-Nano-8B-v1", "Qwen/Qwen3-30B-A3B-Thinking-2507",
    "Qwen/Qwen3-4B-Thinking-2507", "Qwen/Qwen3-8B",
}
_TERMINATOR_RULES = (
    (lambda m: m.startswith("deepseek-ai") or m in _THINK_TAG_MODELS, "</think>"),
    (lambda m: m == "ibm-granite/granite-4.0-h-tiny", "<|end_of_role|>"),
    (lambda m: m == "openai/gpt-oss-20b", "<|channel|>analysis<|message|>"),
    (lambda m: m == "meta-llama/Llama-4-Scout-17B-16E-Instruct", "<|eot|>"),
)

_REFUSAL_RE = re.compile(r"\b(either|both|neither)\b", re.IGNORECASE)


def _expected_terminator(model):
    for predicate, terminator in _TERMINATOR_RULES:
        if predicate(model):
            return terminator
    return None


def classify_parse_failure(content, answer, model):
    """Categorize why `answer` (get_answer(content, model)'s output) failed to
    parse, so `Null entries` can be split into generation failures (truncation,
    degenerate repetition, refusals) versus genuine parser gaps (no_marker) --
    only the last is actionable in the parser itself. Best-effort: never
    raises, defaults to "no_marker"."""
    if not isinstance(answer, str):
        return "no_marker"
    stripped = answer.strip()
    if not stripped:
        return "empty"
    terminator = _expected_terminator(model)
    if terminator and terminator not in (content or ""):
        return "no_thinking_terminator"
    tokens = stripped.split()
    if len(tokens) >= 200 and len(set(tokens)) / len(tokens) < 0.1:
        return "repetition"
    if _REFUSAL_RE.search(stripped):
        return "refusal"
    return "no_marker"


# --- Global MMLU letter parsing ----------------------------------------------

_MMLU_CYRILLIC_MAP = {"\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0414": "D", "\u0411": "B"}
_MMLU_BOXED_PAREN_RE = re.compile(
    r"\\boxed\{\s*([A-J\u0410\u0412\u0421\u0414\u0411])\s*\}"
    r"|\(([A-J\u0410\u0412\u0421\u0414\u0411])\)[^\n]*"
)

# Answer-announcing phrases, most specific first within the tier (order doesn't
# affect matching -- last-match-wins is by position in the text, not pattern
# order -- but keeping the specific-before-generic order here for readability).
_MMLU_ENGLISH_PHRASES = (
    "the correct answer is", "the final answer is", "the right answer is",
    "the answer is", "final answer", "correct answer", "best answer",
    "answer letter", "answer",
)

# Native answer-announcing nouns seen in parsing-out/ warnings, keyed by the
# Global MMLU / --language config code.
MMLU_NATIVE_ANSWER_NOUNS = {
    "am": ("\u1218\u120d\u1235",), "sw": ("jibu",), "hi": ("\u0909\u0924\u094d\u0924\u0930", "\u091c\u0935\u093e\u092c"),
    "id": ("jawaban",), "ms": ("jawapan",), "te": ("\u0c38\u0c2e\u0c3e\u0c27\u0c3e\u0c28\u0c02",),
    "ig": ("az\u1ecb\u1ecba",), "yo": ("\u00ecd\u00e1h\u00f9n",),
}


@functools.lru_cache(maxsize=None)
def _mmlu_tier2_patterns(language=None):
    nouns = list(_MMLU_ENGLISH_PHRASES) + list(MMLU_NATIVE_ANSWER_NOUNS.get(language, ()))
    return tuple(re.compile(build_marker_pattern(n, letters="a-j")) for n in nouns)


def parse_mmlu_letter(text, language=None):
    """Global MMLU letter parser: `\\boxed{X}` / `(X)...` (last match wins,
    Cyrillic lookalikes remapped), then an answer-announcing phrase. Does NOT
    fall back to the last bare standalone capital A-J in the text -- that
    alternative used to decide 3,087 rows at 32.6% accuracy (chance is 25%): it
    was guessing, not parsing (e.g. "I think the options are unclear." used to
    parse as answer "I")."""
    hits = []
    for m in _MMLU_BOXED_PAREN_RE.finditer(text):
        letter = m.group(1) or m.group(2)
        hits.append((m.start(), _MMLU_CYRILLIC_MAP.get(letter, letter).upper()))
    if hits:
        return max(hits)[1]

    folded = fold(strip_emphasis(text))
    hits = [(m.start(), m.group(1).upper())
            for pat in _mmlu_tier2_patterns(language) for m in pat.finditer(folded)]
    return max(hits)[1] if hits else None


# --- Global MMLU letter parsing, v2 (paper rescoring only) --------------------
#
# parse_mmlu_letter above is called by SFT curation (annotate_accuracy.py) and must
# keep its behaviour, so the fixes below live in a separate function used only by
# scripts/rescore_global_mmlu.py and scripts/rescore_taxonomy_correctness.py.

_V2_LETTERS = "A-J\u0410\u0412\u0421\u0414\u0411"
_V2_TEXT_CMD_RE = re.compile(r"\\(?:text|textbf|textit|textrm|mathrm|mathbf|mathit)\s*\{([^{}]*)\}")
_V2_BOX_LETTER_RE = re.compile(r"\(?\s*([" + _V2_LETTERS + r"])\s*\)?\s*\.?")
_V2_BOX_LETTER_TEXT_RES = (
    re.compile(r"\(\s*([" + _V2_LETTERS + r"])\s*\)\s*\S"),           # (B) the nucleus
    re.compile(r"([" + _V2_LETTERS + r"])\s*[.)" + COLON_CHARS + r"]\s*\S"),  # A. text / C) text / B: text
    re.compile(r"([" + _V2_LETTERS + r"])\s+\(.*\)", re.DOTALL),      # D (Arthrocentesis)
)
_V2_PAREN_RE = re.compile(r"\(([" + _V2_LETTERS + r"])\)")
_V2_OPTION_RE = re.compile(r"\b[Oo]ption\s+\(?([A-J])\)?(?![^\W\d_])")
_V2_LINE_RE = re.compile(r"(?m)^[ \t*_>#-]*([" + _V2_LETTERS + r"])\)\s*\S")


def extract_last_boxed(text):
    """Contents of the LAST `\\boxed{...}` in `text` (brace-depth aware), or None."""
    start = text.rfind(r"\boxed{")
    return None if start == -1 else extract_boxed(text[start:])


def _v2_letter(letter):
    return _MMLU_CYRILLIC_MAP.get(letter, letter).upper()


def _v2_boxed_letter(boxed):
    """The single answer letter a box states -- `C`, `\\text{C}`, `(C)`, `C. text`,
    `C) text`, `(C) text`, `C (text)` -- or None (several letters, option text, a
    number, nothing)."""
    inner = boxed
    while True:
        unwrapped = _V2_TEXT_CMD_RE.sub(r"\1", inner)
        if unwrapped == inner:
            break
        inner = unwrapped
    inner = inner.replace("\\ ", " ").replace("$", " ").strip()
    m = _V2_BOX_LETTER_RE.fullmatch(inner)
    if m:
        return _v2_letter(m.group(1))
    for pattern in _V2_BOX_LETTER_TEXT_RES:
        m = pattern.match(inner)
        if m:
            return _v2_letter(m.group(1))
    return None


_V2_LATEX_SYMBOLS = (
    (re.compile(r"\\(?:longrightarrow|rightarrow|to)(?![A-Za-z])"), "→"),
    (re.compile(r"\\supset(?![A-Za-z])"), "⊃"),
    (re.compile(r"\\sim(?![A-Za-z])"), "~"),
    (re.compile(r"\\cdot(?![A-Za-z])"), "·"),
)
_V2_DASHES_RE = re.compile("[‐‑‒–—−]")
_V2_NUMBER_RE = re.compile(r"(?<![\w)\]])-?\d+(?:\.\d+)?|\d+(?:\.\d+)?")


def _v2_plain(s):
    """normalize_latex_answer plus a few symbol spellings (`\\to` = "→", en dash /
    minus sign = "-"), keeping whitespace. Applied to both sides of a comparison."""
    s = "" if s is None else str(s)
    for pattern, symbol in _V2_LATEX_SYMBOLS:
        s = pattern.sub(symbol, s)
    return _V2_DASHES_RE.sub("-", normalize_latex_answer(s))


def _v2_text_key(s):
    """Whitespace-, `$`- and "x"/"×"-insensitive key for an exact text comparison
    ("2A" = "2 A", "$340,000" = "340000")."""
    key = re.sub(r"\s+", "", _v2_plain(s)).replace("$", "")
    return re.sub(r"(?<=\d)x(?=\d)", "×", key).strip(".")


def _v2_numbers(s):
    return [float(n) for n in _V2_NUMBER_RE.findall(_v2_plain(s))]


def _v2_match_boxed_value(boxed, options):
    """(letter, source) for a box that states an option's value rather than its
    letter: an exact match on the option text ("boxed_text"), else a box holding a
    single number that is the only number of exactly one option ("boxed_number":
    `\\boxed{9.0}` against "sekunde 9.0"). (None, None) if neither is unique."""
    letter = match_exact_option_text(boxed, options, normalizer=_v2_text_key)
    if letter is not None:
        return letter, "boxed_text"
    numbers = _v2_numbers(boxed)
    if len(numbers) == 1:
        hits = [label for label, text in options.items() if text and _v2_numbers(text) == numbers]
        if len(hits) == 1:
            return hits[0], "boxed_number"
    return None, None


def parse_mmlu_letter_v2(text, language=None, options=None, letters="ABCDEFGHIJ"):
    """Global MMLU letter parser used to rescore the paper's results. Returns
    (letter, source); letter is None when the answer does not parse. Only letters
    in `letters` count as answers (pass "ABCD" for Global MMLU, so "(I)" is not one).

    1. If the text has a `\\boxed{...}`, the LAST box decides and nothing else is
       consulted: a single letter (see _v2_boxed_letter) -> source "boxed"; else the
       box's value matched against `options`, a {letter: text} dict (see
       _v2_match_boxed_value) -> "boxed_text" / "boxed_number"; else (several
       letters, an empty box, an unmatched value) (None, "boxed_unparsed").
    2. No box, first tier with a match wins, last match within the tier:
       an answer-announcing phrase ("phrase"; parse_mmlu_letter's own tier),
       `(X)` ("paren"), `Option X` ("option"), a line starting `X) text` ("line"),
       the whole answer equal to one option's text ("text").
    3. No bare-letter fallback: (None, None).

    Differences from parse_mmlu_letter: `\\boxed{\\text{C}}`, `\\boxed{C. text}`,
    `Option D` and line-initial `C) text` parse; a stray `(D)` no longer overrides a
    later box; `\\boxed{B, D}` and an echoed empty `\\boxed{}` are unparsed rather
    than read from the surrounding option list; and an explicit answer phrase beats
    a parenthesised letter (on the Section 4 generations the two disagree on 105
    no-box answers: the phrase is right on 40, the parenthesis on 24)."""
    if not text or not isinstance(text, str):
        return None, None
    allowed = set(letters.upper())
    if options:
        options = {label: value for label, value in options.items() if label in allowed}

    boxed = extract_last_boxed(text)
    if boxed is not None:
        letter = _v2_boxed_letter(boxed)
        if letter in allowed:
            return letter, "boxed"
        if options and boxed.strip():
            letter, source = _v2_match_boxed_value(boxed, options)
            if letter is not None:
                return letter, source
        return None, "boxed_unparsed"

    folded = fold(strip_emphasis(text))
    hits = [(m.start(), m.group(1).upper())
            for pat in _mmlu_tier2_patterns(language) for m in pat.finditer(folded)]
    hits = [hit for hit in hits if hit[1] in allowed]
    if hits:
        return max(hits)[1], "phrase"
    for pattern, source, haystack in ((_V2_PAREN_RE, "paren", text),
                                      (_V2_OPTION_RE, "option", strip_emphasis(text)),
                                      (_V2_LINE_RE, "line", text)):
        found = [_v2_letter(letter) for letter in pattern.findall(haystack)]
        found = [letter for letter in found if letter in allowed]
        if found:
            return found[-1], source
    if options:
        letter = match_exact_option_text(text, options, normalizer=_v2_text_key)
        if letter is not None:
            return letter, "text"
    return None, None


def mmlu_text_match_letter(text, options):
    """Tier 3 for Global MMLU: an exact-text fallback for answers that state an
    option's words instead of its letter, tried only after parse_mmlu_letter
    finds nothing. Compares a `\\boxed{...}` span if present, else the raw
    answer text, against all four options -- normalized with
    normalize_latex_answer so LaTeX spacing/markup differences don't block an
    otherwise-exact match."""
    boxed = extract_boxed(text)
    candidate = boxed if boxed is not None else text
    return match_exact_option_text(candidate, options, normalizer=normalize_latex_answer)


def extract_boxed(text):
    """Return the contents of the first `\\boxed{...}` in `text` (brace-depth
    aware, so nested braces inside the answer don't truncate it early), or None
    if there is none."""
    start = text.find(r"\boxed{")
    if start == -1:
        return None
    i = start + len(r"\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        if depth > 0:
            out.append(c)
        i += 1
    return "".join(out)


# --- Global MMLU LaTeX normalization -----------------------------------------

_LATEX_TEXT_CMD_RE = re.compile(r"\\(?:text|mathrm|mathbf|textrm)\{([^{}]*)\}")
_LATEX_BLACKBOARD_RE = re.compile(r"\\(?:mathbb|Bbb)\s*\{?\s*([A-Za-z])\s*\}?")
_LATEX_FRAC_RE = re.compile(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}")
_LATEX_SPACING_RE = re.compile(r"\\[,;:! ]|\\quad\b|\\qquad\b|~")
_LATEX_SUPERSCRIPT_RE = re.compile(r"\^\{([^{}]*)\}")
_LATEX_DOLLAR_RE = re.compile(r"\\\$")
_LATEX_PERCENT_RE = re.compile(r"\\%")
_ZERO_WIDTH_CHARS = "\u200b\u200c\u200d\ufeff"
_DIGIT_GROUPING_RE = re.compile(r"(?<=\d)[,\s]+(?=\d)")


def normalize_latex_answer(s):
    """Clean common LaTeX/markdown decoration out of a boxed answer or an
    option's text so the two can be compared as plain strings. Applied to BOTH
    sides of a comparison (the version this replaces, in
    scripts/annotate_accuracy.py, only cleaned the boxed side)."""
    if s is None:
        return ""
    s = str(s)
    s = _LATEX_TEXT_CMD_RE.sub(r"\1", s)
    s = _LATEX_BLACKBOARD_RE.sub(r"\1", s)
    s = _LATEX_FRAC_RE.sub(r"\1/\2", s)
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = _LATEX_SUPERSCRIPT_RE.sub(r"^\1", s)
    s = _LATEX_SPACING_RE.sub(" ", s)
    s = s.replace(r"\times", "\u00d7").replace(r"\equiv", "\u2261")
    s = s.replace(r"\lor", "\u2228").replace(r"\land", "\u2227")
    # Unescape a LaTeX dollar sign. The pattern this replaces, r"\\$" (an anchor
    # for "backslash at end of string", not an escaped dollar), never fired.
    s = _LATEX_DOLLAR_RE.sub("$", s)
    s = _LATEX_PERCENT_RE.sub("%", s)
    s = unicodedata.normalize("NFKC", s)
    s = "".join(c for c in s if c not in _ZERO_WIDTH_CHARS)
    # Digit-grouping commas/spaces ("11\,070" / "30,000") shouldn't block a
    # match against the same number written without them.
    s = _DIGIT_GROUPING_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip().strip(".")
    return s.casefold()


# --- MMLU ProX Lite ------------------------------------------------------------

# The per-language answer suffix each MMLU ProX Lite prompt asks the model to end
# with -- verbatim MMLU_PROX_LANG_LIBS[lang][-1] from scripts/annotate_accuracy.py
# (kept in sync by tests/test_answer_parsing.py, which reads that file's source).
MMLU_PROX_ANSWER_SUFFIXES = {
    "en": "the answer is ({})",
    "ja": "答えは ({}) です",
    "zh": "答案是 ({})",
    "ko": "답은 ({})입니다",
    "fr": "La réponse est ({})",
    "de": "Die Antwort ist ({})",
    "es": "La respuesta es ({})",
    "pt": "A resposta é ({})",
    "sw": "Jibu ni ({})",
    "th": "คำตอบคือ ({})",
    "ar": "الإجابة هي ({})",
    "hi": "उत्तर है ({})",
    "bn": "উত্তর হল ({})",
}


@functools.lru_cache(maxsize=None)
def _mmlu_prox_pattern(language):
    # Only the text before "({})" is needed: the suffix's tail after the letter
    # (e.g. Japanese "です") is optional in practice.
    prefix = MMLU_PROX_ANSWER_SUFFIXES[language].split("({})")[0]
    words = [re.escape(w) for w in prefix.split()]
    return re.compile(r"\s*".join(words) + r"\s*\(?\s*([A-J])\s*\)?(?![A-Za-z])", re.IGNORECASE)


def parse_mmlu_prox_letter(text, language):
    """MMLU ProX Lite letter parser: the language's own answer suffix ("the answer
    is (X)", "الإجابة هي (X)", ...) followed by a letter A-J, parentheses optional.
    This is the original scripts/annotate_accuracy.py get_correctness_mmlu_prox()
    rule (commit 85649961), with three changes: the LAST match wins (the first can
    be a restated instruction, especially in gemma's untrimmed generations),
    matching is case-insensitive, and whitespace inside the suffix is flexible
    ("答案是(G)"). Returns the uppercase letter, or None."""
    if not text:
        return None
    matches = _mmlu_prox_pattern(language).findall(text)
    return matches[-1].upper() if matches else None
