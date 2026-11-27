#!/usr/bin/env python
# recode_csw_rows.py
#
# Read-only, additive recoder for the rows notebooks/pooled-lmer.R and
# notebooks/global-piqa-interventions-forest.R currently drop with
#     drop_na(i_index, m_index, cmi, memory, burstiness, fluency_rating, accuracy_rating)

# GROUND TRUTH for "did this trace's reasoning code-switch at all" (intra_reasoning_csw)
# comes from the INSTANCE-level (sentence-level) LID pipeline.
# When instance-level LID finds exactly ONE language, the word-level tags are first
# relabelled to that language (recode_row() / monolingual_lids()), and the corrected
# tags drive both the six metrics and boundary_fields() 
#
# Instance-level LID has NO positional information (it's a set of languages found
# somewhere in <think>, not an ordered sequence), so a switch at each boundary is
# determined as a hybrid:
#   - exactly one language detected -> compare it directly against the prompt/answer
#     language (unambiguous: if the whole reasoning is one language, that's the
#     language present at both boundaries).
#   - two or more languages detected (intra_reasoning_csw=1) -> instance-level alone
#     can't say which language sits at which end, so this falls back to WORD-level
#     LID's first/last non-INDEPENDENT tag to resolve position.
#
# It never overwrites: every recoded file is written to a NEW output directory
# (--out-dir) via an atomic temp-file-then-rename, and an existing output file there
# is left untouched (so a partial or interrupted run can just be re-run). The
# postprocessed-results-*/ files this script reads are themselves never modified.
#
# Usage:
#   python scripts/recode_csw_rows.py \
#       --launcher-root shell/output-analysis/prep-lmer \
#       --instance-lid-root shell/output-analysis/instance-lid \
#       --out-dir postprocessed-results-test-recoded \
#       --framing native
#
#   python scripts/recode_csw_rows.py \
#       --launcher-root shell/output-analysis/global-piqa-nonparallel/prep-lmer \
#       --instance-lid-root shell/output-analysis/global-piqa-nonparallel/instance-lid \
#       --out-dir postprocessed-results-global-piqa-nonparallel-recoded \
#       --framing english
#
# --framing native|english sets the whole directory's prompt/answer-language design
# assumption (see boundary_fields()):
#   native  -- the prompt and the answer are both in the target language (Global MMLU;
#              Global PIQA with native/translated instructions).
#   english -- the prompt ends in English, and (no real answer-language LID exists --
#              see boundary_fields()'s docstring) the answer is assumed English by
#              design (Global PIQA, English-framed).

import argparse
import glob
import json
import math
import os
import re
import shlex

from get_csw_metrics import cmi, m_index, i_index, burstiness, memory, matrix

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METRIC_KEYS = ("cmi", "m_index", "i_index", "burstiness", "memory", "matrix")

# prep_lmer_data.py flags that take no value (argparse action='store_true').
_BOOLEAN_FLAGS = {"supported", "mt_used", "tokenize"}

# lid.py flags that take no value (argparse action='store_true'), relevant to the
# "lid" task's own call shape.
_LID_BOOLEAN_FLAGS = {"filter_reasoning", "filter_correct", "debug"}

_KNOWN_INSTANCE_LID_FILENAMES = ("lid-outputs-post.jsonl", "lid-outputs-postprocessed.jsonl",
                                 "lid-outputs-processed.jsonl")


class MissingInstanceLidError(ValueError):
    """Raised when a non-empty reasoning trace has no instance-level LID signal at
    all: absent from the instance-lid file, or every sentence in it came back
    "None". Per policy this is a data problem to investigate, not something to
    silently zero -- a genuinely empty <think></think> is the only case
    scripts/postprocess_lid.py is expected to have no row for (empty_reasoning=1).
    The other known, expected case -- a truncated generation with no closing
    </think> at all -- is caught by is_truncated_generation() and dropped BEFORE
    this would ever fire; see that function's docstring."""
    pass


def is_truncated_generation(content):
    """True iff `content` has no closing "</think>" tag at all -- in the usual case,
    the generation was cut off by the max-token limit before the model finished
    reasoning, so no final answer was ever produced either (matches
    scripts/answer_parsing.classify_parse_failure()'s own "no_thinking_terminator"
    category, which also checks only for the terminator's absence).

    Deliberately checks ONLY for "</think>" -- not whether "<think>" is present. An
    earlier version required both, on the untested assumption that
    prep_lmer_data.py's --thinking-field fallback content never carries the opening
    tag and so should fall through untouched. Checked against real data
    (postprocessed-results-test/base-ms-llama-test-v13-post.jsonl): "<think>" is
    ALSO absent from complete, correctly-parsed rows in that file (e.g.
    conceptual_physics/test/86 has "</think>" but never "<think>"), so requiring the
    opening tag meant truncated rows there were never detected at all -- they fell
    straight through into MissingInstanceLidError.

    scripts/get_word_lid.py:88-91 (`content.replace("<think>", "").split("</think>")
    [0]`) treats a missing "</think>" as "the whole content is reasoning" (str.split
    on an absent separator returns the whole string), so word_lids is non-empty for
    these rows -- NOT empty_reasoning. scripts/lid.py's parse_content() does the
    OPPOSITE: no closing tag means thinking="" (the whole content becomes the
    unparseable "answer" instead), so these rows structurally never get an
    instance-level LID entry. That is a known, expected pipeline inconsistency
    between two independently-written scripts, not the MissingInstanceLidError
    anomaly -- per policy, these rows are dropped entirely (recode_file()) rather
    than raising or being coded either way.

    Accepted trade-off: this also drops the rare complete-but-untagged row -- one
    that legitimately reaches a real, correct answer but never happens to contain
    the literal substring "</think>" (e.g. elementary_mathematics/test/293 in the
    file above, ending cleanly in "\\boxed{D}"). scripts/lid.py has the identical
    blind spot for these rows, so there's no instance-level signal for them either
    way; rather than try to heuristically guess truncated-vs-complete from content
    alone, this treats "no signal available" uniformly."""
    return "</think>" not in (content or "")


def strip_independent(lids):
    """Every metric/boundary check ignores INDEPENDENT tags (numbers, punctuation,
    mentions, ...) the same way get_csw_metrics.py's i_index/burstiness/memory do."""
    return [lid for lid in lids if lid != "INDEPENDENT"]


def boundary_langs(lids):
    """The first and last non-INDEPENDENT WORD-LEVEL tag in the reasoning, or
    (None, None) if there are none. "OTHER" counts as a real, distinct language here
    -- only INDEPENDENT is ignored. Used only as the positional fallback when
    instance-level LID detects more than one language (see boundary_fields())."""
    real = strip_independent(lids)
    if not real:
        return None, None
    return real[0], real[-1]


def intra_switches(lids):
    """Number of adjacent-tag changes within the reasoning at the WORD level,
    ignoring INDEPENDENT tokens -- the same count that is the numerator of
    i_index(), and is > 0 exactly when burstiness()/memory() are not NaN. This is a
    diagnostic (word_lid_csw below), not the ground truth -- see module docstring."""
    real = strip_independent(lids)
    return sum(1 for i in range(1, len(real)) if real[i] != real[i - 1])


def _clean_instance_lid(raw):
    """Lowercased instance-level language codes, "None" (case-insensitive) removed,
    order-preserving de-dup (not sorted; boundary_pattern sorts for display)."""
    seen = []
    for tag in raw or []:
        text = str(tag).strip()
        if text.lower() == "none":
            continue
        low = text.lower()
        if low not in seen:
            seen.append(low)
    return seen


def boundary_fields(lids, instance_lid, language, framing):
    """Where a trace switches: prompt->reasoning, within the reasoning, and
    reasoning->answer.

    `instance_lid` is the raw predicted_lid list for this row from the instance-level
    LID pipeline (scripts/postprocess_lid.py) -- possibly containing "None", possibly
    empty. `lids` is the WORD-level per-word tag list (scripts/get_word_lid.py),
    unchanged in role from before: it still drives the six recomputed metrics, plus
    the positional fallback described below and a couple of diagnostic fields.

    Boundary languages (prompt_end_lang/answer_lang) are NOT re-detected with a new
    LID pass -- they come from the prompt design:
      - "native": the prompt and the answer are both in `language` (Global MMLU;
        Global PIQA with native/translated instructions).
      - "english": the prompt ends in English. There is no real answer-language LID
        anywhere in this pipeline (scripts/get_word_lid.py only labels the <think>
        section; scripts/lid.py's parse_content() splits out "answer" but never LIDs
        it) -- so the answer language defaults to English, per the
        "The best answer is: X" template, and is marked answer_lang_source="design".

    intra_reasoning_csw (GROUND TRUTH, from instance-level LID):
      1 iff the cleaned instance_lid has more than one distinct language, else 0.

    Boundary switches (hybrid -- see module docstring for why):
      - empty reasoning (`lids` is empty): both switches 0.
      - exactly one instance-level language: compared directly against
        prompt_end_lang/answer_lang.
      - two or more instance-level languages: falls back to WORD-level LID's
        first/last non-INDEPENDENT tag (boundary_langs(lids)) to resolve position.
        If word-level LID has no real tokens at all despite instance-level finding
        multiple languages (a rare detector disagreement), that side defaults to a
        switch (1) -- there is no positional evidence to say otherwise.

    Raises MissingInstanceLidError if the reasoning is non-empty but instance_lid
    has no real (non-"None") language at all -- see that class's docstring.
    """
    if framing not in ("native", "english"):
        raise ValueError("framing must be 'native' or 'english', got {!r}".format(framing))

    if framing == "native":
        prompt_end_lang = language.upper()
        answer_lang = language.upper()
    else:
        prompt_end_lang = "EN"
        answer_lang = "EN"
    answer_lang_source = "design"

    empty_reasoning = 1 if len(lids) == 0 else 0
    cleaned_instance = _clean_instance_lid(instance_lid)
    n_instance_langs = len(cleaned_instance)
    intra_reasoning_csw = 1 if n_instance_langs > 1 else 0

    if not empty_reasoning and n_instance_langs == 0:
        raise MissingInstanceLidError(
            "non-empty reasoning has no instance-level LID signal (absent from the "
            "instance-lid file, or every sentence was \"None\")"
        )

    word_first, word_last = boundary_langs(lids)
    n_intra_switches = intra_switches(lids)
    word_lid_csw = 1 if n_intra_switches > 0 else 0
    memory_value = memory(lids)
    memory_defined = 0 if isinstance(memory_value, float) and math.isnan(memory_value) else 1

    if empty_reasoning:
        switch_prompt_reasoning = 0
        switch_reasoning_answer = 0
    elif n_instance_langs == 1:
        tag = cleaned_instance[0]
        switch_prompt_reasoning = int(prompt_end_lang.lower() != tag)
        switch_reasoning_answer = int(answer_lang.lower() != tag)
    else:
        # n_instance_langs > 1: instance-level alone can't say which language is at
        # which end -- fall back to word-level position.
        switch_prompt_reasoning = 1 if word_first is None else int(prompt_end_lang.lower() != word_first.lower())
        switch_reasoning_answer = 1 if word_last is None else int(answer_lang.lower() != word_last.lower())

    n_switches_total = intra_reasoning_csw + switch_prompt_reasoning + switch_reasoning_answer
    any_csw = 1 if n_switches_total > 0 else 0

    if empty_reasoning:
        boundary_pattern = "{}|EMPTY|{}".format(prompt_end_lang, answer_lang)
    else:
        langs_str = ",".join(sorted(cleaned_instance)) if cleaned_instance else "?"
        boundary_pattern = "{}->[{}]({})->{}".format(
            prompt_end_lang, langs_str, "CSW" if intra_reasoning_csw else "mono", answer_lang,
        )

    return {
        "prompt_end_lang": prompt_end_lang,
        "answer_lang": answer_lang,
        "answer_lang_source": answer_lang_source,
        "instance_lid": cleaned_instance,
        "n_instance_langs": n_instance_langs,
        "word_lid_first_lang": word_first,
        "word_lid_last_lang": word_last,
        "word_lid_csw": word_lid_csw,
        "empty_reasoning": empty_reasoning,
        "switch_prompt_reasoning": switch_prompt_reasoning,
        "switch_reasoning_answer": switch_reasoning_answer,
        "n_intra_switches": n_intra_switches,
        "intra_reasoning_csw": intra_reasoning_csw,
        "memory_defined": memory_defined,
        "n_switches_total": n_switches_total,
        "any_csw": any_csw,
        "boundary_pattern": boundary_pattern,
    }


def monolingual_lids(lids, tag):
    """`lids` with every non-INDEPENDENT tag relabelled to `tag` (uppercased to match
    word-level tag style). INDEPENDENT tokens are kept, so cmi/m_index denominators
    are unchanged."""
    tag = tag.upper()
    return [lid if lid == "INDEPENDENT" else tag for lid in lids]


def recode_row(row, lids, instance_lid, language, framing):
    """Return a new row: the six CSW metric keys recomputed with the fixed
    get_csw_metrics.py functions, the boundary_fields() keys added, and every other
    key copied through unchanged. `row` itself is not mutated. Propagates
    MissingInstanceLidError from boundary_fields() (see there).

    Instance-level LID is the ground truth for whether the reasoning code-switched:
    when it finds exactly one language, the word-level tags are first relabelled to
    that language (monolingual_lids()), and the corrected tags drive BOTH the metrics
    and boundary_fields() -- so a trace instance-level calls monolingual always gets
    cmi = m_index = i_index = 0, burstiness = memory = NaN, a single matrix language,
    and word_lid_csw = 0, however the word-level detector disagreed. With two or more
    instance-level languages (or none), the raw word-level tags are used unchanged."""
    cleaned_instance = _clean_instance_lid(instance_lid)
    if len(cleaned_instance) == 1:
        lids = monolingual_lids(lids, cleaned_instance[0])
    new_row = dict(row)
    new_row["cmi"] = cmi(lids)
    new_row["m_index"] = m_index(lids)
    new_row["i_index"] = i_index(lids)
    new_row["burstiness"] = burstiness(lids)
    new_row["memory"] = memory(lids)
    new_row["matrix"] = matrix(lids)
    new_row.update(boundary_fields(lids, instance_lid, language=language, framing=framing))
    return new_row


def _read_call_blocks(sh_path, marker, include_commented=False):
    """Every `python ... <marker> \\` call in a shell launcher script, each joined
    from its backslash-continuation lines and shlex-tokenized (so quoted values like
    --condition "Base reasoning model" survive intact). `marker` is a substring
    identifying the script being invoked (e.g. "prep_lmer_data.py", "lid.py").
    include_commented=True also reads calls that have been commented out with a
    leading "#" (a one-time concat_input_jsonl.py step is usually commented out
    after it ran, but still records which manifest the job used)."""
    with open(sh_path) as f:
        lines = f.readlines()
    if include_commented:
        lines = [re.sub(r"^\s*#\s?", "", line) for line in lines]

    blocks = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped_start = line.lstrip()
        if stripped_start.startswith("#"):
            i += 1
            continue
        if marker not in line or not stripped_start.startswith("python"):
            i += 1
            continue

        block_lines = []
        while i < n:
            raw = lines[i].rstrip("\n").rstrip()
            continues = raw.endswith("\\")
            if continues:
                raw = raw[:-1].rstrip()
            block_lines.append(raw)
            i += 1
            if not continues:
                break

        blocks.append(shlex.split(" ".join(block_lines)))

    return blocks


def _parse_call_tokens(tokens):
    """tokens[0]/[1] are the interpreter and the prep_lmer_data.py path; the first two
    non-flag tokens after that are (input_file, output_file) (prep_lmer_data.py's own
    positional argparse order); everything else is a --flag [value] pair."""
    positional = []
    flags = {}
    i = 2
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--"):
            key = token[2:]
            if key in _BOOLEAN_FLAGS:
                flags[key] = True
                i += 1
            else:
                flags[key] = tokens[i + 1] if i + 1 < len(tokens) else None
                i += 2
        else:
            positional.append(token)
            i += 1
    return {
        "input_file": positional[0] if len(positional) > 0 else None,
        "output_file": positional[1] if len(positional) > 1 else None,
        "language": flags.get("language"),
        "word_lid": flags.get("word_lid"),
        "model": flags.get("model"),
    }


def parse_prep_lmer_calls(sh_path):
    """Every `python .../prep_lmer_data.py \\` call in a launcher script. Returns a
    list of dicts with input_file/output_file/language/word_lid/model (any of which
    may be None if that call didn't set it)."""
    return [_parse_call_tokens(tokens) for tokens in _read_call_blocks(sh_path, "prep_lmer_data.py")]


def find_prep_lmer_launchers(launcher_root):
    return sorted(glob.glob(os.path.join(launcher_root, "**", "*.sh"), recursive=True))


def load_word_lid_map(word_lid_path):
    """{id: word_lids} for every row in a word-lid jsonl file (scripts/get_word_lid.py's
    output)."""
    id_to_lids = {}
    with open(word_lid_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            id_to_lids[record["id"]] = record.get("word_lids", [])
    return id_to_lids


# --- Instance-level LID launcher discovery ------------------------------------
#
# Instance-level rows are matched to a prep-lmer call by the GENERATION FILE they
# were labelled from (their source_file, stamped by concat_input_jsonl.py with the
# input's basename), never by (language, model). The real launcher trees have
# several launchers per cell -- stale per-condition launchers on older generations,
# one-off re-runs -- and mislabeled --generator values (am/phi/phi-all.sh and
# sw/phi/phi-sw.sh both say Qwen/Qwen3-8B while processing Phi's data), so a
# model-keyed, last-launcher-wins index silently picked the wrong file. Output
# files are taken from each launcher's own postprocess_lid.py call, so their
# names (lid-outputs-post.jsonl, -postprocessed, -processed, -gathered, ...) never
# have to be guessed.

_SHELL_VAR_RE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")


class AmbiguousInstanceLidError(ValueError):
    """Raised when two instance-level LID files both label the same generation file
    and --generator doesn't single one out (see resolve_instance_lid())."""
    pass


def _shell_vars(sh_path):
    """Top-level NAME=value assignments in a launcher (LID_DIR=..., MANIFEST=...),
    with one layer of matching quotes stripped."""
    shell_vars = {}
    with open(sh_path) as f:
        for line in f:
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(\S.*)$", line.strip())
            if m:
                value = m.group(2).strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                    value = value[1:-1]
                shell_vars[m.group(1)] = value
    return shell_vars


def _expand(value, shell_vars):
    """Substitute $NAME / ${NAME} from shell_vars; unknown names are left as-is."""
    if value is None:
        return None
    return _SHELL_VAR_RE.sub(lambda m: shell_vars.get(m.group(1), m.group(0)), value)


def _resolve(path, repo_root):
    if path is None:
        return None
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(repo_root, path))


def _parse_lid_call_tokens(tokens):
    """A `python .../lid.py <input> --flag value ...` call: its single positional
    input file plus the flags this module needs."""
    flags = {}
    positional = []
    i = 2
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--"):
            key = token[2:]
            if key in _LID_BOOLEAN_FLAGS:
                flags[key] = True
                i += 1
            else:
                flags[key] = tokens[i + 1] if i + 1 < len(tokens) else None
                i += 2
        else:
            positional.append(token)
            i += 1
    return {"input": positional[0] if positional else None, "generator": flags.get("generator"),
            "output_dir": flags.get("output_dir"), "task": flags.get("task")}


def parse_instance_lid_launcher(sh_path):
    """Every `lid.py ... --task lid` call in an instance-lid launcher script, as
    dicts with `input`, `generator` (the full HF model id as written -- which is
    sometimes wrong, see above) and `output_dir`, with shell variables such as
    "$LID_DIR" expanded from the launcher's own assignments. Non-"lid"-task calls
    (and postprocess_lid.py, which also contains "lid.py") are skipped."""
    shell_vars = _shell_vars(sh_path)
    calls = []
    for tokens in _read_call_blocks(sh_path, "lid.py"):
        if os.path.basename(tokens[1]) != "lid.py":
            continue
        parsed = _parse_lid_call_tokens(tokens)
        if parsed["task"] != "lid":
            continue
        calls.append({"input": _expand(parsed["input"], shell_vars), "generator": parsed["generator"],
                      "output_dir": _expand(parsed["output_dir"], shell_vars)})
    return calls


def _launcher_manifest(sh_path, lid_input, shell_vars, repo_root):
    """The manifest (.txt list of generation files) a launcher concatenated into its
    lid.py input: from a concat_input_jsonl.py call -- often commented out after it
    ran once -- preferring the one whose --output is `lid_input`; else a .txt next
    to `lid_input` with the same stem (am/qwen-all.sh: qwen-am.jsonl/qwen-am.txt)."""
    fallback = None
    for tokens in _read_call_blocks(sh_path, "concat_input_jsonl.py", include_commented=True):
        if len(tokens) < 3:
            continue
        manifest = _resolve(_expand(tokens[2], shell_vars), repo_root)
        output = None
        if "--output" in tokens and tokens.index("--output") + 1 < len(tokens):
            output = _resolve(_expand(tokens[tokens.index("--output") + 1], shell_vars), repo_root)
        if output is not None and output == lid_input:
            return manifest
        fallback = fallback or manifest
    if fallback is not None:
        return fallback
    if lid_input and lid_input.endswith(".jsonl"):
        candidate = lid_input[:-len(".jsonl")] + ".txt"
        if os.path.exists(candidate):
            return candidate
    return None


def _launcher_outputs(sh_path, repo_root):
    """[(output_path, generator, lid_input, manifest)] for every instance-level LID
    file a launcher produces: each postprocess_lid.py call's output, paired with the
    lid.py call whose --output_dir holds that call's input; then, for any lid.py
    call with no postprocess_lid.py call of its own (id/*-all.sh), whichever
    _KNOWN_INSTANCE_LID_FILENAMES exists in its output directory."""
    shell_vars = _shell_vars(sh_path)
    lid_calls = []
    for call in parse_instance_lid_launcher(sh_path):
        lid_calls.append({"input": _resolve(call["input"], repo_root), "generator": call["generator"],
                          "output_dir": _resolve(call["output_dir"], repo_root)})

    outputs = []
    paired = set()
    for tokens in _read_call_blocks(sh_path, "postprocess_lid.py"):
        if len(tokens) < 4:
            continue
        pp_input = _resolve(_expand(tokens[2], shell_vars), repo_root)
        pp_output = _resolve(_expand(tokens[3], shell_vars), repo_root)
        match = [i for i, c in enumerate(lid_calls) if c["output_dir"] == os.path.dirname(pp_input)]
        if not match and len(lid_calls) == 1:
            match = [0]
        call = lid_calls[match[0]] if match else {"generator": None, "input": None}
        if match:
            paired.add(match[0])
        outputs.append((pp_output, call["generator"], call["input"]))

    for i, call in enumerate(lid_calls):
        if i in paired or call["output_dir"] is None:
            continue
        for fname in _KNOWN_INSTANCE_LID_FILENAMES:
            candidate = os.path.join(call["output_dir"], fname)
            if os.path.exists(candidate):
                outputs.append((candidate, call["generator"], call["input"]))
                break

    return [(path, generator, lid_input, _launcher_manifest(sh_path, lid_input, shell_vars, repo_root))
            for path, generator, lid_input in outputs]


def _split_on_id_restart(rows):
    """Consecutive blocks of rows, starting a new block whenever a sample_id repeats
    within the current one -- each condition's block walks the same question ids."""
    blocks = []
    seen = set()
    for row in rows:
        if not blocks or row["sample_id"] in seen:
            blocks.append([])
            seen = set()
        blocks[-1].append(row)
        seen.add(row["sample_id"])
    return blocks


def _attribute_rows(path, lid_input, manifest):
    """{generation-file basename: {sample_id: predicted_lid}} for one instance-level
    LID file. A row's source_file names its generation file; a missing source_file
    (a single-condition launcher run straight on the generation file) means
    lid.py's own input. Any other value is a placeholder -- am/qwen-all.sh and
    am/phi/phi-all.sh stamped every row "input_path" -- and those rows are split
    where the sample_id sequence restarts and paired with the manifest's entries in
    order, which must give exactly one block per entry."""
    by_source = {}
    placeholder = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            source = row.get("source_file")
            if source is None:
                if lid_input is None:
                    continue
                key = os.path.basename(lid_input)
            elif str(source).endswith(".jsonl"):
                key = os.path.basename(source)
            else:
                placeholder.append(row)
                continue
            by_source.setdefault(key, {})[row["sample_id"]] = row.get("predicted_lid", [])

    if placeholder:
        if manifest is None or not os.path.exists(manifest):
            raise ValueError("{}: {} row(s) have a placeholder source_file ({!r}) and no manifest was found "
                             "to attribute them to generation files".format(
                                 path, len(placeholder), placeholder[0].get("source_file")))
        with open(manifest) as f:
            entries = [os.path.basename(line.strip()) for line in f if line.strip()]
        blocks = _split_on_id_restart(placeholder)
        if len(blocks) != len(entries):
            raise ValueError("{}: {} blocks of placeholder-source_file rows (split where the sample_id "
                             "sequence restarts) but {} entries in manifest {}".format(
                                 path, len(blocks), len(entries), manifest))
        for entry, block in zip(entries, blocks):
            labels = by_source.setdefault(entry, {})
            for row in block:
                labels[row["sample_id"]] = row.get("predicted_lid", [])

    return by_source


def build_instance_lid_index(instance_lid_root, repo_root=None, log=print):
    """{generation-file basename: [{"path", "generator", "labels"}]} over every
    instance-level LID file produced by a launcher under instance_lid_root, where
    labels is {sample_id: predicted_lid}. A file a launcher would write but that
    doesn't exist (job never run) is skipped; a file referenced by more than one
    launcher is read once. Use resolve_instance_lid() to look a cell up."""
    repo_root = repo_root or REPO_ROOT
    files = {}
    for sh_path in sorted(glob.glob(os.path.join(instance_lid_root, "**", "*.sh"), recursive=True)):
        for path, generator, lid_input, manifest in _launcher_outputs(sh_path, repo_root):
            if path not in files and os.path.exists(path):
                files[path] = (generator, lid_input, manifest)

    index = {}
    for path, (generator, lid_input, manifest) in files.items():
        for source, labels in _attribute_rows(path, lid_input, manifest).items():
            index.setdefault(source, []).append({"path": path, "generator": generator, "labels": labels})
    return index


def resolve_instance_lid(index, source_basename, model):
    """{sample_id: predicted_lid} for one generation file, or None if no
    instance-level LID file labels it. When several files do (hi/llama/llama-hi.txt
    listed Qwen's strategic-csw file, so both Hindi jobs labelled it), the one whose
    launcher's --generator equals `model` wins; if that still isn't exactly one,
    AmbiguousInstanceLidError."""
    candidates = index.get(source_basename, [])
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]["labels"]
    matching = [c for c in candidates if c["generator"] == model]
    if len(matching) == 1:
        return matching[0]["labels"]
    raise AmbiguousInstanceLidError(
        "{} is labelled by {} instance-level LID files and --generator doesn't single one out for {}: {}".format(
            source_basename, len(candidates), model, ", ".join(c["path"] for c in candidates)))


def recode_file(post_path, word_lid_path, instance_lid_map, language, framing, dest_path, log=print,
                drop_truncated=True, drop_missing_instance_lid=False):
    """Recode one postprocessed-results-*/*.jsonl file to dest_path. Returns the
    number of rows written.

    Writes to a temp file first and only renames it to dest_path once every row has
    recoded cleanly. A MissingInstanceLidError on any row aborts the WHOLE file
    (collecting every offending id first, so the raised message lists all of them at
    once) without ever creating dest_path -- so a re-run of recode_directory()'s
    idempotent skip-if-exists check never mistakes a partial/broken file for a
    completed one.

    Truncated-generation rows (is_truncated_generation(row["content"])) are
    dropped entirely BEFORE any word-lid/instance-lid lookup or MissingInstanceLidError
    check -- see that function's docstring for why they can never have an
    instance-level LID entry, and why that's expected rather than an error.
    drop_truncated=False turns this off, for inputs whose content holds only the
    thinking text and so never contains "</think>" (the taxonomy corpus -- see
    scripts/recode_taxonomy_rows.py).

    drop_missing_instance_lid=True drops (and logs, by id) the rows that would raise
    MissingInstanceLidError instead of aborting the file -- opt-in, used only for the
    taxonomy corpus, where 12 my/th traces came back from the instance-level LID
    judge with no language at all."""
    id_to_lids = load_word_lid_map(word_lid_path)

    n_written = 0
    n_unmatched_word_lid = 0
    n_truncated = 0
    missing_instance_ids = []

    dest_dir = os.path.dirname(dest_path) or "."
    os.makedirs(dest_dir, exist_ok=True)
    tmp_path = dest_path + ".tmp"

    with open(post_path) as fin, open(tmp_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_id = row.get("id")

            if drop_truncated and is_truncated_generation(row.get("content")):
                n_truncated += 1
                continue  # no final answer was ever produced -- dropped, not coded

            lids = id_to_lids.get(row_id)
            if lids is None:
                lids = []
                n_unmatched_word_lid += 1
            instance_lid = instance_lid_map.get(row_id, [])

            try:
                new_row = recode_row(row, lids, instance_lid, language=language, framing=framing)
            except MissingInstanceLidError:
                missing_instance_ids.append(row_id)
                continue

            fout.write(json.dumps(new_row) + "\n")
            n_written += 1

    if missing_instance_ids and drop_missing_instance_lid:
        log("  {}: {} row(s) with no instance-level LID signal dropped: {}".format(
            os.path.basename(post_path), len(missing_instance_ids),
            ", ".join(str(i) for i in missing_instance_ids)))
        missing_instance_ids = []
    if missing_instance_ids:
        os.remove(tmp_path)
        preview = ", ".join(str(i) for i in missing_instance_ids[:20])
        if len(missing_instance_ids) > 20:
            preview += ", ..."
        raise MissingInstanceLidError(
            "{}: {} row(s) with non-empty reasoning have no instance-level LID signal "
            "(absent from the instance-lid file, or every sentence was \"None\"): {}".format(
                os.path.basename(post_path), len(missing_instance_ids), preview
            )
        )

    os.replace(tmp_path, dest_path)

    if n_unmatched_word_lid:
        log("  {}: {} of {} rows had no matching word-lid id".format(
            os.path.basename(post_path), n_unmatched_word_lid, n_written))
    if n_truncated:
        log("  {}: {} truncated-generation row(s) dropped (no closing </think>, no final answer)".format(
            os.path.basename(post_path), n_truncated))
    return n_written


def recode_directory(launcher_root, instance_lid_root, out_dir, framing, repo_root=None, log=print):
    """Recode every postprocessed file reachable from the prep_lmer_data.py calls
    under launcher_root, writing to out_dir. Never overwrites an existing file in
    out_dir (skip, so a run can be safely repeated). Skips (with a logged message)
    any call whose postprocessed input, word-lid file, or instance-level LID file
    (built from instance_lid_root) can't be found -- e.g. the Yoruba
    native-bridge/synthetic-csw cells that were never generated (see
    scripts/audit_dropped_csw_rows.py's EXPECTED_EMPTY_CELLS), or a cell whose
    instance-lid job hasn't been run yet. That is a whole-cell coverage gap, distinct
    from a MissingInstanceLidError raised by recode_file() for a specific row inside
    an otherwise-found file -- the latter is not caught here and aborts the run.
    Returns the total number of rows written across all files."""
    repo_root = repo_root or REPO_ROOT
    instance_index = build_instance_lid_index(instance_lid_root, repo_root=repo_root, log=log)
    total_written = 0

    for sh_path in find_prep_lmer_launchers(launcher_root):
        for call in parse_prep_lmer_calls(sh_path):
            output_file = call["output_file"]
            language = call["language"]
            word_lid = call["word_lid"]
            model = call["model"]
            input_file = call["input_file"]
            if None in (output_file, language, word_lid, model, input_file):
                log("skip (incomplete call, missing output_file/language/word_lid/model/input_file) in {}".format(sh_path))
                continue

            post_path = output_file if os.path.isabs(output_file) else os.path.join(repo_root, output_file)
            dest_path = os.path.join(out_dir, os.path.basename(output_file))

            if os.path.exists(dest_path):
                continue  # idempotent: never overwrite an existing recoded file
            if not os.path.exists(post_path):
                log("skip (no postprocessed file): {}".format(post_path))
                continue
            if not os.path.exists(word_lid):
                log("skip (no word-lid file): {}".format(word_lid))
                continue

            source_basename = os.path.basename(input_file)
            instance_lid_map = resolve_instance_lid(instance_index, source_basename, model)
            if instance_lid_map is None:
                log("skip (no instance-level LID file labels {}): {}".format(source_basename, output_file))
                continue

            n_written = recode_file(post_path, word_lid, instance_lid_map, language, framing, dest_path, log=log)
            total_written += n_written

    return total_written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher-root", required=True,
                         help="Directory tree of prep-lmer launcher .sh scripts to read "
                              "(e.g. shell/output-analysis/prep-lmer or "
                              "shell/output-analysis/global-piqa-nonparallel/prep-lmer)")
    parser.add_argument("--instance-lid-root", required=True,
                         help="Directory tree of instance-lid launcher .sh scripts to read "
                              "(e.g. shell/output-analysis/instance-lid or "
                              "shell/output-analysis/global-piqa-nonparallel/instance-lid)")
    parser.add_argument("--out-dir", required=True,
                         help="New directory to write recoded *.jsonl files to. Never "
                              "overwrites an existing output file there.")
    parser.add_argument("--framing", required=True, choices=["native", "english"])
    args = parser.parse_args()

    total = recode_directory(args.launcher_root, args.instance_lid_root, args.out_dir, args.framing)
    print("Wrote {} rows total to {}".format(total, args.out_dir))


if __name__ == "__main__":
    main()
