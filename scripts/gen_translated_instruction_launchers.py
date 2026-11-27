# gen_translated_instruction_launchers.py
#
# Derives the "translated instructions" Global PIQA launcher trees from the existing
# ones, so the two can never drift apart:
#
#   shell/eval/global-piqa/                     -> shell/eval/global-piqa-translated-instructions/
#   shell/compute-metrics/global-piqa-nonparallel
#                                               -> shell/compute-metrics/global-piqa-nonparallel-translated-instructions/
#   shell/output-analysis/global-piqa-nonparallel/prep-lmer
#                                               -> shell/output-analysis/global-piqa-nonparallel-translated-instructions/prep-lmer
#   shell/output-analysis/global-piqa-nonparallel/{instance-lid,csw-acc,csw-fluency,word-lid}
#                                               -> shell/output-analysis/global-piqa-nonparallel-translated-instructions/{...}
#
# English (en) leaves are skipped: translating English instructions is a no-op.
#
# Eval leaves:   add `--instruction_language "<same code as --language>"` and insert a
#                `translated-instructions` path segment before the final
#                `global-piqa-nonparallel` of --output_dir (compute_metrics.py still
#                requires the generations dir to END with `global-piqa-nonparallel`).
# Scoring leaves: same path segment in --generations; --output and the parsing-out log
#                get a `-translated-instructions` suffix so they cannot collide with the
#                existing cells (compile_global_piqa_accuracy.py globs
#                `*global-piqa-nonparallel.jsonl`).
# prep-lmer leaves: read the retargeted compute-metrics output and write to
#                postprocessed-results-global-piqa-nonparallel-translated-instructions/
#                (never the committed postprocessed-results-global-piqa-nonparallel/). The
#                --word_lid/--accuracy_ratings/--fluency_ratings inputs are RETARGETED (not
#                dropped) at the matching translated-instructions side-pipeline leaves' outputs.
# Side-pipeline leaves (instance-lid/csw-acc/csw-fluency/word-lid) and their .txt manifests:
#                every occurrence of the literal "global-piqa-nonparallel" is suffixed with
#                "-translated-instructions" -- these leaves' artifacts (csw-ids-*, csw-outputs-*,
#                accuracy-outputs-*, fluency-outputs-*, word-lid-*) are named only for the
#                dataset and land in the SAME per-condition model directory as the
#                English-scaffolded cells, so this is what keeps the two variants apart. A
#                `-ti` suffix is also appended to a leaf's `#SBATCH --job-name=` (word-lid
#                leaves have none -- a no-op there).
#
# Usage:
#   python scripts/gen_translated_instruction_launchers.py --write   # (re)generate every tree
#   python scripts/gen_translated_instruction_launchers.py --check   # exit 1 if any tree drifted
import argparse
import os
import re
import stat
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OA = "shell/output-analysis/global-piqa-nonparallel"
_OA_TI = "shell/output-analysis/global-piqa-nonparallel-translated-instructions"
TREES = [
    # (source root, destination root, transform name, file extensions)
    ("shell/eval/global-piqa", "shell/eval/global-piqa-translated-instructions", "eval", (".sh",)),
    ("shell/compute-metrics/global-piqa-nonparallel",
     "shell/compute-metrics/global-piqa-nonparallel-translated-instructions", "compute-metrics", (".sh",)),
    ("shell/eval/global-piqa-gemma", "shell/eval/global-piqa-gemma-translated-instructions", "eval", (".sh",)),
    (f"{_OA}/prep-lmer", f"{_OA_TI}/prep-lmer", "prep-lmer", (".sh",)),
    (f"{_OA}/instance-lid", f"{_OA_TI}/instance-lid", "side-pipeline", (".sh", ".txt")),
    (f"{_OA}/csw-acc", f"{_OA_TI}/csw-acc", "side-pipeline", (".sh", ".txt")),
    (f"{_OA}/csw-fluency", f"{_OA_TI}/csw-fluency", "side-pipeline", (".sh", ".txt")),
    (f"{_OA}/word-lid", f"{_OA_TI}/word-lid", "side-pipeline", (".sh",)),
]

SEGMENT = "translated-instructions"
_TERMINAL = "global-piqa-nonparallel"


def _insert_segment(text, flag):
    pattern = rf"(^\s*{flag}\s+\S*?)/{_TERMINAL}\b"
    if len(re.findall(pattern, text, flags=re.M)) != 1:
        raise ValueError(f"expected exactly one {flag} ending in {_TERMINAL}")
    return re.sub(pattern, rf"\1/{SEGMENT}/{_TERMINAL}", text, count=1, flags=re.M)


def translate_launcher_text(text):
    """Eval leaf -> translated-instructions eval leaf."""
    if "instruction_language" in text or SEGMENT in text:
        raise ValueError("launcher is already a translated-instructions launcher")
    text = _insert_segment(text, "--output_dir")

    lang_line = r'^(\s*)--language\s+"([a-z]{3}_[a-z]{4})"[ \t]*$'
    if len(re.findall(lang_line, text, flags=re.M)) != 1:
        raise ValueError('expected exactly one final `--language "<flores>"` line')
    return re.sub(lang_line, r'\1--language "\2" \\\n\1--instruction_language "\2"', text, count=1, flags=re.M)


def translate_compute_metrics_text(text):
    """Scoring leaf -> translated-instructions scoring leaf."""
    if SEGMENT in text:
        raise ValueError("leaf is already a translated-instructions leaf")
    text = _insert_segment(text, "--generations")
    # the --output jsonl, plus the parsing-out log (redirect target + tail)
    text, n = re.subn(rf"-{_TERMINAL}\.(jsonl|txt)\b", rf"-{_TERMINAL}-{SEGMENT}.\1", text)
    if n != 3:
        raise ValueError(f"expected 3 output/log names ending in -{_TERMINAL}, found {n}")
    return text


_POSTPROCESSED = "postprocessed-results-global-piqa-nonparallel"
# CSW/LID rating inputs, retargeted (not dropped) at the matching translated-instructions
# side-pipeline leaves' outputs -- see translate_side_pipeline_text.
_RATING_FLAGS = ("word_lid", "accuracy_ratings", "fluency_ratings")


def translate_prep_lmer_text(text):
    """prep-lmer leaf -> translated-instructions prep-lmer leaf."""
    if SEGMENT in text:
        raise ValueError("leaf is already a translated-instructions leaf")
    # positional input (compute-metrics output jsonl) and output (postprocessed jsonl)
    text, n_in = re.subn(rf"^(\s+\S+)-{_TERMINAL}\.jsonl( \\)$", rf"\1-{_TERMINAL}-{SEGMENT}.jsonl\2",
                         text, flags=re.M)
    text, n_out = re.subn(rf"^(\s+){_POSTPROCESSED}/", rf"\1{_POSTPROCESSED}-{SEGMENT}/", text, flags=re.M)
    n_calls = text.count("prep_lmer_data.py")
    if not n_in == n_out == n_calls:
        raise ValueError(f"expected {n_calls} input and output paths, found {n_in} and {n_out}")
    # Retarget each rating flag's path at the matching side-pipeline leaf's translated-instructions
    # output. Anchored on the flag itself, not on line shape: unlike the positional lines above,
    # these are `--flag value` pairs sharing one line, and the last flag in a call
    # (--fluency_ratings) has no trailing ` \` continuation, so the positional-line pattern above
    # cannot match it. A flag missing from a given call (these are all optional) is left alone.
    for flag in _RATING_FLAGS:
        text = re.sub(rf"(--{flag}\s+\S+)-{_TERMINAL}\.jsonl", rf"\1-{_TERMINAL}-{SEGMENT}.jsonl", text)
    return text


def translate_side_pipeline_text(text):
    """instance-lid/csw-acc/csw-fluency/word-lid leaf or .txt manifest -> translated-instructions version.

    Every occurrence of the literal terminal is renamed: these leaves' artifacts
    (csw-ids-*, csw-outputs-*, accuracy-outputs-*, fluency-outputs-*, word-lid-*) are named
    only for the dataset and land in the same per-condition model directory as the
    English-scaffolded cells, so nothing here may be left un-renamed without colliding.
    """
    if SEGMENT in text:
        raise ValueError("leaf is already a translated-instructions leaf")
    text, n = re.subn(re.escape(_TERMINAL), f"{_TERMINAL}-{SEGMENT}", text)
    if n < 1:
        raise ValueError(f"expected at least one occurrence of {_TERMINAL}")
    # Distinguish the two variants' jobs in squeue. word-lid leaves and .txt manifests carry no
    # SBATCH header, so this is a no-op there (count=1 substitutes at most once regardless).
    return re.sub(r"(--job-name=\S+)", r"\1-ti", text, count=1)


TRANSFORMS = {"eval": translate_launcher_text, "compute-metrics": translate_compute_metrics_text,
              "prep-lmer": translate_prep_lmer_text, "side-pipeline": translate_side_pipeline_text}


def _is_english_leaf(rel):
    return "en" in rel.split(os.sep)[:-1]


def expected_files():
    """{repo-relative destination path: (content, mode)} for every generated leaf."""
    out = {}
    for src_root, dst_root, kind, extensions in TREES:
        src_abs = os.path.join(REPO_ROOT, src_root)
        for d, _, files in os.walk(src_abs):
            for f in sorted(files):
                if not f.endswith(extensions):
                    continue
                path = os.path.join(d, f)
                rel = os.path.relpath(path, src_abs)
                if _is_english_leaf(rel):
                    continue
                with open(path, encoding="utf8") as fh:
                    text = fh.read()
                out[os.path.join(dst_root, rel)] = (TRANSFORMS[kind](text), os.stat(path).st_mode)
    return out


def _existing(dst_root, extensions):
    dst_abs = os.path.join(REPO_ROOT, dst_root)
    return {os.path.relpath(os.path.join(d, f), REPO_ROOT)
            for d, _, fs in os.walk(dst_abs) for f in fs if f.endswith(extensions)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="(re)generate every tree")
    mode.add_argument("--check", action="store_true", help="exit 1 if any tree differs from what --write would produce")
    args = parser.parse_args(argv)

    expected = expected_files()
    stale = set().union(*(_existing(dst, ext) for _, dst, _, ext in TREES)) - set(expected)
    drift = []
    for rel, (content, file_mode) in sorted(expected.items()):
        path = os.path.join(REPO_ROOT, rel)
        current = open(path, encoding="utf8").read() if os.path.exists(path) else None
        if current == content:
            continue
        drift.append(rel)
        if args.write:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf8") as fh:
                fh.write(content)
            os.chmod(path, stat.S_IMODE(file_mode))

    if args.write:
        for rel in sorted(stale):
            os.remove(os.path.join(REPO_ROOT, rel))
        print(f"wrote {len(drift)} file(s), removed {len(stale)} stale; {len(expected)} leaves total")
        return 0

    for rel in drift + sorted(stale):
        print(f"DRIFT: {rel}", file=sys.stderr)
    print(f"{len(expected)} leaves expected; {len(drift)} differ, {len(stale)} stale")
    return 1 if drift or stale else 0


if __name__ == "__main__":
    sys.exit(main())
