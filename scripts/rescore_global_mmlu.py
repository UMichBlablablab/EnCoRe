#!/usr/bin/env python
# Re-scores the Global MMLU `correct` field behind the paper's Section 4 (pooled lmer fits, forest
# / heatmap / mediation figures, accuracy appendix tables) with
# answer_parsing.parse_mmlu_letter_v2().
#
# Usage (CPU only, about a minute per directory):
#   python scripts/rescore_global_mmlu.py \
#       --in-dir postprocessed-results-test-recoded-v2 \
#       --out-dir postprocessed-results-test-recoded-v2-rescored
#   python scripts/rescore_global_mmlu.py \
#       --in-dir postprocessed-results-gemma-recoded-v2 \
#       --out-dir postprocessed-results-gemma-recoded-v2-rescored \
#       --launcher-root shell/output-analysis/gemma-teacher/global-mmlu/prep-lmer
# Prints, per directory, how many rows each parse source decided and an
# old / current / v2 transition table.

import argparse
import collections
import glob
import json
import os
import re

import answer_parsing
import recode_csw_rows
from answer_parsing import mmlu_text_match_letter, parse_mmlu_letter, parse_mmlu_letter_v2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LAUNCHER_ROOTS = (os.path.join(REPO_ROOT, "shell", "output-analysis", "prep-lmer"),)
LETTERS = "ABCD"
_PROMPT_OPTION_RE = re.compile(r"(?m)^\(([A-D])\)[ \t]*(.*?)[ \t]*$")


def options_from_scored(scored):
    """{letter: option text} from a scored row's option_a..option_d fields, or, when it has
    none, from the "(A) ..." lines of its prompt (the first line found for each letter)."""
    options = {letter: scored.get("option_" + letter.lower()) for letter in LETTERS}
    if any(v is not None for v in options.values()):
        return options
    options = {}
    for letter, text in _PROMPT_OPTION_RE.findall(scored.get("prompt") or ""):
        options.setdefault(letter, text)
    return options


def _truncated(content, model):
    terminator = answer_parsing._expected_terminator(model or "")
    return bool(terminator) and terminator not in (content or "")


def _predict(scored, model):
    if _truncated(scored.get("content"), model):
        return None, "no_thinking_terminator"
    return parse_mmlu_letter_v2(scored.get("answer") or "", scored.get("language"),
                                options_from_scored(scored), letters=LETTERS)


def rescore_rows(rows, scored_by_id, model):
    """New rows with `correct` re-scored (see module header)."""
    out = []
    problems = []
    for row in rows:
        row_id = row.get("id")
        scored = scored_by_id.get(row_id)
        if scored is None:
            problems.append("{} (no entry in the scored file)".format(row_id))
            continue
        gold = str(scored.get("reference")).strip().upper()
        if gold not in LETTERS or len(gold) != 1:
            problems.append("{} (gold {!r} is not one of {})".format(row_id, scored.get("reference"), LETTERS))
            continue
        if "content" in row and "content" in scored and row["content"] != scored["content"]:
            problems.append("{} (generation differs from the scored file)".format(row_id))
            continue
        pred, source = _predict(scored, model)
        new_row = dict(row)
        new_row["correct_original"] = row.get("correct")
        new_row["correct"] = pred == gold
        new_row["pred_letter"] = pred
        new_row["gold_letter"] = gold
        new_row["pred_source"] = source
        new_row["rescored_global_mmlu"] = True
        out.append(new_row)
    if problems:
        raise ValueError("{} Global MMLU row(s) could not be re-scored: {}".format(
            len(problems), "; ".join(problems[:20]) + ("; ..." if len(problems) > 20 else "")))
    return out


def transition_table(rescored_rows, scored_by_id):
    """Counter of (pred_source, old, current, v2) correctness over re-scored rows: old = the
    original `correct` (anything but True is False), current = parse_mmlu_letter +
    mmlu_text_match_letter, v2 = the new `correct`."""
    table = collections.Counter()
    for row in rescored_rows:
        scored = scored_by_id[row["id"]]
        answer = scored.get("answer") or ""
        current = parse_mmlu_letter(answer, scored.get("language"))
        if current is None:
            current = mmlu_text_match_letter(answer, options_from_scored(scored))
        table[(row["pred_source"], row["correct_original"] is True,
               current == row["gold_letter"], row["correct"])] += 1
    return table


def format_transition_table(table):
    lines = []
    total = sum(table.values())
    by_source = collections.Counter()
    right = collections.Counter()
    for (source, _, _, v2), n in table.items():
        by_source[source] += n
        right[source] += n if v2 else 0
    lines.append("  parse source          rows   correct")
    for source, n in sorted(by_source.items(), key=lambda kv: -kv[1]):
        lines.append("  {:<20} {:>6}   {:>6.1%}".format(str(source), n, right[source] / n))
    lines.append("  old  current  v2      rows   (per parse source)")
    grouped = collections.defaultdict(collections.Counter)
    for (source, old, current, v2), n in table.items():
        grouped[(old, current, v2)][source] += n
    for key, sources in sorted(grouped.items(), key=lambda kv: -sum(kv[1].values())):
        detail = ", ".join("{} {}".format(s, n) for s, n in sorted(sources.items(), key=lambda kv: -kv[1]))
        lines.append("  {:<4} {:<8} {:<5} {:>6}   {}".format(*("T" if v else "F" for v in key),
                                                              sum(sources.values()), detail))
    for label, index in (("old", 1), ("current", 2), ("v2", 3)):
        n = sum(c for key, c in table.items() if key[index])
        lines.append("  strict accuracy, {:<8} {:.4f} ({}/{})".format(label, n / total if total else 0.0, n, total))
    return "\n".join(lines)


def build_launcher_map(launcher_roots):
    """{<name>-post.jsonl: {"input_file", "model"}} from every prep_lmer_data.py call in the
    launcher scripts under `launcher_roots`."""
    mapping = {}
    for root in launcher_roots:
        for sh_path in recode_csw_rows.find_prep_lmer_launchers(root):
            for call in recode_csw_rows.parse_prep_lmer_calls(sh_path):
                if not call["input_file"] or not call["output_file"]:
                    continue
                name = os.path.basename(call["output_file"])
                entry = {"input_file": call["input_file"], "model": call["model"]}
                if name in mapping and mapping[name]["input_file"] != entry["input_file"]:
                    raise ValueError("{} is written from two scored files: {} and {}".format(
                        name, mapping[name]["input_file"], entry["input_file"]))
                mapping[name] = entry
    return mapping


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_atomic(dest, rows):
    tmp = dest + ".tmp"
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, dest)


def rescore_directory(in_dir, out_dir, launcher_map, log=print):
    """Re-score every *.jsonl of in_dir into out_dir/<same name>."""
    if os.path.realpath(in_dir) == os.path.realpath(out_dir):
        raise ValueError("--out-dir is the same directory as --in-dir; refusing to overwrite")
    paths = sorted(glob.glob(os.path.join(in_dir, "*.jsonl")))
    missing = [os.path.basename(p) for p in paths if os.path.basename(p) not in launcher_map]
    if missing:
        raise ValueError("no prep_lmer_data.py launcher call writes: {}".format(", ".join(missing)))
    absent = [launcher_map[os.path.basename(p)]["input_file"] for p in paths
              if not os.path.isfile(launcher_map[os.path.basename(p)]["input_file"])]
    if absent:
        raise ValueError("scored file(s) not found: {}".format(", ".join(absent)))

    os.makedirs(out_dir, exist_ok=True)
    total = 0
    table = collections.Counter()
    for path in paths:
        name = os.path.basename(path)
        dest = os.path.join(out_dir, name)
        if os.path.exists(dest):
            continue
        entry = launcher_map[name]
        scored_by_id = {r["id"]: r for r in _read_jsonl(entry["input_file"])}
        rows = rescore_rows(_read_jsonl(path), scored_by_id, entry["model"])
        table.update(transition_table(rows, scored_by_id))
        _write_atomic(dest, rows)
        total += len(rows)
    if total:
        log("{} -> {}: {} rows".format(in_dir, out_dir, total))
        log(format_transition_table(table))
    return total


def main():
    parser = argparse.ArgumentParser(description="Re-score Global MMLU correctness with parse_mmlu_letter_v2.")
    parser.add_argument("--in-dir", help="Directory of <name>-post.jsonl files to re-score.")
    parser.add_argument("--out-dir", help="New directory for the re-scored files. Never overwrites.")
    parser.add_argument("--launcher-root", action="append",
                        help="Directory of prep-lmer launcher scripts (repeatable). "
                             "Default: shell/output-analysis/prep-lmer.")
    args = parser.parse_args()

    if not args.in_dir or not args.out_dir:
        parser.error("--in-dir and --out-dir are required")
    roots = args.launcher_root or list(DEFAULT_LAUNCHER_ROOTS)
    total = rescore_directory(args.in_dir, args.out_dir, build_launcher_map(roots))
    print("Wrote {} rows total to {}".format(total, args.out_dir))


if __name__ == "__main__":
    main()
