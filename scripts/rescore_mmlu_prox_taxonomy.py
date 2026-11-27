#!/usr/bin/env python
# rescore_mmlu_prox_taxonomy.py
#
# Re-scores the MMLU ProX Lite rows of the taxonomy / CoRe corpus (paper Figure 2).
# For each ProX row of taxonomy-lmer/<L>-scored-lmer.jsonl this script:
#   - looks up the gold letter in li-lab/MMLU-ProX-Lite (config <L>, split test) by
#     question_id (the last "__" field of the id), and cross-checks it against the
#     letter embedded in the stringified reference -- a mismatch is an error;
#   - re-parses the model's final answer (the `answer` field of
#     data/fluency_output/<L>-scored.jsonl; the lmer rows hold only the thinking text)
#     with answer_parsing.parse_mmlu_prox_letter() -- the original per-language suffix
#     regex, last match wins -- falling back to answer_parsing.parse_mmlu_letter() (the
#     Global MMLU / SFT parser) when the suffix is absent. The fallback recovers answers
#     given as "Answer: (C)", "उत्तर: (C)", \boxed{C}, ...: on the full data, 1,625/2,142
#     parse by suffix alone vs 2,086 with the fallback, and where both parse they agree on
#     1,616/1,622. pred_source records "suffix" / "fallback" / None per row;
#   - sets correct = (pred == gold) -- an unparsed answer is incorrect, the same
#     None -> False rule prep_lmer_data.py applies -- and adds audit fields
#     correct_original, pred_letter, gold_letter, rescored_mmlu_prox.
# Every other row is copied through unchanged, and every language file is written,
# so --out-dir is a complete drop-in replacement for taxonomy-lmer/.
#
# Never overwrites: an existing output file is skipped, and each file is written to a
# temp path and renamed only once every row has been re-scored.
#
# Usage (CPU only; references come from the shared HF cache, offline):
#   python scripts/rescore_mmlu_prox_taxonomy.py --out-dir taxonomy-lmer-rescored-fallback
#
# (taxonomy-lmer-rescored/ holds an earlier suffix-only run, made before the fallback was
# added; it has no pred_source field.)

import argparse
import glob
import json
import os
import re

from answer_parsing import parse_mmlu_letter, parse_mmlu_prox_letter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_CACHE = os.path.expandvars("${HF_HOME}")
PROX_PREFIX = "MMLU ProX Lite__"
_LMER_SUFFIX = "-scored-lmer.jsonl"
_SERIES_REF_RE = re.compile(r"^\s*\d+\s+([A-Ja-j])\s*\n")


def reference_letter_from_series_str(ref):
    """The answer letter inside a stringified one-row pandas Series
    ("382    J\\nName: answer, dtype: object"), or None for anything else."""
    if not isinstance(ref, str):
        return None
    m = _SERIES_REF_RE.match(ref)
    return m.group(1).upper() if m else None


def load_prox_gold(lang, cache_dir=HF_CACHE):
    """{question_id: answer letter} for one MMLU-ProX-Lite language (test split)."""
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import load_dataset
    ds = load_dataset("li-lab/MMLU-ProX-Lite", lang, cache_dir=cache_dir)["test"]
    return {int(q): str(a).strip().upper() for q, a in zip(ds["question_id"], ds["answer"])}


def _question_id(row_id):
    return int(row_id.rsplit("__", 1)[1])


def rescore_lmer_rows(rows, scored_by_id, gold_by_lang):
    """Return new rows with every MMLU ProX Lite row re-scored (see module header).
    `scored_by_id` maps id -> {"answer", "reference"} from <L>-scored.jsonl;
    `gold_by_lang` maps language -> {question_id: letter}. Raises ValueError, listing
    every offending id, if a ProX row has no scored entry, no gold letter, or a gold
    letter that disagrees with its stored reference."""
    out = []
    problems = []
    for row in rows:
        row_id = row.get("id", "")
        if not row_id.startswith(PROX_PREFIX):
            out.append(row)
            continue
        lang = row["language"]
        scored = scored_by_id.get(row_id)
        if scored is None:
            problems.append("{} (no entry in the scored file)".format(row_id))
            continue
        qid = _question_id(row_id)
        gold = gold_by_lang.get(lang, {}).get(qid)
        if gold is None:
            problems.append("{} (question_id {} not in MMLU-ProX-Lite {})".format(row_id, qid, lang))
            continue
        stored = reference_letter_from_series_str(scored.get("reference"))
        if stored is not None and stored != gold:
            problems.append("{} (gold {} but stored reference {})".format(row_id, gold, stored))
            continue
        answer = scored.get("answer") or ""
        pred = parse_mmlu_prox_letter(answer, lang)
        source = "suffix" if pred is not None else None
        if pred is None:
            pred = parse_mmlu_letter(answer, lang)
            source = "fallback" if pred is not None else None
        new_row = dict(row)
        new_row["correct_original"] = row.get("correct")
        new_row["correct"] = pred == gold
        new_row["pred_letter"] = pred
        new_row["gold_letter"] = gold
        new_row["pred_source"] = source
        new_row["rescored_mmlu_prox"] = True
        out.append(new_row)
    if problems:
        raise ValueError("{} MMLU ProX Lite row(s) could not be re-scored: {}".format(
            len(problems), "; ".join(problems[:20]) + ("; ..." if len(problems) > 20 else "")))
    return out


def _read_jsonl(path):
    # NaN metrics (burstiness/memory) are written as bare NaN; json handles that
    # symmetrically on read and write, so rows round-trip unchanged.
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def rescore_directory(lmer_dir, scored_dir, out_dir, gold_loader=load_prox_gold, log=print):
    """Re-score every <L>-scored-lmer.jsonl in lmer_dir into out_dir/<same name>,
    using scored_dir/<L>-scored.jsonl for the answer text. Skips existing outputs.
    Returns the number of rows written."""
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for lmer_path in sorted(glob.glob(os.path.join(lmer_dir, "*" + _LMER_SUFFIX))):
        name = os.path.basename(lmer_path)
        lang = name[:-len(_LMER_SUFFIX)]
        dest = os.path.join(out_dir, name)
        if os.path.exists(dest):
            continue  # idempotent: never overwrite
        rows = _read_jsonl(lmer_path)
        prox = [r for r in rows if r.get("id", "").startswith(PROX_PREFIX)]
        if prox:
            scored_by_id = {r["id"]: r for r in _read_jsonl(os.path.join(scored_dir, "{}-scored.jsonl".format(lang)))}
            rows = rescore_lmer_rows(rows, scored_by_id, {lang: gold_loader(lang)})
            done = [r for r in rows if r.get("rescored_mmlu_prox")]
            n_parsed = sum(r["pred_letter"] is not None for r in done)
            n_fallback = sum(r["pred_source"] == "fallback" for r in done)
            n_correct = sum(r["correct"] for r in done)
            log("  {}: {} ProX rows, parsed {} ({:.1%}; {} by fallback), correct {} ({:.1%})".format(
                name, len(done), n_parsed, n_parsed / len(done), n_fallback, n_correct, n_correct / len(done)))
        tmp = dest + ".tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, dest)
        total += len(rows)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmer-dir", default=os.path.join(REPO_ROOT, "taxonomy-lmer"))
    parser.add_argument("--scored-dir", default=os.path.join(REPO_ROOT, "data", "fluency_output"))
    parser.add_argument("--out-dir", required=True,
                        help="New directory for the re-scored files. Never overwrites an existing file there.")
    parser.add_argument("--cache-dir", default=HF_CACHE)
    args = parser.parse_args()

    total = rescore_directory(args.lmer_dir, args.scored_dir, args.out_dir,
                              gold_loader=lambda lang: load_prox_gold(lang, args.cache_dir))
    print("Wrote {} rows total to {}".format(total, args.out_dir))


if __name__ == "__main__":
    main()
