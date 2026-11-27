#!/usr/bin/env python
# recode_taxonomy_rows.py
#
# Applies the SFT output-analysis boundary coding (scripts/recode_csw_rows.py) to the
# taxonomy / CoRe corpus behind the paper's Figure 2 (taxonomy-lmer/*-scored-lmer.jsonl,
# originally analysed by notebooks/lme-model-final-final.Rmd), so the two analyses share
# one set of definitions: fixed get_csw_metrics.py metrics, instance-level LID as the
# ground truth for intra_reasoning_csw (with the monolingual override), and the
# prompt->reasoning / reasoning->answer switch flags. Every row is kept.
#
# Two differences from recode_csw_rows.recode_directory():
#   - Each taxonomy file mixes 10 models, and shell/taxonomy-fluency/prep-lmer-taxonomy.sh
#     passes no --model, so there are no per-cell launchers to parse. Instance-level LID
#     is instead read from the three combined lid-outputs-postprocessed.jsonl files
#     (shell/taxonomy-fluency/{ar-bn-de-es-fr-hi,id-it-ja-ko-my-pt,ru-sw-th-yo-zh}.sh)
#     and matched by sample_id, which is unique across the corpus.
#   - Taxonomy "content" is the thinking text alone (never contains "</think>") and every
#     trace has a final answer, so recode_file()'s truncation filter is turned off.
#
# Word-level LID (data/fluency_output/<L>-word-lid.jsonl) is reused as is:
# scripts/get_word_lid.py is unchanged since those files were produced (126e2c60).
#
# Never overwrites: an existing output file in --out-dir is skipped.
#
# Usage:
#   python scripts/recode_taxonomy_rows.py --out-dir taxonomy-lmer-recoded --drop-missing-instance-lid
#
# --drop-missing-instance-lid: 12 of 5,792 traces (3 my, all-Burmese DeepSeek-R1-Distill-Qwen
# 7B/14B; 9 th, 8 of them gemma-3-4b-it) have predicted_lid == [] -- the instance-level
# judge returned no language. Without the flag those files abort, per recode_csw_rows.py's
# MissingInstanceLidError policy; with it they are dropped and listed in the log.

import argparse
import glob
import json
import os

from recode_csw_rows import recode_file

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_TAXONOMY_LID_ROOT = os.path.expandvars("${CSR_WORK}/reasoning-behavior/fluency_output")
DEFAULT_INSTANCE_LID = [
    os.path.join(_TAXONOMY_LID_ROOT, group, "lid-outputs-postprocessed.jsonl")
    for group in ("ar-bn-de-es-fr-hi", "id-it-ja-ko-my-pt", "ru-sw-th-yo-zh")
]

_LMER_SUFFIX = "-scored-lmer.jsonl"


def load_taxonomy_instance_lid(paths):
    """{sample_id: predicted_lid} over every file in `paths`. A sample_id repeated
    with the same labels is fine; repeated with different labels is a ValueError."""
    labels = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sample_id = row["sample_id"]
                predicted = row.get("predicted_lid", [])
                if sample_id in labels and labels[sample_id] != predicted:
                    raise ValueError("conflicting instance-level LID for {}: {} vs {} ({})".format(
                        sample_id, labels[sample_id], predicted, path))
                labels[sample_id] = predicted
    return labels


def recode_taxonomy_directory(lmer_dir, word_lid_dir, instance_lid_paths, out_dir, log=print,
                              drop_missing_instance_lid=False):
    """Recode every <L>-scored-lmer.jsonl in lmer_dir to out_dir/<same name>, using
    word_lid_dir/<L>-word-lid.jsonl. Skips a language whose output already exists or
    whose word-lid file is missing; a MissingInstanceLidError from recode_file()
    propagates unless drop_missing_instance_lid=True. Returns the total number of rows written."""
    instance_lid_map = load_taxonomy_instance_lid(instance_lid_paths)
    total = 0
    for lmer_path in sorted(glob.glob(os.path.join(lmer_dir, "*" + _LMER_SUFFIX))):
        name = os.path.basename(lmer_path)
        language = name[:-len(_LMER_SUFFIX)]
        dest_path = os.path.join(out_dir, name)
        if os.path.exists(dest_path):
            continue  # idempotent: never overwrite an existing recoded file
        word_lid_path = os.path.join(word_lid_dir, "{}-word-lid.jsonl".format(language))
        if not os.path.exists(word_lid_path):
            log("skip (no word-lid file): {}".format(word_lid_path))
            continue
        n = recode_file(lmer_path, word_lid_path, instance_lid_map, language=language, framing="native",
                        dest_path=dest_path, log=log, drop_truncated=False,
                        drop_missing_instance_lid=drop_missing_instance_lid)
        log("  {}: {} rows".format(name, n))
        total += n
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmer-dir", default=os.path.join(REPO_ROOT, "taxonomy-lmer"))
    parser.add_argument("--word-lid-dir", default=os.path.join(REPO_ROOT, "data", "fluency_output"))
    parser.add_argument("--instance-lid", nargs="+", default=DEFAULT_INSTANCE_LID,
                        help="lid-outputs-postprocessed.jsonl files (scripts/postprocess_lid.py output)")
    parser.add_argument("--out-dir", required=True,
                        help="New directory for the recoded files. Never overwrites an existing file there.")
    parser.add_argument("--drop-missing-instance-lid", action="store_true",
                        help="Drop (and log) rows whose instance-level LID found no language, instead of "
                             "aborting (12 my/th traces in the taxonomy corpus).")
    args = parser.parse_args()

    total = recode_taxonomy_directory(args.lmer_dir, args.word_lid_dir, args.instance_lid, args.out_dir,
                                      drop_missing_instance_lid=args.drop_missing_instance_lid)
    print("Wrote {} rows total to {}".format(total, args.out_dir))


if __name__ == "__main__":
    main()
