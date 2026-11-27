# compile_english_appendix.py
#
# Compile strict accuracy (unparseable answers scored incorrect) for English on
# CoRE Global MMLU and Global PIQA, across the three base reasoning models, into one
# small LaTeX table for the paper appendix.
#
# Why this is its own script rather than a fourth dataset in
# compile_accuracy_appendix.py: English has been evaluated only for the No-SFT
# baseline (no fine-tuned condition has ever been run on English -- see README
# "Compiling an English Appendix Table"), so there is no per-condition grid to draw,
# just one row per model.
#
# Reuses scripts/compile_global_piqa_accuracy.py's Wilson CI helper and
# scripts/compile_accuracy_appendix.py's cell formatter, so this table's numbers can
# never drift out of sync with the main appendix table's.
#
# Global PIQA and Global PIQA native (fully native-language prompts) are the same
# input for English -- there is no target language to translate into -- so there is
# one run and one merged table column, with a footnote explaining why.
#
# Usage:
#   python scripts/compile_english_appendix.py
#
# Outputs (repo-relative):
#   results/accuracy-appendix/english_accuracy_by_cell.csv
#   results/accuracy-appendix/english_accuracy_appendix.tex
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import compile_accuracy_appendix as caa
import compile_global_piqa_accuracy as cga

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_ROOT = os.path.expandvars("${CSR_WORK}/reasoning-behavior/baseline_eval/en")
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "results", "accuracy-appendix")

# model directory (relative to --root) -> (mmlu filename, piqa filename). Uses the
# original (non-"-reparsed") MMLU parse to match compile_accuracy_appendix.py's
# postprocessed files, which were generated from that same original parse (verified:
# postprocessed-results-test/base-hi-Qwen3-8B-test-v13-post.jsonl's 368/500 correct
# matches raw base-hi-Qwen3-8B-test-v13.jsonl, not the 357/500 in
# base-hi-Qwen3-8B-test-v13-reparsed.jsonl).
ENGLISH_FILES = {
    "Qwen/Qwen3-8B": (
        "base-en-Qwen3-8B-test-v13.jsonl",
        "base-en-Qwen3-8B-test-global-piqa-nonparallel.jsonl",
    ),
    "microsoft/Phi-4-reasoning": (
        "base-en-microsoft-Phi-4-reasoning-test-v13.jsonl",
        "base-en-Phi-4-reasoning-test-global-piqa-nonparallel.jsonl",
    ),
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": (
        "base-en-llama-test-v13.jsonl",
        "base-en-DeepSeek-R1-Distill-Llama-8B-test-global-piqa-nonparallel.jsonl",
    ),
}

MODEL_ORDER = ["DeepSeek-R1-Distill-Llama-8B", "Phi-4-reasoning", "Qwen3-8B"]

DATASET_ORDER = ["global-mmlu", "global-piqa"]
DATASET_LABELS = {
    "global-mmlu": "CoRE Global MMLU test set",
    "global-piqa": "Global PIQA / Global PIQA native$^\\dagger$",
}


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _strictly_correct(value):
    """Strict accuracy: only a real True (or the string "True" some scored files hold)
    is correct. bool() would not do: bool(float("nan")) -- the unparsed marker
    compute_metrics.py writes -- and bool("False") are both True."""
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


def load_english_cells(root, mmlu_suffix=""):
    """Read the raw English eval file for each (dataset, model) in ENGLISH_FILES and
    return a tidy DataFrame of one row per item: dataset, model, correct. A model
    directory or file that does not exist is skipped with a warning, not an error --
    English evals were only ever run for a subset of models at a time. A non-empty
    `mmlu_suffix` reads <mmlu file>-<suffix>.jsonl instead of each Global MMLU file
    (Global PIQA files are unaffected)."""
    columns = ["dataset", "model", "correct"]
    if not os.path.isdir(root):
        return pd.DataFrame(columns=columns)

    rows = []
    for model_dir, (mmlu_name, piqa_name) in ENGLISH_FILES.items():
        model_short = model_dir.split("/")[-1]
        model = cga.MODEL_DIR_TO_LABEL.get(model_short, model_short)
        if mmlu_suffix:
            mmlu_name = mmlu_name[:-len(".jsonl")] + "-" + mmlu_suffix + ".jsonl"
        for dataset, filename in [("global-mmlu", mmlu_name), ("global-piqa", piqa_name)]:
            path = os.path.join(root, model_dir, filename)
            if not os.path.isfile(path):
                print(f"WARNING: {path} not found -- skipping {dataset}/{model}", file=sys.stderr)
                continue
            for r in _read_jsonl(path):
                rows.append(dict(dataset=dataset, model=model, correct=_strictly_correct(r.get("correct"))))

    return pd.DataFrame(rows, columns=columns)


def summarize(df):
    """One row per (dataset, model): n, n_correct, acc_strict, and a Wilson 95% CI."""
    columns = ["dataset", "model", "n", "n_correct", "acc_strict", "acc_lo", "acc_hi"]
    if df.empty:
        return pd.DataFrame(columns=columns)

    records = []
    for (dataset, model), g in df.groupby(["dataset", "model"]):
        n = len(g)
        n_correct = int(g["correct"].sum())
        acc = n_correct / n if n else np.nan
        lo, hi = cga.wilson_ci(n_correct, n)
        records.append(dict(
            dataset=dataset, model=model, n=n, n_correct=n_correct,
            acc_strict=acc, acc_lo=lo, acc_hi=hi,
        ))

    summary = pd.DataFrame(records, columns=columns)
    summary["_dataset_order"] = summary["dataset"].apply(
        lambda d: DATASET_ORDER.index(d) if d in DATASET_ORDER else len(DATASET_ORDER))
    summary["_model_order"] = summary["model"].apply(
        lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER))
    summary = summary.sort_values(["_model_order", "_dataset_order"]).drop(
        columns=["_dataset_order", "_model_order"]).reset_index(drop=True)
    return summary


def write_latex_table(summary, out_path):
    lines = []
    lines.append("% Auto-generated by scripts/compile_english_appendix.py -- do not hand-edit.")
    lines.append(
        "% iclr2027_conference.sty only loads eso-pic/fancyhdr/natbib -- add "
        "\\usepackage{booktabs} to the preamble before pasting this in."
    )
    lines.append(
        "English scores for the No-SFT baseline: no fine-tuned condition has been "
        "evaluated on English. Evaluation configurations: CoRE Global MMLU test set = "
        "CoRE corpus test set curated from Global MMLU questions; Global PIQA = Global "
        "PIQA using the original English-framed prompts from "
        "\\citet{chang2026globalpiqaevaluatingcommonsense}; Global PIQA native = Global "
        "PIQA using fully native-language prompts. $^\\dagger$For English, the native-"
        "language prompts are identical to the English-framed prompts, so there is a "
        "single run and one merged column here."
    )
    lines.append("")
    lines.append("{\\footnotesize")
    lines.append("\\begin{table}[h]")
    lines.append("\\centering")
    lines.append(f"\\begin{{tabular}}{{l{'c' * len(DATASET_ORDER)}}}")
    lines.append(
        "\\caption{Strict accuracy (unparseable answers scored incorrect) for "
        "English, No-SFT baseline only. Each cell reports the point estimate with a "
        "Wilson 95\\% confidence interval as a subscript; see the paragraph above for "
        "the evaluation-configuration legend.}"
    )
    lines.append("\\label{tab:english-accuracy-appendix}")
    lines.append("\\toprule")
    header = "Model & " + " & ".join(DATASET_LABELS[d] for d in DATASET_ORDER) + " \\\\"
    lines.append(header)
    lines.append("\\midrule")

    for model in MODEL_ORDER:
        cells = []
        for dataset in DATASET_ORDER:
            row = summary[(summary["dataset"] == dataset) & (summary["model"] == model)] \
                if not summary.empty else summary
            if row.empty:
                cells.append("--")
            else:
                r = row.iloc[0]
                cells.append(caa.format_cell(r["acc_strict"], r["acc_lo"], r["acc_hi"]))
        lines.append(f"{model} & " + " & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=DEFAULT_ROOT,
        help="Directory of raw English baseline eval outputs "
        "(default: ${CSR_WORK}/reasoning-behavior/baseline_eval/en).",
    )
    parser.add_argument(
        "--suffix",
        default="",
        help="Read <Global MMLU file>-SUFFIX.jsonl instead of each Global MMLU scored file "
        "(e.g. 'rescored' for files re-scored with answer_parsing.parse_mmlu_letter_v2). Default: none.",
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Where to write the csv/tex outputs (default: results/accuracy-appendix/).",
    )
    return parser


def main():
    args = build_parser().parse_args()

    df = load_english_cells(args.root, mmlu_suffix=args.suffix)
    if df.empty:
        sys.exit(f"No English eval files found under {args.root}")

    summary = summarize(df)

    os.makedirs(args.results_dir, exist_ok=True)

    csv_path = os.path.join(args.results_dir, "english_accuracy_by_cell.csv")
    summary.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    tex_path = os.path.join(args.results_dir, "english_accuracy_appendix.tex")
    write_latex_table(summary, tex_path)
    print(f"Saved: {tex_path}")


if __name__ == "__main__":
    main()
