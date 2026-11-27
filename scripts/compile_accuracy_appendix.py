# compile_accuracy_appendix.py
#
# Compile strict accuracy (unparseable answers scored incorrect) across Global MMLU
# and both Global PIQA prompt variants -- English-framed instructions around
# target-language content, and translated (monolingual, non-English) instructions --
# into one LaTeX longtable for the paper appendix.
#
# Reuses scripts/compile_global_piqa_accuracy.py's condition/model/language constants
# and Wilson CI helper (imported as `cga` below) so the two tables can never drift.
#
# Usage:
#   python scripts/compile_accuracy_appendix.py
#
# Outputs (repo-relative):
#   results/accuracy-appendix/accuracy_by_cell.csv   (per-cell accuracy summary)
#   results/accuracy-appendix/accuracy_appendix.tex  (one longtable for the appendix)
#
# Note on the ICLR template: iclr2027/iclr2027_conference.sty only loads eso-pic,
# fancyhdr, and natbib. Pasting the generated .tex into an ICLR draft additionally
# needs \usepackage{booktabs} and \usepackage{longtable} in the preamble.

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import compile_global_piqa_accuracy as cga

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MMLU_POSTPROCESSED = os.path.join(REPO_ROOT, "postprocessed-results-test")
DEFAULT_PIQA_POSTPROCESSED = os.path.join(REPO_ROOT, "postprocessed-results-global-piqa-nonparallel")
DEFAULT_PIQA_TRANSLATED_POSTPROCESSED = os.path.join(
    REPO_ROOT, "postprocessed-results-global-piqa-nonparallel-translated-instructions"
)
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "results", "accuracy-appendix")

# Fixed display order for the table's blocks.
DATASET_ORDER = ["global-mmlu", "global-piqa", "global-piqa-translated-instructions"]

DATASET_LABELS = {
    "global-mmlu": "Global MMLU",
    "global-piqa": "Global PIQA (English-framed prompts)",
    "global-piqa-translated-instructions": "Global PIQA (translated instructions)",
}

# Short row labels -- cga.CONDITION_LABELS' paper-prose labels ("Fine-tune to perform
# strategically code-switched reasoning") are too long next to 7 numeric columns; the
# full label is spelled out in the caption legend instead. Even these abbreviations
# need \footnotesize and tight \tabcolsep to fit ICLR's 5.5in text block -- see
# write_latex_table().
SHORT_CONDITION_LABELS = {
    "baseline": "Base",
    "langbridge": "English reasoning",
    "mt": "Machine translation",
    "native-bridge": "Native reasoning",
    "strategic-csw": "Strategic CSW",
    "synthetic-csw": "Synthetic CSW",
    "parallel-prompts": "Translated prompts",
}


def find_postprocessed_files(postprocessed_dir):
    return sorted(glob.glob(os.path.join(postprocessed_dir, "*.jsonl")))


def load_cells(dataset_dirs):
    """Read every postprocessed jsonl file under each dataset dir and return a tidy
    DataFrame of one row per item: dataset, condition, condition_label, language,
    model, correct. A dataset whose directory does not exist yet is skipped, not
    treated as an error -- see the translated-instructions variant in the module
    docstring."""
    rows = []
    for dataset, postprocessed_dir in dataset_dirs.items():
        if not os.path.isdir(postprocessed_dir):
            continue
        for path in find_postprocessed_files(postprocessed_dir):
            with open(path) as f:
                lines = [json.loads(l) for l in f if l.strip()]
            if not lines:
                print(f"WARNING: {path} is empty -- skipped", file=sys.stderr)
                continue

            condition_label = lines[0]["condition"]
            condition = cga.LABEL_TO_CONDITION.get(condition_label, condition_label)
            language = lines[0]["language"]
            model_short = lines[0]["model"].split("/")[-1]
            model = cga.MODEL_DIR_TO_LABEL.get(model_short, model_short)

            for r in lines:
                rows.append(
                    dict(
                        dataset=dataset,
                        condition=condition,
                        condition_label=condition_label,
                        language=language,
                        model=model,
                        correct=bool(r["correct"]),
                    )
                )

    return pd.DataFrame(
        rows, columns=["dataset", "condition", "condition_label", "language", "model", "correct"]
    )


def _order_key(row):
    def idx(seq, value):
        return seq.index(value) if value in seq else len(seq)

    return (
        idx(DATASET_ORDER, row["dataset"]),
        idx(list(cga.MODEL_DIR_TO_LABEL.values()), row["model"]),
        idx(cga.CONDITION_ORDER, row["condition"]),
        idx(cga.LANGUAGE_ORDER, row["language"]),
    )


def summarize(df):
    """One row per (dataset, condition, language, model): n, n_correct, acc_strict,
    and a Wilson 95% CI (acc_lo, acc_hi), ordered by dataset, then model, then
    condition, then language (DATASET_ORDER / MODEL_DIR_TO_LABEL / CONDITION_ORDER /
    LANGUAGE_ORDER)."""
    columns = [
        "dataset", "condition", "condition_label", "language", "model",
        "n", "n_correct", "acc_strict", "acc_lo", "acc_hi",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)

    records = []
    for (dataset, condition, language, model), g in df.groupby(
        ["dataset", "condition", "language", "model"]
    ):
        n = len(g)
        n_correct = int(g["correct"].sum())
        acc = n_correct / n if n else np.nan
        lo, hi = cga.wilson_ci(n_correct, n)
        records.append(
            dict(
                dataset=dataset,
                condition=condition,
                condition_label=cga.CONDITION_LABELS.get(condition, condition),
                language=language,
                model=model,
                n=n,
                n_correct=n_correct,
                acc_strict=acc,
                acc_lo=lo,
                acc_hi=hi,
            )
        )

    summary = pd.DataFrame(records, columns=columns)
    summary = summary.iloc[
        sorted(range(len(summary)), key=lambda i: _order_key(summary.iloc[i]))
    ].reset_index(drop=True)
    return summary


def _strip_leading_zero(x):
    s = f"{x:.2f}"
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def format_cell(acc, lo, hi):
    """'$0.74_{[.70,.78]}$' -- point estimate keeps its leading zero, the Wilson CI
    bounds don't (they're always in [0, 1], so the "0." is redundant clutter across
    7 columns)."""
    return f"${acc:.2f}_{{[{_strip_leading_zero(lo)},{_strip_leading_zero(hi)}]}}$"


def write_latex_table(summary, out_path):
    langs = [l for l in cga.LANGUAGE_ORDER if l in summary["language"].unique()] if not summary.empty else []
    n_cols = len(langs) + 1

    header = "Condition & " + " & ".join(langs) + " \\\\"

    lines = []
    lines.append("% Auto-generated by scripts/compile_accuracy_appendix.py -- do not hand-edit.")
    lines.append(
        "% iclr2027_conference.sty only loads eso-pic/fancyhdr/natbib -- add "
        "\\usepackage{booktabs} and \\usepackage{longtable} to the preamble before "
        "pasting this in."
    )
    # The legend goes in ordinary prose *before* the table, not in \caption: longtable's
    # caption row does not wrap to \linewidth the way a normal table's does (measured
    # ~127pt overfull with the full legend inline), so a long caption there overflows.
    lines.append(
        "Language codes: hi = Hindi, id = Indonesian, ms = Malay, am = Amharic, "
        "ig = Igbo, sw = Swahili, yo = Yoruba. Conditions, in full: Base = base "
        "reasoning model; English reasoning = fine-tune for reasoning in English; "
        "Machine translation = fine-tune to perform machine translation; Native "
        "reasoning = fine-tune to perform native-language reasoning; Strategic/"
        "Synthetic CSW = fine-tune to perform strategically/synthetically "
        "code-switched reasoning; Translated prompts = fine-tune to translate "
        "reasoning prompts into English. Yoruba has no native-reasoning or "
        "synthetic-CSW fine-tune (not enough data to synthesize), marked ``--''. "
        "The translated-instructions Global PIQA variant translates the instruction "
        "scaffolding into the target language and covers only the 7 non-English languages by design."
    )
    lines.append("")
    # Grouped so \footnotesize/\tabcolsep stay local to the table -- ICLR's 5.5in text
    # block is too narrow for 7 language columns plus a Wilson-CI subscript at the
    # default 10pt/6pt tabcolsep (measured overfull; 1.5pt is the tightest that still
    # compiles clean under pdflatex against iclr2027_conference.sty, see verification
    # notes in the plan).
    lines.append("{\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{1.5pt}")
    lines.append(f"\\begin{{longtable}}{{l{'c' * len(langs)}}}")
    lines.append(
        "\\caption{Strict accuracy (unparseable answers scored incorrect) by "
        "condition, language, and model, for Global MMLU and both Global PIQA "
        "prompt variants. Each cell reports the point estimate with a Wilson "
        "95\\% confidence interval as a subscript; see the paragraph above for "
        "the language/condition legend.}"
    )
    lines.append("\\label{tab:accuracy-appendix} \\\\")
    lines.append("\\toprule")
    lines.append(header)
    lines.append("\\midrule")
    lines.append("\\endfirsthead")
    lines.append("\\toprule")
    lines.append(header)
    lines.append("\\midrule")
    lines.append("\\endhead")

    for dataset in DATASET_ORDER:
        dsub = summary[summary["dataset"] == dataset] if not summary.empty else summary
        if dsub.empty:
            continue

        ns = dsub["n"].unique()
        if len(ns) != 1:
            raise ValueError(
                f"Non-uniform n within dataset {dataset!r}: {sorted(int(x) for x in ns)} "
                "-- write_latex_table's block header assumes one n per dataset; state "
                "per-cell n instead if this ever stops holding."
            )
        n = int(ns[0])

        models = [m for m in cga.MODEL_DIR_TO_LABEL.values() if m in dsub["model"].unique()]
        for model in models:
            lines.append(
                f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{{DATASET_LABELS[dataset]}}} "
                f"--- {model} ($n={n}$ per cell)}} \\\\"
            )
            for condition in cga.CONDITION_ORDER:
                label = SHORT_CONDITION_LABELS[condition]
                cells = []
                for lang in langs:
                    row = dsub[
                        (dsub["condition"] == condition)
                        & (dsub["model"] == model)
                        & (dsub["language"] == lang)
                    ]
                    if row.empty:
                        cells.append("--")
                    else:
                        r = row.iloc[0]
                        cells.append(format_cell(r["acc_strict"], r["acc_lo"], r["acc_hi"]))
                lines.append(f"{label} & " + " & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{longtable}")
    lines.append("}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mmlu-postprocessed",
        default=DEFAULT_MMLU_POSTPROCESSED,
        help="Directory of postprocessed Global MMLU jsonl files (default: postprocessed-results-test/).",
    )
    parser.add_argument(
        "--piqa-postprocessed",
        default=DEFAULT_PIQA_POSTPROCESSED,
        help="Directory of postprocessed Global PIQA (English-framed) jsonl files "
        "(default: postprocessed-results-global-piqa-nonparallel/).",
    )
    parser.add_argument(
        "--piqa-translated-postprocessed",
        default=DEFAULT_PIQA_TRANSLATED_POSTPROCESSED,
        help="Directory of postprocessed Global PIQA (translated-instructions) jsonl files "
        "(default: postprocessed-results-global-piqa-nonparallel-translated-instructions/). "
        "Not present until that variant's Slurm pipeline has been run -- see the module "
        "docstring; its block is simply omitted from the table until then.",
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Where to write the csv/tex outputs (default: results/accuracy-appendix/).",
    )
    return parser


def main():
    args = build_parser().parse_args()

    dataset_dirs = {
        "global-mmlu": args.mmlu_postprocessed,
        "global-piqa": args.piqa_postprocessed,
        "global-piqa-translated-instructions": args.piqa_translated_postprocessed,
    }

    df = load_cells(dataset_dirs)
    if df.empty:
        sys.exit(f"No postprocessed files found under any of {list(dataset_dirs.values())}")

    summary = summarize(df)

    os.makedirs(args.results_dir, exist_ok=True)

    csv_path = os.path.join(args.results_dir, "accuracy_by_cell.csv")
    summary.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    tex_path = os.path.join(args.results_dir, "accuracy_appendix.tex")
    write_latex_table(summary, tex_path)
    print(f"Saved: {tex_path}")

    for dataset in DATASET_ORDER:
        found = not summary.empty and dataset in summary["dataset"].unique()
        status = "included" if found else "NOT FOUND (pipeline not yet run?)"
        print(f"{DATASET_LABELS[dataset]}: {status}")


if __name__ == "__main__":
    main()
