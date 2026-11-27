# compile_global_piqa_accuracy.py
# Compile per-item Global PIQA (nonparallel) accuracy across models, languages, and
# training-intervention conditions into a tidy table, an accuracy summary, a LaTeX
# table, and two figures (accuracy bars + parse rate).
#
# Row source: postprocessed-results-global-piqa-nonparallel/ (produced by
#   scripts/prep_lmer_data.py -- see the leaf scripts under
#   shell/output-analysis/global-piqa-nonparallel/prep-lmer/). Those files already carry
#   the code-switching behavior fields (cmi, m_index, i_index, burstiness, memory,
#   fluency_rating, accuracy_rating, train_exs, matrix) that
#   notebooks/global-piqa-interventions-forest.R needs to match the formulas in
#   notebooks/lme-model-final-final.Rmd -- so this script now writes those columns
#   through into global_piqa_items.csv as well.
#
# Usage:
#   python scripts/compile_global_piqa_accuracy.py
#   python scripts/compile_global_piqa_accuracy.py --postprocessed /path/to/postprocessed-dir
#   python scripts/compile_global_piqa_accuracy.py --root ${CSR_WORK}/reasoning-behavior
#   python scripts/compile_global_piqa_accuracy.py --no-root
#
# Outputs (repo-relative):
#   results/global-piqa/global_piqa_items.csv       (tidy per-item table; R reads this)
#   results/global-piqa/global_piqa_accuracy.csv    (per-cell accuracy summary)
#   results/global-piqa/global_piqa_accuracy.tex    (booktabs table for the paper)
#   figures/global-piqa-interventions/global-piqa-accuracy-bars.pdf (+ .png)
#   figures/global-piqa-interventions/global-piqa-parse-rate.pdf
import argparse
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_POSTPROCESSED = os.path.join(REPO_ROOT, "postprocessed-results-global-piqa-nonparallel")
DEFAULT_ROOT = os.path.expandvars("${CSR_WORK}/reasoning-behavior")
# Raw eval jsonl files end with this; the translated-instructions variant uses
# "global-piqa-nonparallel-translated-instructions.jsonl" (see --raw-glob-suffix).
DEFAULT_RAW_SUFFIX = "global-piqa-nonparallel.jsonl"
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "results", "global-piqa")
DEFAULT_FIGURES_DIR = os.path.join(REPO_ROOT, "figures", "global-piqa-interventions")

# Directory name (on disk under sft_data/) -> paper condition label.
# "baseline" is synthesized for files under baseline_eval/.
CONDITION_LABELS = {
    "baseline": "Base reasoning model",
    "langbridge": "Fine-tune for reasoning in English",
    "mt": "Fine-tune to perform machine translation",
    "native-bridge": "Fine-tune to perform native-language reasoning",
    "parallel-prompts": "Fine-tune to translate reasoning prompts into English",
    "strategic-csw": "Fine-tune to perform strategically code-switched reasoning",
    "synthetic-csw": "Fine-tune to perform synthetically code-switched reasoning",
}
# Inverse mapping -- the postprocessed jsonl records carry the paper label directly
# (in "condition"), not the on-disk directory slug.
LABEL_TO_CONDITION = {v: k for k, v in CONDITION_LABELS.items()}

# Fixed display order for tables/figures (baseline first, rest alphabetical by slug).
CONDITION_ORDER = [
    "baseline",
    "langbridge",
    "mt",
    "native-bridge",
    "strategic-csw",
    "synthetic-csw",
    "parallel-prompts",
]
INCOMPLETE_CONDITIONS = {}

MODEL_DIR_TO_LABEL = {
    "DeepSeek-R1-Distill-Llama-8B": "DeepSeek-R1-Distill-Llama-8B",
    "Phi-4-reasoning": "Phi-4-reasoning",
    "Qwen3-8B": "Qwen3-8B",
}

LANGUAGE_ORDER = ["en", "hi", "id", "ms", "am", "ig", "sw", "yo"]

EXPECTED_N_PER_CELL = 100

# Raw-tree filenames that share the "*global-piqa-nonparallel.jsonl" suffix with the
# actual eval result files but are not eval results (rating/LID/CSW artifacts).
SKIP_PREFIXES = ("csw-", "accuracy-outputs-", "fluency-outputs-", "word-lid-", "output-lids")


def find_postprocessed_files(postprocessed_dir):
    return sorted(glob.glob(os.path.join(postprocessed_dir, "*.jsonl")))


def model_label_from_path(path):
    """The model short name is the parent directory of the result file."""
    return os.path.basename(os.path.dirname(path))


def find_raw_result_files(root, raw_suffix=DEFAULT_RAW_SUFFIX):
    """Return {(condition_slug, language, model_short): path} for the eval result
    files under baseline_eval/ and sft_data/, skipping rating/LID/CSW artifacts."""
    found = {}

    for path in sorted(glob.glob(os.path.join(root, "baseline_eval", "*", "*", "*", "*" + raw_suffix))):
        if os.path.basename(path).startswith(SKIP_PREFIXES):
            continue
        # baseline_eval/<lg>/<Org>/<Model>/<file>
        rel = os.path.relpath(path, os.path.join(root, "baseline_eval"))
        lang = rel.split(os.sep)[0]
        found[("baseline", lang, model_label_from_path(path))] = path

    for path in sorted(glob.glob(os.path.join(root, "sft_data", "*", "*", "*", "*", "*" + raw_suffix))):
        if os.path.basename(path).startswith(SKIP_PREFIXES):
            continue
        # sft_data/<condition>/<lg>/<Org>/<Model>/<file>
        rel = os.path.relpath(path, os.path.join(root, "sft_data"))
        parts = rel.split(os.sep)
        condition, lang = parts[0], parts[1]
        found[(condition, lang, model_label_from_path(path))] = path

    return found


def build_parsed_lookup(root, raw_suffix=DEFAULT_RAW_SUFFIX):
    """Return ({(condition_slug, language, model_short, item_id): parsed_bool}, raw_cells)
    from the raw eval jsonl under root, so parse rate can be joined back onto the
    postprocessed rows (which already fold unparseable answers into correct=False)."""
    raw_cells = find_raw_result_files(root, raw_suffix)
    lookup = {}

    for (condition, lang, model_short), path in raw_cells.items():
        with open(path) as f:
            lines = [json.loads(l) for l in f if l.strip()]

        for r in lines:
            correct = r.get("correct")
            # Bare `NaN` literals (not JSON `null`) mark unparseable answers; json.loads
            # parses those as float('nan'), which is not None -- must check isnan
            # explicitly (see the same caveat in scripts/prep_lmer_data.py).
            is_nan = isinstance(correct, float) and np.isnan(correct)
            parsed = not (correct is None or is_nan)
            lookup[(condition, lang, model_short, r["id"])] = parsed

    return lookup, raw_cells


def matrix_top_languages(matrix):
    """Flatten the {"top_languages": [...], "max_count": n} dict (or None) written by
    scripts/get_csw_metrics.py into a single comma-joined string, or None."""
    if not matrix:
        return None
    top = matrix.get("top_languages")
    if not top:
        return None
    return ", ".join(top)


def load_items(postprocessed_dir, root, raw_suffix=DEFAULT_RAW_SUFFIX):
    files = find_postprocessed_files(postprocessed_dir)
    if not files:
        sys.exit(f"No Global PIQA postprocessed files found under {postprocessed_dir}")

    parsed_lookup, raw_cells = (None, {})
    if root is not None:
        if os.path.isdir(root):
            parsed_lookup, raw_cells = build_parsed_lookup(root, raw_suffix)
        else:
            print(
                f"WARNING: --root {root} not found -- parse rate unavailable, "
                "treating all answers as parsed",
                file=sys.stderr,
            )

    rows = []
    seen_cells = set()
    unmatched = 0
    # Rows the raw file marks unparsed but the postprocessed file marks correct. See the
    # guard after the loop.
    impossible = []

    for path in files:
        with open(path) as f:
            lines = [json.loads(l) for l in f if l.strip()]

        if not lines:
            print(f"WARNING: {path} is empty -- skipped", file=sys.stderr)
            continue

        condition_label = lines[0]["condition"]
        condition = LABEL_TO_CONDITION.get(condition_label, condition_label)
        language = lines[0]["language"]
        model_short = lines[0]["model"].split("/")[-1]
        model = MODEL_DIR_TO_LABEL.get(model_short, model_short)

        cell = (condition, language, model)
        if cell in seen_cells:
            print(f"WARNING: duplicate cell {cell} -- second file {path} ignored", file=sys.stderr)
            continue
        seen_cells.add(cell)

        if len(lines) != EXPECTED_N_PER_CELL:
            print(
                f"WARNING: {path} has {len(lines)} rows (expected {EXPECTED_N_PER_CELL})",
                file=sys.stderr,
            )

        ids = [r["id"] for r in lines]
        if len(ids) != len(set(ids)):
            print(f"WARNING: duplicate item ids within {path}", file=sys.stderr)

        for r in lines:
            correct_strict = bool(r["correct"])

            if parsed_lookup is not None:
                key = (condition, language, model_short, r["id"])
                if key in parsed_lookup:
                    parsed = parsed_lookup[key]
                else:
                    parsed = True
                    unmatched += 1
            else:
                parsed = True

            if correct_strict and not parsed:
                impossible.append((condition, language, model_short, r["id"]))

            rows.append(
                dict(
                    condition=condition,
                    condition_label=condition_label,
                    language=language,
                    model=model,
                    item_id=r["id"],
                    correct=(correct_strict if parsed else None),
                    correct_strict=correct_strict,
                    parsed=parsed,
                    cmi=r.get("cmi"),
                    m_index=r.get("m_index"),
                    i_index=r.get("i_index"),
                    burstiness=r.get("burstiness"),
                    memory=r.get("memory"),
                    accuracy_rating=r.get("accuracy_rating"),
                    fluency_rating=r.get("fluency_rating"),
                    train_exs=r.get("train_exs"),
                    supported=r.get("supported"),
                    mt=r.get("mt"),
                    mt_used=r.get("mt_used"),
                    matrix_top_languages=matrix_top_languages(r.get("matrix")),
                )
            )

    # Guard against joining one prompt variant's raw files onto the other variant's
    # postprocessed files. Both variants share item ids (and their postprocessed
    # filenames share an ending), so the join itself cannot tell them apart. But
    # prep_lmer_data.py folds an unparseable answer into correct=False, so a row that
    # is unparsed in the raw file and correct in the postprocessed file cannot come
    # from a matching pair. Exits before main() writes anything.
    if impossible:
        examples = "; ".join("/".join(map(str, key)) for key in impossible[:3])
        sys.exit(
            f"ERROR: {len(impossible)} rows are unparsed in the raw files under {root} "
            f"(suffix '{raw_suffix}') but correct in {postprocessed_dir} (e.g. {examples}). "
            "The raw files do not belong to this postprocessed variant, so parse rates and "
            "parsed-only accuracy would be wrong. Pass the matching --raw-glob-suffix "
            "(global-piqa-nonparallel-translated-instructions.jsonl for the "
            "translated-instructions variant), or --no-root to skip the parse-rate join. "
            "Nothing was written."
        )

    if parsed_lookup is not None and unmatched:
        print(
            f"WARNING: {unmatched} postprocessed rows had no match in --root raw files "
            "-- assumed parsed",
            file=sys.stderr,
        )

    df = pd.DataFrame(rows)
    return df, files, raw_cells


def wilson_ci(successes, n):
    if n == 0:
        return np.nan, np.nan
    lo, hi = proportion_confint(successes, n, alpha=0.05, method="wilson")
    return lo, hi


def summarize(df):
    records = []
    for (condition, lang, model), g in df.groupby(["condition", "language", "model"]):
        n = len(g)
        n_parsed = int(g["parsed"].sum())
        n_correct_parsed = int(g.loc[g["parsed"], "correct"].sum())
        acc_parsed = n_correct_parsed / n_parsed if n_parsed else np.nan
        lo, hi = wilson_ci(n_correct_parsed, n_parsed)
        acc_strict = g["correct_strict"].mean()
        records.append(
            dict(
                condition=condition,
                condition_label=CONDITION_LABELS.get(condition, condition),
                language=lang,
                model=model,
                n=n,
                n_parsed=n_parsed,
                parse_rate=n_parsed / n if n else np.nan,
                acc_parsed=acc_parsed,
                acc_parsed_lo=lo,
                acc_parsed_hi=hi,
                acc_strict=acc_strict,
                incomplete=condition in INCOMPLETE_CONDITIONS,
            )
        )
    summary = pd.DataFrame(records)
    return summary


def report_missing_cells(summary, raw_cells):
    conditions = [c for c in CONDITION_ORDER]
    models = list(MODEL_DIR_TO_LABEL.values())
    have = set(zip(summary["condition"], summary["language"], summary["model"]))

    # Expected language set per condition: baseline gets all 8 (incl. en); the
    # rest get the 7 non-English intervention languages.
    non_en_langs = [l for l in LANGUAGE_ORDER if l != "en"]

    missing = []
    for condition in conditions:
        langs = LANGUAGE_ORDER if condition == "baseline" else non_en_langs
        for lang in langs:
            for model in models:
                if (condition, lang, model) not in have:
                    missing.append((condition, lang, model))

    print(f"\n=== Coverage: {len(have)} cells present (from postprocessed dir) ===")
    if missing:
        print(f"=== {len(missing)} cells missing from postprocessed dir ===")
        for condition, lang, model in missing:
            print(f"  MISSING: condition={condition} language={lang} model={model}")
    else:
        print("=== No missing cells ===")

    # Cells that exist in the raw --root tree but never made it into the postprocessed
    # dir (e.g. never run through scripts/prep_lmer_data.py). Reported, not fixed here.
    if raw_cells:
        raw_only = sorted(set(raw_cells) - have)
        if raw_only:
            print(f"\n=== {len(raw_only)} cells present under --root but not in postprocessed dir ===")
            for condition, lang, model in raw_only:
                print(f"  RAW-ONLY: condition={condition} language={lang} model={model}")

    return missing


def write_latex_table(summary, out_path):
    langs = [l for l in LANGUAGE_ORDER if l in summary["language"].unique()]
    # One sub-table block per model, conditions as rows, languages as columns.
    models = [m for m in MODEL_DIR_TO_LABEL.values() if m in summary["model"].unique()]

    lines = []
    lines.append("% Auto-generated by scripts/compile_global_piqa_accuracy.py -- do not hand-edit.")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    for model in models:
        lines.append(f"\\textbf{{{model}}}\\\\[2pt]")
        col_spec = "l" + "c" * len(langs)
        lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
        lines.append("\\toprule")
        header = "Condition & " + " & ".join(langs) + " \\\\"
        lines.append(header)
        lines.append("\\midrule")
        for condition in CONDITION_ORDER:
            label = CONDITION_LABELS[condition]
            cells = []
            for lang in langs:
                row = summary[
                    (summary["condition"] == condition)
                    & (summary["language"] == lang)
                    & (summary["model"] == model)
                ]
                if row.empty:
                    cells.append("--")
                    continue
                r = row.iloc[0]
                acc_str = f"{r['acc_parsed']:.2f}"
                if r["parse_rate"] < 0.95:
                    acc_str += f"$^{{{r['parse_rate']*100:.0f}\\%}}$"
                if r["incomplete"]:
                    acc_str += "$^{\\dagger}$"
                cells.append(acc_str)
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}\\\\[8pt]")
    lines.append(
        "\\caption{Global PIQA (nonparallel) accuracy by condition, language, and model. "
        "Superscript percentages mark cells where the answer-parse rate fell below 95\\% "
        "(parse rate is joined in from the raw eval outputs under --root; see "
        "scripts/compile\\_global\\_piqa\\_accuracy.py).}"
    )
    lines.append("\\label{tab:global-piqa-accuracy}")
    lines.append("\\end{table}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def wilson_errbar(row, acc_col="acc_parsed", lo_col="acc_parsed_lo", hi_col="acc_parsed_hi"):
    """Return (lower_err, upper_err) as distances from the point estimate."""
    lo = row[acc_col] - row[lo_col]
    hi = row[hi_col] - row[acc_col]
    return max(lo, 0), max(hi, 0)


# Categorical palette (validated colorblind-safe order), one hue per condition.
CONDITION_COLORS = {
    "baseline": "#2a78d6",           # blue
    "langbridge": "#eb6834",          # orange
    "mt": "#1baf7a",                  # aqua
    "native-bridge": "#eda100",       # yellow
    "strategic-csw": "#e87ba4",       # magenta
    "synthetic-csw": "#4a3aa7",       # violet
    "parallel-prompts": "#9a9a9a",    # gray -- incomplete condition, muted deliberately
}


def plot_accuracy_bars(
    summary,
    out_dir,
    acc_col="acc_parsed",
    lo_col="acc_parsed_lo",
    hi_col="acc_parsed_hi",
    chance=0.5,
    stem="global-piqa-accuracy-bars",
    title="Global PIQA (nonparallel) accuracy by condition, language, and model",
):
    """Grouped bars (one panel per model, languages on x, one bar per condition) with
    Wilson CI error bars. The defaults draw the Global PIQA figure; the keyword args
    let other datasets reuse it (see scripts/plot_global_mmlu_accuracy_bars.py).
    Writes <out_dir>/<stem>.{pdf,png} and returns the (closed) figure."""
    models = [m for m in MODEL_DIR_TO_LABEL.values() if m in summary["model"].unique()]
    langs = [l for l in LANGUAGE_ORDER if l in summary["language"].unique()]
    conditions = [c for c in CONDITION_ORDER if c in summary["condition"].unique()]

    fig, axes = plt.subplots(len(models), 1, figsize=(12, 4.2 * len(models)), sharex=True)
    if len(models) == 1:
        axes = [axes]

    n_cond = len(conditions)
    bar_width = 0.8 / n_cond
    x = np.arange(len(langs))

    for ax, model in zip(axes, models):
        for i, condition in enumerate(conditions):
            heights, lo_errs, hi_errs, xpos = [], [], [], []
            for j, lang in enumerate(langs):
                row = summary[
                    (summary["condition"] == condition)
                    & (summary["language"] == lang)
                    & (summary["model"] == model)
                ]
                if row.empty:
                    continue
                r = row.iloc[0]
                lo, hi = wilson_errbar(r, acc_col, lo_col, hi_col)
                heights.append(r[acc_col])
                lo_errs.append(lo)
                hi_errs.append(hi)
                xpos.append(x[j] + (i - (n_cond - 1) / 2) * bar_width)
            if not heights:
                continue
            ax.bar(
                xpos,
                heights,
                width=bar_width * 0.9,
                color=CONDITION_COLORS[condition],
                label=CONDITION_LABELS[condition] + (" (incomplete)" if condition in INCOMPLETE_CONDITIONS else ""),
                yerr=[lo_errs, hi_errs],
                error_kw=dict(elinewidth=1, capsize=2),
            )
        ax.axhline(chance, linestyle="--", color="#8a8a8a", linewidth=1, zorder=0)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy")
        ax.set_title(model, loc="left", fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(langs)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("Language")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), frameon=False)
    fig.suptitle(title, y=1.0)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        out_path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)
    return fig


def plot_parse_rate(summary, out_dir):
    models = [m for m in MODEL_DIR_TO_LABEL.values() if m in summary["model"].unique()]
    conditions = [c for c in CONDITION_ORDER if c in summary["condition"].unique()]

    pivot = summary.groupby(["condition", "model"])["parse_rate"].mean().unstack("model")
    pivot = pivot.reindex(index=[c for c in conditions if c in pivot.index], columns=models)

    fig, ax = plt.subplots(figsize=(8, 0.6 * len(pivot) + 1.5))
    n_models = len(models)
    bar_height = 0.8 / n_models
    y = np.arange(len(pivot))

    model_colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    for i, model in enumerate(models):
        ypos = y + (i - (n_models - 1) / 2) * bar_height
        ax.barh(ypos, pivot[model], height=bar_height * 0.9, color=model_colors[i % len(model_colors)], label=model)

    ax.set_yticks(y)
    ax.set_yticklabels([CONDITION_LABELS[c] for c in pivot.index])
    ax.set_xlabel("Answer parse rate")
    ax.set_xlim(0, 1)
    ax.axvline(1.0, color="#c9c9c9", linewidth=1, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Share of answers with a parseable A/B response, by condition and model")
    fig.tight_layout()

    out_path = os.path.join(out_dir, "global-piqa-parse-rate.pdf")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--postprocessed",
        default=DEFAULT_POSTPROCESSED,
        help="Directory of postprocessed Global PIQA jsonl files, produced by scripts/prep_lmer_data.py "
        "(default: postprocessed-results-global-piqa-nonparallel/).",
    )
    parser.add_argument(
        "--root",
        default=DEFAULT_ROOT,
        help="Root of the raw reasoning-behavior results tree, used only to recover the answer-parse "
        "rate (the postprocessed files already score unparseable answers as incorrect). "
        "Pass --no-root to skip this join.",
    )
    parser.add_argument(
        "--no-root",
        action="store_true",
        help="Skip the --root join; parse rate is then reported as 100%% for every cell.",
    )
    parser.add_argument(
        "--raw-glob-suffix",
        default=DEFAULT_RAW_SUFFIX,
        help="Filename suffix of the raw eval jsonl files under --root (default: %(default)s). Use "
        "global-piqa-nonparallel-translated-instructions.jsonl for the translated-instructions variant.",
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Where to write the csv/tex outputs (default: results/global-piqa/). Point this elsewhere "
        "for a variant run so the committed outputs are not overwritten.",
    )
    parser.add_argument(
        "--figures-dir",
        default=DEFAULT_FIGURES_DIR,
        help="Where to write the figures (default: figures/global-piqa-interventions/).",
    )
    return parser


def main():
    args = build_parser().parse_args()

    root = None if args.no_root else args.root

    results_dir = args.results_dir
    figures_dir = args.figures_dir
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df, files, raw_cells = load_items(args.postprocessed, root, args.raw_glob_suffix)
    print(f"Loaded {len(files)} postprocessed files, {len(df)} item rows.")

    items_path = os.path.join(results_dir, "global_piqa_items.csv")
    df.to_csv(items_path, index=False)
    print(f"Saved: {items_path}")

    summary = summarize(df)
    summary_path = os.path.join(results_dir, "global_piqa_accuracy.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    report_missing_cells(summary, raw_cells)

    tex_path = os.path.join(results_dir, "global_piqa_accuracy.tex")
    write_latex_table(summary, tex_path)
    print(f"Saved: {tex_path}")

    plot_accuracy_bars(summary, figures_dir)
    plot_parse_rate(summary, figures_dir)


if __name__ == "__main__":
    main()
