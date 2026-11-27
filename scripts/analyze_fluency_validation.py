# analyze_fluency_validation.py
"""
Correlate the fluency judge's scores with a dataset's reference fluency scores.

Joins the raw judge outputs written by `scripts/lid.py --task fluency`
(fluency-outputs.jsonl) to the judge input written by
`scripts/prep_fluency_validation.py` (which carries `reference_score`), then
reports Spearman rho and Kendall tau-b with bootstrap 95% CIs and two-sided
p-values, per language and pooled. Rank correlations are used because the judge scores 1-3 and the
reference uses a different, finer scale.

Judge outputs are parsed with the paper's prep_lmer_data.parse_score. Outputs it
cannot parse are counted and excluded, never guessed.

Usage:
    python scripts/analyze_fluency_validation.py \
        --input ${CSR_WORK2}/fluency-validation/switchlingua-10lang/judge-input.jsonl \
        --judge-outputs ${CSR_WORK2}/fluency-validation/switchlingua-10lang/fluency/fluency-outputs.jsonl \
        --output-dir ${CSR_WORK2}/fluency-validation/switchlingua-10lang/analysis

Writes correlations.csv, crosstab.csv and summary.md into --output-dir, and
refuses to overwrite existing ones unless --force is given.
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from prep_lmer_data import parse_score

OUTPUT_FILES = ("correlations.csv", "crosstab.csv", "summary.md")


def safe_parse_score(raw):
    """parse_score, but None instead of an exception for an unparseable output."""
    try:
        return parse_score(raw)
    except (ValueError, AttributeError, TypeError):
        return None


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def merge(inputs, outputs):
    """One row per judge-input row, with `judge_score` (NaN if missing) and
    `status`: scored, unparseable, or not_judged."""
    raw_by_id = {}
    for row in outputs:
        if row["sample_id"] in raw_by_id:
            raise ValueError(f"duplicate judge output for sample_id {row['sample_id']}")
        raw_by_id[row["sample_id"]] = row["fluency_output"]

    rows = []
    for record in inputs:
        judged = record["id"] in raw_by_id
        raw = raw_by_id.get(record["id"])
        score = safe_parse_score(raw) if judged else None
        status = "not_judged" if not judged else ("unparseable" if score is None else "scored")
        rows.append({
            "id": record["id"],
            "language": record["language"],
            "reference_score": float(record["reference_score"]),
            "fluency_output": raw,
            "judge_score": np.nan if score is None else score,
            "status": status,
        })

    return pd.DataFrame(rows)


def _rank_correlations(judge, reference):
    """(spearman, kendall, spearman_p, kendall_p); p-values are scipy's two-sided defaults."""
    # Either side being constant leaves the correlation undefined (NaN).
    if len(judge) < 2 or np.all(judge == judge[0]) or np.all(reference == reference[0]):
        return np.nan, np.nan, np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spearman = stats.spearmanr(judge, reference)
        kendall = stats.kendalltau(judge, reference)  # tau-b: corrects for ties
        return (float(spearman.statistic), float(kendall.statistic),
                float(spearman.pvalue), float(kendall.pvalue))


def correlate(judge, reference, n_boot=1000, seed=0):
    """Spearman rho and Kendall tau-b with percentile-bootstrap 95% intervals and
    two-sided p-values (H0: no association)."""
    judge = np.asarray(judge, dtype=float)
    reference = np.asarray(reference, dtype=float)
    spearman, kendall, spearman_p, kendall_p = _rank_correlations(judge, reference)

    result = {"n": int(len(judge)), "spearman": spearman, "spearman_lo": np.nan, "spearman_hi": np.nan,
              "spearman_p": spearman_p,
              "kendall": kendall, "kendall_lo": np.nan, "kendall_hi": np.nan, "kendall_p": kendall_p}

    if n_boot > 0 and not np.isnan(spearman):
        rng = np.random.default_rng(seed)
        draws = np.array([
            _rank_correlations(judge[idx], reference[idx])
            for idx in (rng.integers(0, len(judge), len(judge)) for _ in range(n_boot))
        ])
        if not np.all(np.isnan(draws[:, 0])):
            result["spearman_lo"], result["spearman_hi"] = (float(x) for x in np.nanpercentile(draws[:, 0], [2.5, 97.5]))
            result["kendall_lo"], result["kendall_hi"] = (float(x) for x in np.nanpercentile(draws[:, 1], [2.5, 97.5]))

    return result


def summarize(df, n_boot=1000, seed=0):
    """Correlations per language (sorted) followed by a pooled "all" row."""
    groups = [(language, group) for language, group in sorted(df.groupby("language"), key=lambda g: g[0])]
    groups.append(("all", df))

    rows = []
    for language, group in groups:
        scored = group[group["status"] == "scored"]
        row = {"language": language}
        row.update(correlate(scored["judge_score"], scored["reference_score"], n_boot=n_boot, seed=seed))
        row["n_unparseable"] = int((group["status"] == "unparseable").sum())
        row["n_not_judged"] = int((group["status"] == "not_judged").sum())
        row["judge_mean"] = float(scored["judge_score"].mean()) if len(scored) else np.nan
        row["reference_mean"] = float(scored["reference_score"].mean()) if len(scored) else np.nan
        rows.append(row)

    columns = ["language", "n", "n_unparseable", "n_not_judged", "spearman", "spearman_lo", "spearman_hi",
               "spearman_p", "kendall", "kendall_lo", "kendall_hi", "kendall_p", "judge_mean", "reference_mean"]
    return pd.DataFrame(rows)[columns]


def crosstab(df):
    """Counts of judge score (rows) by reference score (columns), scored rows only."""
    scored = df[df["status"] == "scored"]
    return pd.crosstab(scored["judge_score"].astype(int), scored["reference_score"])


def _fmt(value):
    return "n/a" if pd.isna(value) else f"{value:.3f}"


def _fmt_p(value):
    if pd.isna(value):
        return "n/a"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _p_label(value):
    text = _fmt_p(value)
    return f"p{text}" if text.startswith("<") else f"p={text}"


def render_summary(summary, table, reference_source):
    lines = [
        "# Fluency judge validation",
        "",
        f"Reference scores: `{reference_source}`. Judge scores: 1-3 (paper's fluency judge).",
        "Rank correlations with percentile-bootstrap 95% intervals; `n/a` means the correlation is",
        "undefined because the judge (or the reference) gave a single score to every text.",
        "P-values are two-sided tests of no association (scipy's asymptotic defaults: t-distribution",
        "for Spearman, tie-corrected normal approximation for tau-b).",
        "",
        "| Language | n | Unparseable | Not judged | Spearman rho [95% CI], p | Kendall tau-b [95% CI], p |",
        "|---|---|---|---|---|---|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.language} | {row.n} | {row.n_unparseable} | {row.n_not_judged} "
            f"| {_fmt(row.spearman)} [{_fmt(row.spearman_lo)}, {_fmt(row.spearman_hi)}], {_p_label(row.spearman_p)} "
            f"| {_fmt(row.kendall)} [{_fmt(row.kendall_lo)}, {_fmt(row.kendall_hi)}], {_p_label(row.kendall_p)} |"
        )
    lines += ["", "## Judge score (rows) by reference score (columns)", "", table.to_string(), ""]
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Judge input JSONL from prep_fluency_validation.py.")
    parser.add_argument("--judge-outputs", required=True, help="fluency-outputs.jsonl from lid.py --task fluency.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Overwrite existing report files.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    paths = [os.path.join(args.output_dir, name) for name in OUTPUT_FILES]
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not args.force:
        sys.exit("Refusing to overwrite existing output(s) (pass --force to overwrite):\n  " + "\n  ".join(existing))

    inputs = read_jsonl(args.input)
    df = merge(inputs, read_jsonl(args.judge_outputs))
    summary = summarize(df, n_boot=args.n_boot, seed=args.seed)
    table = crosstab(df)
    sources = sorted({record.get("reference_source", "unknown") for record in inputs})

    os.makedirs(args.output_dir, exist_ok=True)
    summary.to_csv(paths[0], index=False)
    table.to_csv(paths[1])
    with open(paths[2], "w") as f:
        f.write(render_summary(summary, table, ", ".join(sources)))

    print(summary.to_string(index=False))
    print(f"\nWrote {', '.join(OUTPUT_FILES)} to {args.output_dir}")


if __name__ == "__main__":
    main()
