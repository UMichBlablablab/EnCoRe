"""Check results/ against the numbers printed in the paper (Figures 2-4, Tables 7-8).

python scripts/check_paper_numbers.py [--results-dir DIR] [--accuracy-csv CSV] [--tokens-csv CSV]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "tests" / "data" / "paper_numbers.json"
CONDITIONS = {
    "langbridge": "Fine-tune for reasoning in English",
    "parallel-prompts": "Fine-tune to translate reasoning prompts into English",
    "mt": "Fine-tune to perform machine translation",
    "native-bridge": "Fine-tune to perform native-language reasoning",
    "strategic-csw": "Fine-tune to perform strategically code-switched reasoning",
    "synthetic-csw": "Fine-tune to perform synthetically code-switched reasoning",
}
MT = "condition" + CONDITIONS["mt"]
PROMPT_TRANSLATION = "condition" + CONDITIONS["parallel-prompts"]


def pick(df, column, **where):
    for key, value in where.items():
        df = df[df[key] == value]
    if len(df) != 1:
        raise SystemExit(f"expected one row for {where}, found {len(df)}")
    return float(df[column].iloc[0])


def agrees(value, printed, decimals):
    return abs(value - printed) <= 0.5 * 10 ** -decimals + 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", type=Path, default=REPO / "results")
    ap.add_argument("--accuracy-csv", type=Path)
    ap.add_argument("--tokens-csv", type=Path)
    args = ap.parse_args()
    lmer = args.results_dir / "pooled-lmer"
    paper = json.loads(PAPER.read_text())
    failures = []

    def check(label, value, printed, decimals=2):
        if not agrees(value, printed, decimals):
            failures.append(label)
            print(f"MISMATCH {label}: paper {printed}, results {value:.4f}")

    core = pd.read_csv(args.results_dir / "taxonomy-lmer" / "taxonomy_glmer_coefs_boundary_rescored-v2-valid.csv")
    core = core[core["analysis"] == "adjusted"].set_index("term")
    for term, sign in (("accuracy_w", 1), ("fluency_w", -1)):
        if min(sign * core.loc[term, "conf.low"], sign * core.loc[term, "conf.high"]) <= 0:
            failures.append(f"Figure 2 {term}")
            print(f"MISMATCH Figure 2 {term}: the interval should exclude 0")

    acc = pd.read_csv(lmer / "pooled_glmer_coefs_final-rescored-valid.csv")
    for term, printed in (("accuracy_w", 0.23), ("switch_prompt_reasoning", 0.24),
                          ("matrix_langMatrix language other", -0.33)):
        check(f"Figure 3 left {term}",
              pick(acc, "estimate", scope="pooled", analysis="adjusted_vif-dropped", term=term), printed)

    dv = pd.concat([pd.read_csv(lmer / f"pooled_csw_dv_coefs_final4heatmap{s}-valid.csv") for s in ("", "_matrix")])
    for behavior, term, printed in (("switch_prompt_reasoning", MT, 0.22), ("accuracy_rating", MT, 0.05),
                                    ("accuracy_rating", PROMPT_TRANSLATION, 0.04), ("matrix_other", MT, -0.91)):
        check(f"Figure 3 right {behavior} {term}",
              pick(dv, "estimate", scope="pooled", analysis=f"dv:{behavior}_vif-dropped", term=term), printed)

    med = pd.read_csv(lmer / "pooled_glmer_mediation_mediation-boot500-rescored-valid.csv")
    tokens = pd.read_csv(args.tokens_csv or args.results_dir / "token-usage" / "token_fits_valid.csv")
    for slug, (total, ade, acme, token) in paper["table7"].items():
        for effect, printed in (("Total Effect", total), ("ADE", ade), ("ACME", acme)):
            for column, number in zip(("estimate", "boot.conf.low", "boot.conf.high"), printed):
                check(f"Table 7 {slug} {effect} {column}",
                      100 * pick(med, column, by="(all)", effect=effect, term="condition" + CONDITIONS[slug]), number)
        for column, number in zip(("pct_change", "pct_lo", "pct_hi"), token):
            check(f"Table 7 {slug} tokens {column}", pick(tokens, column, condition=CONDITIONS[slug]), number, 1)

    cells = pd.read_csv(args.accuracy_csv or args.results_dir / "accuracy-appendix" / "accuracy_by_cell.csv")
    cells = cells.set_index(["dataset", "model", "condition", "language"])
    matched = 0
    for dataset, model, condition, language, *printed in paper["table8"]:
        key = (dataset, model, condition, language)
        if key in cells.index and all(
                agrees(100 * cells.loc[key, c], n, 0) for c, n in zip(("acc_strict", "acc_lo", "acc_hi"), printed)):
            matched += 1
        else:
            print("MISMATCH Table 8", *key)
    print(f"Table 8: {matched}/{len(paper['table8'])} cells match")
    if failures or matched != len(paper["table8"]):
        sys.exit(1)
    print("Figures 2-4 and Table 7 match")


if __name__ == "__main__":
    main()
