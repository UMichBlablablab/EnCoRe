# prep_fluency_validation.py
"""
Build the input for the fluency-judge validation experiment.

Turns a reference-scored code-switching dataset into the JSONL that
`scripts/lid.py --task fluency` reads (one row per text, with `id` and
`thinking`), keeping the dataset's own fluency score as `reference_score` so
`scripts/analyze_fluency_validation.py` can correlate the judge against it.

Currently supported dataset: SwitchLingua_text (Shelton1013/SwitchLingua_text).

Usage:
    python scripts/prep_fluency_validation.py \
        --data-dir ${HF_HOME}/datasets--Shelton1013--SwitchLingua_text/snapshots/<sha> \
        --output ${CSR_WORK2}/fluency-validation/switchlingua-10lang/judge-input.jsonl \
        --n-per-language 500 --balance-scores

The output file is never overwritten: choose a new --output path instead.
"""

import argparse
import ast
import json
import os
import random
import sys
from collections import Counter, defaultdict

import pandas as pd

# The ten SwitchLingua languages used for the validation, each paired with English.
# German_French.csv and Can_Eng.csv (Cantonese) are deliberately left out.
SWITCHLINGUA_FILES = {
    "ar": "Arabic_eng.csv",
    "zh": "Chinese_eng.csv",
    "fr": "French_eng.csv",
    "de": "German_Eng.csv",
    "hi": "Hindi_eng.csv",
    "it": "Italian_eng.csv",
    "ja": "Japanese_eng.csv",
    "ko": "Korean_eng.csv",
    "ru": "Russian_eng.csv",
    "es": "Spanish_eng.csv",
}


def parse_text(cell):
    """Text to judge from a `data_generation_result` cell: a Python-literal list
    of utterances, joined with newlines. Returns None if there is no usable text."""
    if not isinstance(cell, str) or not cell.strip():
        return None

    try:
        value = ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        # A cell that is not a Python literal at all is taken as plain text; one
        # that starts like a list but does not parse is broken, not text.
        if cell.lstrip().startswith(("[", "{", "(")):
            return None
        value = cell

    if isinstance(value, str):
        utterances = [value]
    elif isinstance(value, (list, tuple)) and all(isinstance(u, str) for u in value):
        utterances = list(value)
    else:
        return None

    utterances = [u.strip() for u in utterances if u.strip()]
    return "\n".join(utterances) if utterances else None


def parse_reference_score(cell):
    """`fluency_score` from a `fluency_result` cell (a Python-literal dict).
    Returns None, never a guess, when the score is missing or not numeric."""
    if not isinstance(cell, str):
        return None

    try:
        value = ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        return None

    if not isinstance(value, dict):
        return None

    score = value.get("fluency_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None

    return float(score)


def load_switchlingua_language(path, code):
    """Read one SwitchLingua CSV. Returns (records, n_dropped); rows whose text or
    fluency score cannot be parsed are dropped and counted."""
    df = pd.read_csv(path)
    records, n_dropped = [], 0

    for row_number, (text_cell, fluency_cell) in enumerate(zip(df["data_generation_result"], df["fluency_result"])):
        text = parse_text(text_cell)
        score = parse_reference_score(fluency_cell)

        if text is None or score is None:
            n_dropped += 1
            continue

        records.append({
            # No "/" in ids: lid.py creates a directory per dirname(id).
            "id": f"switchlingua__{code}__{row_number}",
            "thinking": text,
            "language": code,
            "reference_score": score,
            "reference_source": "switchlingua",
            "source_file": path,
        })

    return records, n_dropped


def sample_records(records, n, seed, balance_scores=False):
    """Seeded sample of up to n records. With balance_scores, the sample is spread
    as evenly as possible over reference-score levels; a level with too few rows
    contributes all of them and its unused share goes to the other levels."""
    rng = random.Random(seed)

    if n >= len(records):
        return list(records)

    if not balance_scores:
        return rng.sample(records, n)

    by_level = defaultdict(list)
    for record in records:
        by_level[record["reference_score"]].append(record)

    # Fill the scarcest levels first so their leftover quota can be redistributed.
    levels = sorted(by_level, key=lambda level: (len(by_level[level]), level))
    sample, remaining = [], n
    for i, level in enumerate(levels):
        share = remaining // (len(levels) - i)
        take = min(len(by_level[level]), share)
        sample.extend(rng.sample(by_level[level], take))
        remaining -= take

    return sample


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["switchlingua"], default="switchlingua")
    parser.add_argument("--data-dir", required=True, help="Directory holding the dataset's per-language CSV files.")
    parser.add_argument("--output", required=True, help="Output JSONL path (must not exist).")
    parser.add_argument("--languages", nargs="+", choices=sorted(SWITCHLINGUA_FILES), default=sorted(SWITCHLINGUA_FILES))
    parser.add_argument("--n-per-language", type=int, default=500)
    parser.add_argument("--balance-scores", action="store_true",
                        help="Sample evenly across reference-score levels instead of uniformly at random.")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if os.path.exists(args.output):
        sys.exit(f"Refusing to overwrite existing output: {args.output}")

    rows = []
    for code in args.languages:
        path = os.path.join(args.data_dir, SWITCHLINGUA_FILES[code])
        records, n_dropped = load_switchlingua_language(path, code)
        sample = sample_records(records, args.n_per_language, args.seed, args.balance_scores)
        rows.extend(sample)

        available = sorted(Counter(r["reference_score"] for r in records).items())
        sampled = sorted(Counter(r["reference_score"] for r in sample).items())
        print(f"{code}: {len(records)} usable rows, {n_dropped} dropped, {len(sample)} sampled")
        print(f"  reference_score available: {dict(available)}")
        print(f"  reference_score sampled:   {dict(sampled)}")

    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "x") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
