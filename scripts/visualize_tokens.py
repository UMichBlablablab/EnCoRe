"""
Usage example:
    python visualize_tokens.py /path/to/dataset --sample_size 500 histogram.png
    python visualize_tokens.py /path/to/dataset --in_col input_ids --out_col labels
"""

import argparse
from datasets import load_from_disk
import matplotlib.pyplot as plt
import numpy as np
import os
from transformers import AutoTokenizer

os.environ["HF_HOME"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${HF_HOME}")

def main():
    p = argparse.ArgumentParser(description="Analyze tokenized sequence lengths")
    p.add_argument("dataset_path", help="Path to dataset saved with datasets.save_to_disk")
    p.add_argument("--sample_size", type=int, default=1000, help="Number of examples to randomly sample")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    p.add_argument("save_plot", help="Path to save the histogram plot (PNG).")
    p.add_argument("--in_col", type=str, default="input_ids", help="Column name containing input texts that were tokenized")
    p.add_argument("--out_col", type=str, default="labels", help="Column name containing target texts that were tokenized")
    p.add_argument("--model", type=str, required=True, help="Model to load tokenizer")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    print("using pad_token_id =", pad_token_id)
    
    ds = load_from_disk(args.dataset_path)

    # Shuffle and sample
    if len(ds) == 0:
        raise ValueError(f"Dataset at {args.dataset_path!r} is empty.")
    
    sampled = ds.shuffle(seed=args.seed).select(range(min(args.sample_size, len(ds))))

    # Validate requested column
    if args.in_col not in sampled.column_names or args.out_col not in sampled.column_names:
        raise KeyError(f"Columns {args.in_col!r} or {args.out_col!r} not found in dataset. Available columns: {sampled.column_names}")

    col_vals_in = sampled[args.in_col]
    col_vals_out = sampled[args.out_col]
    if len(col_vals_in) == 0 or len(col_vals_out) == 0:
        raise ValueError(f"Columns {args.in_col!r} or {args.out_col!r} are empty in the sampled dataset.")

    # Compute lengths robustly for common types:
    first = col_vals_in[0]
    if isinstance(first, (list, tuple, np.ndarray)):
        lengths = np.array([
            len([x for x in inp if x != pad_token_id]) + len([y for y in out if y != pad_token_id])
            for inp, out in zip(sampled[args.in_col], sampled[args.out_col])
        ])
    else:
        raise TypeError(f"Unsupported element type in column {args.in_col!r}: {type(first)}. "
                            "Provide a tokenized column (lists of token ids) or raw text strings.")

    # Compute statistics
    median = float(np.median(lengths))
    p95 = float(np.percentile(lengths, 95))
    p95_int = int(np.ceil(p95))

    print(f"Sampled {len(lengths)} examples")
    print(f"Median token length: {median:.1f}")
    print(f"95th percentile token length: {p95:.1f} -> round up to {p95_int} tokens")

    # Print every 5th percentile
    percentiles = np.arange(5, 100, 5)
    pct_vals = np.percentile(lengths, percentiles)
    print("Percentiles (every 5%):")
    for pctl, val in zip(percentiles, pct_vals):
        print(f"  {int(pctl):3d}th: {val:.1f} -> ceil {int(np.ceil(val))}")

    # Print a random source text (not tokenized) that would be truncated under the 95% cutoff
    over_idx = np.where(lengths > p95_int)[0]
    if len(over_idx) > 0:
        rng = np.random.default_rng(args.seed)
        sel = int(rng.choice(over_idx))
        print(f"\nExample text that would be truncated at {p95_int} tokens (token_count={lengths[sel]}):\n")
        print(sampled[args.in_col][sel])
        print(sampled[args.out_col][sel])
    else:
        print("\nNo examples exceed the 95% token cutoff; nothing would be truncated.")

    # Plot distribution
    plt.figure(figsize=(8, 5))
    plt.hist(lengths, bins=50, color="#4C72B0", edgecolor="black")
    plt.axvline(p95, color="red", linestyle="--", label=f"95th percentile = {p95_int}")
    plt.axvline(median, color="green", linestyle=":", label=f"median = {median:.0f}")
    plt.xlabel("Token length")
    plt.ylabel("Count")
    plt.title(f"Token length distribution (n={len(lengths)})")
    plt.legend()
    plt.tight_layout()

    if args.save_plot:
        plt.savefig(args.save_plot, dpi=150)
        print(f"Saved plot to {args.save_plot}")
    else:
        plt.show()


if __name__ == "__main__":
    main()