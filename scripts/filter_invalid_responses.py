#!/usr/bin/env python
"""Copy an ENCORE postprocessed directory with invalid responses removed."""

import argparse
import csv
import glob
import json
import math
import os
import sys

from recode_csw_rows import is_truncated_generation

DATASETS = ("global-mmlu", "global-piqa", "taxonomy")
TAXONOMY_MMLU = ("Global MMLU Lite", "MMLU ProX Lite")
AUDIT_FIELDS = ["file", "dataset", "model", "condition", "language",
                "n_in", "n_kept", "n_truncated", "n_unparsed"]


def piqa_key(row):
    """(condition label, language, model short name, item id) -- the key shared by the
    postprocessed rows and global_piqa_items.csv."""
    model = str(row.get("model", "")).split("/")[-1]
    return (row["condition"], row["language"], model, str(row["id"]))


def load_piqa_parsed_lookup(path):
    lookup = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["condition_label"], r["language"], r["model"].split("/")[-1], str(r["item_id"]))
            lookup[key] = r["parsed"].strip().lower() == "true"
    return lookup


def raw_to_post_name(raw_path):
    """x.jsonl -> x-post.jsonl, the postprocessed file built from a raw eval file."""
    base = os.path.basename(raw_path)
    return base[:-len(".jsonl")] + "-post.jsonl"


def load_piqa_raw_lookup(raw_paths):
    """{postprocessed file name: {item id: parsed}} from raw Global PIQA eval files."""
    lookup = {}
    for path in raw_paths:
        name = raw_to_post_name(path)
        if name in lookup:
            raise ValueError(f"two raw files map to {name}; narrow --piqa-raw")
        by_id = {}
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                c = r.get("correct")
                by_id[str(r["id"])] = not (c is None or (isinstance(c, float) and math.isnan(c)))
        lookup[name] = by_id
    return lookup


def _taxonomy_reason(row):
    row_id = str(row["id"])
    dataset = row_id.split("__")[0]
    if dataset in TAXONOMY_MMLU:
        if "pred_letter" not in row:
            raise KeyError(f"taxonomy row {row_id} has no pred_letter -- use a rescored-v2 input")
        return "unparsed" if row["pred_letter"] is None else None
    if dataset == "UniMoral":
        rq = row_id.split("__")[-1].split("_")[0]
        if rq == "RQ4":
            return None
        if "pred_label" not in row:
            raise KeyError(f"taxonomy row {row_id} has no pred_label -- use a rescored-v2 input")
        return "unparsed" if row["pred_label"] is None else None
    raise ValueError(f"taxonomy row {row_id}: unknown dataset {dataset!r}")


def _is_truncated(row):
    if "content" in row and row["content"] is not None:
        return is_truncated_generation(row["content"])
    return row.get("pred_source") == "no_thinking_terminator"


def invalid_reason(row, dataset, piqa_lookup=None, raw_by_id=None):
    """None if the response is validly formatted, else "truncated" or "unparsed". raw_by_id:
    {item id: parsed} from this row's raw Global PIQA file, used when the row is not in
    piqa_lookup."""
    if dataset == "taxonomy":
        return _taxonomy_reason(row)
    if _is_truncated(row):
        return "truncated"
    if dataset == "global-mmlu":
        if "pred_letter" not in row:
            raise KeyError("Global MMLU row has no pred_letter -- use a *-rescored input")
        return "unparsed" if row["pred_letter"] is None else None
    if dataset == "global-piqa":
        key = piqa_key(row)
        if piqa_lookup is not None and key in piqa_lookup:
            parsed = piqa_lookup[key]
        elif raw_by_id is not None and str(row["id"]) in raw_by_id:
            parsed = raw_by_id[str(row["id"])]
        else:
            raise KeyError(f"Global PIQA row {key} not in the parsed lookup or its raw file")
        return None if parsed else "unparsed"
    raise ValueError(f"unknown dataset {dataset!r}")


def filter_file(in_path, out_path, dataset, piqa_lookup=None, raw_by_id=None):
    """Return the audit counts for in_path; write the valid rows to out_path unless it already
    exists."""
    with open(in_path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    kept, n_trunc, n_unparsed = [], 0, 0
    for r in rows:
        reason = invalid_reason(r, dataset, piqa_lookup, raw_by_id)
        if reason is None:
            kept.append(r)
        elif reason == "truncated":
            n_trunc += 1
        else:
            n_unparsed += 1
    if not os.path.exists(out_path):
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, out_path)
    first = rows[0] if rows else {}
    return {"file": os.path.basename(in_path), "dataset": dataset,
            "model": first.get("model"), "condition": first.get("condition"),
            "language": first.get("language"), "n_in": len(rows), "n_kept": len(kept),
            "n_truncated": n_trunc, "n_unparsed": n_unparsed}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--audit", required=True, help="per-file counts CSV (must not exist)")
    ap.add_argument("--piqa-items", default=None,
                    help="global_piqa_items.csv with a `parsed` column (Global PIQA only)")
    ap.add_argument("--piqa-raw", action="append", default=[], metavar="GLOB",
                    help="raw Global PIQA eval files for cells not in --piqa-items "
                         "(Gemma teacher); repeatable")
    args = ap.parse_args(argv)

    if os.path.realpath(args.in_dir) == os.path.realpath(args.out_dir):
        sys.exit("--out-dir must differ from --in-dir")
    if os.path.exists(args.audit):
        sys.exit(f"{args.audit} already exists -- refusing to overwrite")
    if args.dataset == "global-piqa" and not (args.piqa_items or args.piqa_raw):
        sys.exit("--piqa-items or --piqa-raw is required for --dataset global-piqa")
    lookup = load_piqa_parsed_lookup(args.piqa_items) if args.piqa_items else None
    raw_paths = []
    for pattern in args.piqa_raw:
        matched = sorted(glob.glob(pattern))
        if not matched:
            sys.exit(f"--piqa-raw {pattern} matches no files")
        raw_paths.extend(matched)
    raw_lookup = load_piqa_raw_lookup(raw_paths)

    files = sorted(glob.glob(os.path.join(args.in_dir, "*.jsonl")))
    if not files:
        sys.exit(f"no .jsonl files in {args.in_dir}")
    os.makedirs(args.out_dir, exist_ok=True)
    audit = [filter_file(p, os.path.join(args.out_dir, os.path.basename(p)), args.dataset, lookup,
                         raw_lookup.get(os.path.basename(p)))
             for p in files]

    os.makedirs(os.path.dirname(os.path.abspath(args.audit)), exist_ok=True)
    with open(args.audit, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=AUDIT_FIELDS)
        w.writeheader()
        w.writerows(audit)
    tot = {k: sum(a[k] for a in audit) for k in ("n_in", "n_kept", "n_truncated", "n_unparsed")}
    print(f"{args.dataset}: {len(files)} files, {tot['n_in']} rows in, {tot['n_kept']} kept, "
          f"{tot['n_truncated']} truncated, {tot['n_unparsed']} unparsed dropped -> {args.out_dir}")


if __name__ == "__main__":
    main()
