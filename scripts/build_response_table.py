#!/usr/bin/env python
"""Write one CSV row per ENCORE test-set response: validity and test-time tokens.

    python scripts/build_response_table.py \\
        --mmlu-dir postprocessed-results-test-rescored \\
        --piqa-dir postprocessed-results-global-piqa-nonparallel-translated-instructions \\
        --piqa-items results/global-piqa-translated-instructions/global_piqa_items.csv \\
        --out results/arr-revision/generation-robustness/response_table.csv
"""

import argparse
import csv
import glob
import json
import os
import sys

from filter_invalid_responses import invalid_reason, load_piqa_parsed_lookup

FIELDS = ["file", "dataset", "model", "condition", "language", "id", "correct",
          "correct_strict", "invalid", "invalid_reason", "truncated", "empty_reasoning",
          "gen_tokens", "think_tokens", "answer_tokens"]

TOKENIZERS = {
    "Qwen3-8B": "Qwen/Qwen3-8B",
    "Phi-4-reasoning": "microsoft/Phi-4-reasoning",
    "DeepSeek-R1-Distill-Llama-8B": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
}


def load_records(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def short_model(model):
    return str(model).split("/")[-1]


def _n(tok, text):
    if not text:
        return 0
    return len(tok(text, add_special_tokens=False).input_ids)


def count_tokens(content, tok):
    """Token counts for the whole generation and its reasoning / answer parts."""
    if not content:
        return {"gen_tokens": 0, "think_tokens": 0, "answer_tokens": 0}
    if "</think>" in content:
        think, answer = content.split("</think>", 1)
    else:
        think, answer = content, ""
    think = think.replace("<think>", "")
    return {"gen_tokens": _n(tok, content), "think_tokens": _n(tok, think),
            "answer_tokens": _n(tok, answer)}


def _split(content):
    if "</think>" in content:
        think, answer = content.split("</think>", 1)
    else:
        think, answer = content, ""
    return think.replace("<think>", ""), answer


def count_tokens_batch(contents, tok):
    """count_tokens() for a list of generations, tokenizing each part in one batch call (a HF
    fast tokenizer then runs the batch in parallel)."""
    texts = [c or "" for c in contents]
    parts = [_split(c) for c in texts]

    def lens(strings):
        idx = [i for i, s in enumerate(strings) if s]
        out = [0] * len(strings)
        if idx:
            ids = tok([strings[i] for i in idx], add_special_tokens=False).input_ids
            for i, x in zip(idx, ids):
                out[i] = len(x)
        return out

    gen = lens(texts)
    think = lens([p[0] for p in parts])
    answer = lens([p[1] for p in parts])
    return [{"gen_tokens": g, "think_tokens": t, "answer_tokens": a}
            for g, t, a in zip(gen, think, answer)]


def _as_int_bool(value):
    if isinstance(value, str):
        return int(value.strip().lower() == "true")
    return int(bool(value)) if value is not None else 0


def response_record(row, dataset, tok, piqa_lookup=None, file="", counts=None):
    """counts: precomputed count_tokens() output for this row (main() batches them)."""
    reason = invalid_reason(row, dataset, piqa_lookup) or ""
    content = row.get("content") or ""
    think = content.replace("<think>", "").split("</think>")[0] if "</think>" in content else None
    correct = _as_int_bool(row.get("correct"))
    rec = {"file": file, "dataset": dataset, "model": short_model(row.get("model")),
           "condition": row.get("condition"), "language": row.get("language"),
           "id": row.get("id"), "correct": correct,
           "correct_strict": int(correct == 1 and reason == ""),
           "invalid": int(reason != ""), "invalid_reason": reason,
           "truncated": int(reason == "truncated"),
           "empty_reasoning": int(think is not None and think.strip() == "")}
    rec.update(counts if counts is not None else count_tokens(content, tok))
    return rec


def load_tokenizer(model, cache_dir):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZERS.get(model, model), cache_dir=cache_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mmlu-dir")
    ap.add_argument("--piqa-dir")
    ap.add_argument("--piqa-items", help="global_piqa_items.csv (required with --piqa-dir)")
    ap.add_argument("--tokenizer-cache", default=os.path.expandvars("${HF_HOME}"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if os.path.exists(args.out):
        sys.exit(f"{args.out} already exists -- refusing to overwrite")
    if args.piqa_dir and not args.piqa_items:
        sys.exit("--piqa-items is required with --piqa-dir")
    lookup = load_piqa_parsed_lookup(args.piqa_items) if args.piqa_dir else None

    toks = {}
    out_rows = []
    for dataset, d in (("global-mmlu", args.mmlu_dir), ("global-piqa", args.piqa_dir)):
        if not d:
            continue
        files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
        if not files:
            sys.exit(f"no *.jsonl in {d}")
        for path in files:
            rows = load_records(path)
            if not rows:
                continue
            models = {short_model(r.get("model")) for r in rows}
            if len(models) != 1:
                sys.exit(f"{path}: more than one model ({sorted(models)})")
            m = models.pop()
            if m not in toks:
                toks[m] = load_tokenizer(m, args.tokenizer_cache)
            counts = count_tokens_batch([r.get("content") for r in rows], toks[m])
            for row, c in zip(rows, counts):
                out_rows.append(response_record(row, dataset, toks[m], lookup,
                                                file=os.path.basename(path), counts=c))
            print(f"{os.path.basename(path)}: {len(out_rows)} rows so far", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out_rows)
    os.replace(tmp, args.out)
    print(f"Saved: {args.out} ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
