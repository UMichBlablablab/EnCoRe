#!/bin/bash
set -euo pipefail

EN=${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it
P=$EN/gmmlu-en-verified-split-partial

refuse_if_exists() {
    if [ -e "$1" ]; then
        echo "Refusing to overwrite existing file: $1" >&2
        exit 1
    fi
}

for f in gmmlu-sw-cot-all.jsonl gmmlu-sw-cot-all-deduped.jsonl \
         gmmlu-en-verified-with-sw-answers.jsonl gmmlu-en-verified-with-sw-answers-deduped.jsonl; do
    refuse_if_exists "$EN/$f"
done

cat "$P"_part*_translated_cot.jsonl > "$EN/gmmlu-sw-cot-all.jsonl"
python utils/dedup.py \
    --input_jsonl "$EN/gmmlu-sw-cot-all.jsonl" \
    --output_jsonl "$EN/gmmlu-sw-cot-all-deduped.jsonl" \
    --key id
wc -l "$EN/gmmlu-sw-cot-all.jsonl" "$EN/gmmlu-sw-cot-all-deduped.jsonl"

cat "$P"_part*_translated.jsonl > "$EN/gmmlu-en-verified-with-sw-answers.jsonl"
python utils/dedup.py \
    --input_jsonl "$EN/gmmlu-en-verified-with-sw-answers.jsonl" \
    --output_jsonl "$EN/gmmlu-en-verified-with-sw-answers-deduped.jsonl" \
    --key id
wc -l "$EN/gmmlu-en-verified-with-sw-answers.jsonl" "$EN/gmmlu-en-verified-with-sw-answers-deduped.jsonl"

for f in gmmlu-sw-cot-all-deduped.jsonl gmmlu-en-verified-with-sw-answers-deduped.jsonl; do
    python -c "
import json, sys
n = bad = 0
for line in open(sys.argv[1]):
    e = json.loads(line); n += 1
    if len(str(e['translation']).split('\n')) != len(e['sentences']):
        bad += 1
print(sys.argv[1].split('/')[-1], ':', n, 'rows,', bad, 'sentence-count mismatches (dropped by lid.py)')
" "$EN/$f"
done
