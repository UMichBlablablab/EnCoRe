#!/bin/bash
# Step 5: append the answer box to the filtered improved Swahili answer translations.
# Run from the repo root after filter-sw-mt-outputs-gemma.sh. Refuses to overwrite.
set -euo pipefail

SW=${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it
OUT=$SW/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-stitched-v14.jsonl

if [ -e "$OUT" ]; then
    echo "Refusing to overwrite existing file: $OUT" >&2
    exit 1
fi

python scripts/stitch_answers.py \
    "$SW/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v14.jsonl" \
    "$OUT" \
    --f1 "improved_mt_txt" \
    --f2 answer_box
