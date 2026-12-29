#!/bin/bash
set -euo pipefail

SW=${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it
OUT=$SW/gmmlu-sw-native-reasoning-v14.jsonl

if [ -e "$OUT" ]; then
    echo "Refusing to overwrite existing file: $OUT" >&2
    exit 1
fi

python scripts/compile_jsonl.py \
    "$SW/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v14.jsonl" \
    "$SW/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-stitched-v14.jsonl" \
    "$OUT" \
    --f2_target answer \
    --f2_new_name answer \
    --f1_target improved_mt_txt \
    --f1_new_name translation
