#!/bin/bash
# Step 6: merge filtered improved CoT with stitched answers into the Gemma Swahili
# demonstration file consumed by curate_en_bridge.py. Unlike the Qwen-era
# compile-native-sw-demos.sh, both inputs (and the output) live under langbridge/sw/google/.
# Run from the repo root after stitch_sw_answer_gemma.sh. Refuses to overwrite.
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
