#!/bin/bash
# Step 4: filter the Apertus-improved Gemma Swahili MT (run compile-improved-sw-mt-gemma.sh first).
# The commented-out blocks below filtered RAW SeamlessM4T output (before Apertus refinement)
# or pointed at the Qwen-era v13 files; superseded by the v14 blocks at the end.
# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0_translated_cot.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0_translated_cot_filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0_translated_cot_bad.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10
#
# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-1_translated_cot.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-1_translated_cot_filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-1_translated_cot_bad.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10
#
# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-2_translated_cot.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-2_translated_cot_filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-2_translated_cot_bad.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10
#
# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part1_translated_cot.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part1_translated_cot_filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part1_translated_cot_bad.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v12.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-bad-v12.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v12.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-bad-v12.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v13.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-bad-v13.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10
#
# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-v13.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v13.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-bad-v13.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10
# ---- v14 filter (live code) ----
# Usage: filter-sw-mt-outputs-gemma.sh [--only {answers,cot,both}]   (default: both)
# BASE and PYTHON can be overridden from the environment (used by
# tests/test_compile_improved_sw_mt_gemma.py).
set -euo pipefail

BASE=${BASE:-${CSR_WORK}/reasoning-behavior/sft_data/langbridge}
PYTHON=${PYTHON:-python}
SW=$BASE/sw/google/gemma-4-26B-A4B-it

ONLY=both
while [ $# -gt 0 ]; do
    case "$1" in
        --only) ONLY=${2:-}; shift 2 || shift ;;
        --only=*) ONLY=${1#*=}; shift ;;
        *) echo "Unknown argument: $1 (usage: $0 [--only {answers,cot,both}])" >&2; exit 1 ;;
    esac
done
case "$ONLY" in
    answers) KINDS=(answers) ;;
    cot)     KINDS=(cot) ;;
    both)    KINDS=(cot answers) ;;
    *) echo "Invalid --only '$ONLY': expected answers, cot or both" >&2; exit 1 ;;
esac

for KIND in "${KINDS[@]}"; do
    P=$SW/improved-sw-mt-$KIND-Apertus-70B-Instruct-2509-rr
    if [ -e "$P-with-meta-filtered-v14.jsonl" ] || [ -e "$P-with-meta-bad-v14.jsonl" ]; then
        echo "Refusing to overwrite existing v14 $KIND filter output" >&2
        continue
    fi
    "$PYTHON" scripts/filter_translations.py \
        "$P-with-meta-v14.jsonl" \
        "$P-with-meta-filtered-v14.jsonl" \
        --bad "$P-with-meta-bad-v14.jsonl" \
        --field improved_mt_txt \
        --max_repeats 10 \
        --quadrigram_cutoff 10 \
        --token_quadrigram_cutoff 10
done
