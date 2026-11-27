# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16-filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16-bad-translations.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped-filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped-bad-translations.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16-filtered-v6.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16-bad-translations-v6.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped-filtered-v6.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped-bad-translations-v6.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509/improved-am-mt-answers-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-with-meta-filtered-v9.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-with-meta-filtered-v9-bad-translations.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509/improved-am-mt-cot-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509/improved-am-mt-cot-with-meta-filtered-v9.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509/improved-am-mt-cot-with-meta-filtered-v9-bad.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta-filtered-v11.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta-filtered-v11-bad.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-v11.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-v11-bad.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta-filtered-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10

# $ wc -l ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta-filtered-v13.jsonl \
# > 
# 2842 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta-filtered-v13.jsonl

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10

# $ wc -l ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-v13.jsonl \
# > 
# 1588 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-v13.jsonl