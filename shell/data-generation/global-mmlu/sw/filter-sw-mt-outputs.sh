# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/sw-cot.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/sw-cot-filtered-v8.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/sw-cot-filtered-v8-bad.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-sw-answers.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-sw-answers-filtered-v8.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-sw-answers-filtered-v8-bad.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509/improved-sw-mt-answers-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509/improved-sw-mt-answers-filtered-v9.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509/improved-sw-mt-answers-v9-bad.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509/improved-sw-mt-cot-outputs-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509/improved-sw-mt-cot-filtered-v9.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509/improved-sw-mt-cot-v9-bad.jsonl \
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

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10