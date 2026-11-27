# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ig-answers.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ig-answers-filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ig-answers-bad-translations.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2ig-verified-all.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2ig-verified-all-filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2ig-verified-all-bad-translations.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v12.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-bad-v12.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-filtered-v12.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-bad-v12.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10