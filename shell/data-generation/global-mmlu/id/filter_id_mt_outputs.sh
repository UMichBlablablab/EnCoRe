# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-id-answers.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-id-answers-filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-id-answers-bad-translations.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2id-verified-all-deduped.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2id-verified-all-deduped-filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2id-verified-bad-translations.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10