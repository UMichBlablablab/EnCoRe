# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-hi-answers-corrected.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-hi-answers-corrected-filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-hi-answers-bad-translations.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --language hi

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2hi-verified.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2hi-verified-filtered.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2hi-verified-bad-translations.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --language hi

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-hi-mt-answers-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-hi-mt-answers-with-meta-filtered-v12.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-hi-mt-answers-with-meta-bad-v12.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10 

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-rr-hi-mt-cot-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-rr-hi-mt-cot-with-meta-filtered-v12.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-rr-hi-mt-cot-with-meta-bad-v12.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10 

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10 

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10 