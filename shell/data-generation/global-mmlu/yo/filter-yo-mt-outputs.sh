# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-2026-02-16.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-all-deduped-filtered-v8.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-all-deduped-bad-v8.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all-deduped.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all-deduped-filtered-v8.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all-deduped-bad-v8.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-2026-02-16.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-all-deduped-filtered-v6.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-all-deduped-bad-v6.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all-deduped.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all-deduped-filtered-v6.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all-deduped-bad-v6.jsonl \
#     --field translation \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509/improved-yo-mt-answers-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509/improved-yo-mt-answers-with-meta-filtered-v9.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509/improved-yo-mt-answers-with-meta-bad-v9.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509/improved-yo-mt-cot-outputs-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509/improved-yo-mt-cot-outputs-with-meta-filtered-v9.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509/improved-yo-mt-cot-outputs-with-meta-bad-v9.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-with-meta-filtered-v11.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-with-meta-bad-v11.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

# python scripts/filter_translations.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-r-outputs-compiled-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-mt-answer-outputs-with-meta-filtered-v11.jsonl \
#     --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-mt-answer-outputs-with-meta-bad-v11.jsonl \
#     --field improved_mt_txt \
#     --max_repeats 10 \
#     --quadrigram_cutoff 10 \
#     --token_quadrigram_cutoff 10

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-rr-outputs-compiled-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-rr-outputs-compiled-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10

python scripts/filter_translations.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    --bad ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-bad-v13.jsonl \
    --field improved_mt_txt \
    --max_repeats 10 \
    --quadrigram_cutoff 10 \
    --token_quadrigram_cutoff 10