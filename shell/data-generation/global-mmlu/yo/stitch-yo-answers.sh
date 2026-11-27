# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-all-deduped-filtered-v8.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-all-deduped-filtered-stitched-v8.jsonl \
#     --f1 translation \
#     --f2 answer_box

# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-all-deduped-filtered-v6.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-all-deduped-filtered-stitched-v6.jsonl \
#     --f1 translation \
#     --f2 answer_box

# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509/improved-yo-mt-answers-with-meta-filtered-v9.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509/improved-yo-mt-answers-with-meta-filtered-stitched-v9.jsonl \
#     --f1 improved_mt_txt \
#     --f2 answer_box

# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-r-outputs-compiled-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-mt-answers-with-meta-filtered-stitched-v10.jsonl \
#     --f1 improved_mt_txt \
#     --f2 answer_box

# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-mt-answer-outputs-with-meta-filtered-v11.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-with-meta-filtered-stitched-v11.jsonl \
#     --f1 improved_mt_txt \
#     --f2 answer_box

python scripts/stitch_answers.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-rr-outputs-compiled-with-meta-filtered-stitched-v13.jsonl \
    --f1 improved_mt_txt \
    --f2 answer_box