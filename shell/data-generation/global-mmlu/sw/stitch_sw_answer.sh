# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-sw-answers-filtered-v8.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-sw-answers-filtered-stitched-v8.jsonl \
#     --f1 translation \
#     --f2 answer_box

python scripts/stitch_answers.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-stitched-v13.jsonl \
    --f1 "improved_mt_txt" \
    --f2 answer_box
