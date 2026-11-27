# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-stitched.jsonl \
#     --f1 improved_mt_txt \
#     --f2 answer_box

# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-filtered-v12.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-filtered-stitched-v12.jsonl \
#     --f1 improved_mt_txt \
#     --f2 answer_box

python scripts/stitch_answers.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-filtered-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-filtered-stitched-v13.jsonl \
    --f1 improved_mt_txt \
    --f2 answer_box