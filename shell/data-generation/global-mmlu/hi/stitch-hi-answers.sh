# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16-filtered.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16-filtered-stitched.jsonl

# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16-filtered-v6.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16-filtered-stitched-v6.jsonl \
#     --f1 translation \
#     --f2 answer_box

# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-v10.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-v10-stitched.jsonl \
#     --f1 improved_mt_txt \
#     --f2 answer_box
    
# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-hi-mt-answers-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-hi-mt-answers-with-meta-v10-stitched.jsonl \
#     --f1 improved_mt_txt \
#     --f2 answer_box

# python scripts/stitch_answers.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-hi-mt-answers-with-meta-filtered-v12.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-hi-mt-answers-with-meta-filtered-stitched-v12.jsonl \
#     --f1 improved_mt_txt \
#     --f2 answer_box

python scripts/stitch_answers.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-hi-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-mt-rr-outputs-compiled-with-meta-filtered-stitched-v13.jsonl \
    --f1 improved_mt_txt \
    --f2 answer_box