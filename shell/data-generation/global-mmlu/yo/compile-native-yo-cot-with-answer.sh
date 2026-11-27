# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all-deduped-filtered-v6.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-all-deduped-filtered-stitched-v6.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-yo-native-reasoning-v6.jsonl \
#     --f2_target answer \
#     --f2_new_name answer

# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509/improved-yo-mt-cot-outputs-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509/improved-yo-mt-answers-with-meta-filtered-stitched-v9.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-yo-native-reasoning-v9.jsonl \
#     --f2_target answer \
#     --f2_new_name answer \
#     --f1_target improved_mt_txt \
#     --f1_new_name translation

# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-mt-answers-with-meta-filtered-stitched-v10.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-yo-native-reasoning-v10.jsonl \
#     --f2_target answer \
#     --f2_new_name answer \
#     --f1_target improved_mt_txt \
#     --f1_new_name translation

# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-with-meta-filtered-v11.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-with-meta-filtered-stitched-v11.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-yo-native-reasoning-v12.jsonl \
#     --f2_target answer \
#     --f2_new_name answer \
#     --f1_target improved_mt_txt \
#     --f1_new_name translation

python scripts/compile_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509-rr-2026-03-04/improved-yo-rr-outputs-compiled-with-meta-filtered-stitched-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-yo-native-reasoning-v13.jsonl \
    --f2_target answer \
    --f2_new_name answer \
    --f1_target improved_mt_txt \
    --f1_new_name translation