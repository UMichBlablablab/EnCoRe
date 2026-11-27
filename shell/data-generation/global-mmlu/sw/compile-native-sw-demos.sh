# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/sw-cot-filtered-v8.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-sw-answers-filtered-stitched-v8.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v8.jsonl \
#     --f2_target answer \
#     --f2_new_name answer

# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509/improved-sw-mt-cot-filtered-v9.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509/improved-sw-mt-answers-filtered-stitched-v9.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v9.jsonl \
#     --f2_target answer \
#     --f2_new_name answer \
#     --f1_target improved_mt_txt \
#     --f1_new_name translation

# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-stitched-v10.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v10.jsonl \
#     --f2_target answer \
#     --f2_new_name answer \
#     --f1_target improved_mt_txt \
#     --f1_new_name translation

# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v12.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-stitched-v12.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v12.jsonl \
#     --f2_target answer \
#     --f2_new_name answer \
#     --f1_target improved_mt_txt \
#     --f1_new_name translation

python scripts/compile_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-stitched-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v13.jsonl \
    --f2_target answer \
    --f2_new_name answer \
    --f1_target improved_mt_txt \
    --f1_new_name translation