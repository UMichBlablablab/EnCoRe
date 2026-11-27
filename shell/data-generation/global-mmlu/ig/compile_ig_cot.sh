# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2ig-verified-all-filtered.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ig-answers-filtered-stitched.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ig-native-reasoning.jsonl \
#     --target answer \
#     --new_name answer

# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-stitched.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ig-native-reasoning-v10.jsonl \
#     --f2_target answer \
#     --f2_new_name answer \
#     --f1_target improved_mt_txt \
#     --f1_new_name translation

# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v12.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-filtered-stitched-v12.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ig-native-reasoning-v12.jsonl \
#     --f2_target answer \
#     --f2_new_name answer \
#     --f1_target improved_mt_txt \
#     --f1_new_name translation

python scripts/compile_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-cot-Apertus-70B-Instruct-2509-rr-with-meta-filtered-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-ig-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-answers-with-meta-filtered-stitched-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ig-native-reasoning-v13.jsonl \
    --f2_target answer \
    --f2_new_name answer \
    --f1_target improved_mt_txt \
    --f1_new_name translation