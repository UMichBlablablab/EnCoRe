# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/am-cot-deduped-filtered-v6.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-am-answers-from-split-2026-02-16-filtered-stitched-v6.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-am-native-reasoning-v6.jsonl \
#     --f2_target answer \
#     --f2_new_name answer

python scripts/compile_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-cot-Apertus-70B-Instruct-2509-rr/improved-am-mt-cot-with-meta-filtered-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-am-mt-answers-Apertus-70B-Instruct-2509-rr/improved-am-mt-answers-with-meta-filtered-stitched-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-am-native-reasoning-v13.jsonl \
    --f2_target answer \
    --f2_new_name answer \
    --f1_target improved_mt_txt \
    --f1_new_name translation
