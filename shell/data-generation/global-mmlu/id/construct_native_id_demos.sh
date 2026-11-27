echo "Compiling CoT and answers into single file"
# "translation" field will contain the translation of the CoT
# python scripts/compile_jsonl.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2id-verified-filtered.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-id-answers-filtered-stitched.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-id-verified-cot-with-answers.jsonl \
#     --target answer \
#     --new_name answer

python scripts/compile_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-cot-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-filtered-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-id-mt-answers-Apertus-70B-Instruct-2509-rr/improved-mt-rr-outputs-compiled-with-meta-filtered-stitched-v13.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-id-verified-cot-with-answers-v13.jsonl \
    --f2_target answer \
    --f2_new_name answer \
    --f1_target improved_mt_txt \
    --f1_target translation