export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_en_bridge.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-stitched-v10.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10 \
#     --reasoning_language en \
#     --tgt_language sw \
#     --model Qwen/Qwen3-8B \
#     --token_budget 1000000 \
#     --exclude data/reasoning-eval/sw data/reasoning-test/sw \
#     --max_output_tokens 4096 \
#     --answer_field answer

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10/train \
#     figures/langbridge/sw/llama-v10.png

python scripts/curate_en_bridge.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr-with-meta-filtered-stitched-v13.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13 \
    --reasoning_language en \
    --tgt_language sw \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --exclude data/reasoning-eval/sw data/reasoning-test/sw \
    --max_output_tokens 16000 \
    --answer_field answer

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
    1

python scripts/visualize_tokens.py \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
    figures/langbridge/sw/llama-v13.png