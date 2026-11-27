export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/filter_csw.py \
#     --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
#     --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-verified.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v9 \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --token_budget 1000000 \
#     --language sw \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/sw data/reasoning-test/sw

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v9/train \
#      1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v9/train \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     figures/strategic-csw/sw/llama-v9.png

python scripts/filter_csw.py \
    --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
    --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-verified.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v12 \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --token_budget 1000000 \
    --language sw \
    --max_output_tokens 16000 \
    --exclude data/reasoning-eval/sw data/reasoning-test/sw

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v12/train \
     1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v12/train \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    figures/strategic-csw/sw/llama-v12.png