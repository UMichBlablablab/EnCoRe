export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/build_language_parallel_prompts.py \
    --language sw \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --token_budget 1000000 \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v9 \
    --exclude data/reasoning-eval/sw data/reasoning-test/sw \
    --max_out_tokens 4096

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v9/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/sw/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v9/train \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    figures/parallel-prompts/sw/llama-v9.png
