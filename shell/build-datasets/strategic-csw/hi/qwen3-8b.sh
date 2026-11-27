export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/filter_csw.py \
#     --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
#     --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-hi-verified.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B \
#     --model Qwen/Qwen3-8B \
#     --token_budget 1000000 \
#     --language hi \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/hi data/reasoning-test/hi

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/train \
#     3

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/train \
#     --model Qwen/Qwen3-8B \
#     figures/strategic-csw/hi/qwen3-8b.png

python scripts/filter_csw.py \
    --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
    --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-hi-verified.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/v13 \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --language hi \
    --max_output_tokens 5598 \
    --exclude data/reasoning-eval/hi data/reasoning-test/hi

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/v12/train \
    3

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/Qwen/Qwen3-8B/v12/train \
    --model Qwen/Qwen3-8B \
    figures/strategic-csw/hi/qwen3-8b-v12.png