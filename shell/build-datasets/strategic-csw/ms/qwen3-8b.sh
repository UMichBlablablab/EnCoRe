export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/filter_csw.py \
#     --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid-v3.jsonl \
#     --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms-verified.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/Qwen/Qwen3-8B/v6 \
#     --model Qwen/Qwen3-8B \
#     --token_budget 1000000 \
#     --language ms \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/ms data/reasoning-test/ms

# python scripts/show_dataset.py \
# ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/Qwen/Qwen3-8B/v6/train 3

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/Qwen/Qwen3-8B/v6/train \
#     --model Qwen/Qwen3-8B \
#     figures/strategic-csw/ms/qwen3-8b-v6.png

python scripts/filter_csw.py \
    --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid-v3.jsonl \
    --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms-verified.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/Qwen/Qwen3-8B/ms/v12 \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --language ms \
    --max_output_tokens 5220 \
    --exclude data/reasoning-eval/ms data/reasoning-test/ms

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/Qwen/Qwen3-8B/ms/v12/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/Qwen/Qwen3-8B/ms/v12/train \
    --model Qwen/Qwen3-8B \
    figures/strategic-csw/ms/qwen3-8b-v12.png