export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/filter_csw.py \
#     --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
#     --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-am-verified.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/v6 \
#     --model Qwen/Qwen3-8B \
#     --token_budget 1000000 \
#     --language am \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/am data/reasoning-test/am

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/v6/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/v6/train \
#     --model Qwen/Qwen3-8B \
#     figures/strategic-csw/am/qwen3-8b-v6.png

python scripts/filter_csw.py \
    --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
    --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/am/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-am-verified.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/v12 \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --language am \
    --max_output_tokens 16000 \
    --exclude data/reasoning-eval/am data/reasoning-test/am

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/v12/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/am/Qwen/Qwen3-8B/v12/train \
    --model Qwen/Qwen3-8B \
    figures/strategic-csw/am/qwen3-8b-v12.png