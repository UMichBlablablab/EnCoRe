export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/filter_csw.py \
#     --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
#     --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-verified.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/v10 \
#     --model Qwen/Qwen3-8B \
#     --token_budget 1000000 \
#     --language sw \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/sw data/reasoning-test/sw

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/v10/train \
#      1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/v10/train \
#     --model Qwen/Qwen3-8B \
#     figures/strategic-csw/sw/qwen3-8b-v10.png

python scripts/filter_csw.py \
    --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
    --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-verified.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/v12 \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --language sw \
    --max_output_tokens 16000 \
    --exclude data/reasoning-eval/sw data/reasoning-test/sw

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/v12/train \
     1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/Qwen/Qwen3-8B/v12/train \
    --model Qwen/Qwen3-8B \
    figures/strategic-csw/sw/qwen3-8b-v12.png