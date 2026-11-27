export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/filter_csw.py \
#     --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid-v3.jsonl \
#     --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms-verified.jsonl \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/microsoft/Phi-4-reasoning/v6 \
#     --model microsoft/Phi-4-reasoning \
#     --token_budget 1000000 \
#     --language ms \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/ms data/reasoning-test/ms

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/microsoft/Phi-4-reasoning/v6/train \
#     3

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/microsoft/Phi-4-reasoning/v6/train \
#     --model microsoft/Phi-4-reasoning \
#     figures/strategic-csw/ms/phi4.png

python scripts/filter_csw.py \
    --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid-v3.jsonl \
    --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms-verified.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/microsoft/Phi-4-reasoning/ms/v12 \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --language ms \
    --max_output_tokens 4983 \
    --exclude data/reasoning-eval/ms data/reasoning-test/ms

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/microsoft/Phi-4-reasoning/ms/v12/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/microsoft/Phi-4-reasoning/ms/v12/train \
    --model microsoft/Phi-4-reasoning \
    figures/strategic-csw/ms/phi4-v12.png