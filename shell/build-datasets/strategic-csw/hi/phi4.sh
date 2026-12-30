export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/filter_csw.py \
    --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
    --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-hi-verified.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/v12 \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --language hi \
    --max_output_tokens 7357 \
    --exclude data/reasoning-eval/hi data/reasoning-test/hi

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/v12/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/hi/microsoft/Phi-4-reasoning/v12/train \
    --model microsoft/Phi-4-reasoning \
    figures/strategic-csw/hi/phi4-v12.png
