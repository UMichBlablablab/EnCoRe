export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/filter_csw.py \
    --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl \
    --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ig-verified-langfiltered.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/v12 \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --language ig \
    --max_output_tokens 12080 \
    --exclude data/reasoning-eval/ig data/reasoning-test/ig

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/v12/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/microsoft/Phi-4-reasoning/v12/train \
    --model microsoft/Phi-4-reasoning \
    figures/strategic-csw/ig/phi4-v12.png
