# Gemma-4 Swahili variant of strategic-csw/sw/llama.sh (v14 data; see README, "Swahili strategic code-switching (Gemma-4)").
if [ -e "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14" ]; then echo "Refusing to overwrite existing ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14" >&2; exit 1; fi
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

python scripts/filter_csw.py \
    --lids ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Global-MMLU-LID/global-mmlu-lid.jsonl \
    --demonstrations ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/gmmlu-sw-verified.jsonl \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14 \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --token_budget 1000000 \
    --language sw \
    --max_output_tokens 16000 \
    --exclude data/reasoning-eval/sw data/reasoning-test/sw

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14/train \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    figures/strategic-csw/sw/llama-gemma-v14.png
