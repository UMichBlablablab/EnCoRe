# Gemma-4 Swahili variant of native-bridge/sw/llama.sh (v14 data; see README, "Swahili MT post-processing").
if [ -e "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14" ]; then echo "Refusing to overwrite existing ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14" >&2; exit 1; fi
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

    

python scripts/curate_native_bridge.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/gmmlu-sw-native-reasoning-v14.jsonl \
    --cot translation \
    --answer answer \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14 \
    --language sw \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --token_budget 1000000 \
    --max_output_tokens 16000 \
    --exclude data/reasoning-eval/sw data/reasoning-test/sw 
    
python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v14/train \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    figures/native-bridge/sw/llama-gemma-v14.png
