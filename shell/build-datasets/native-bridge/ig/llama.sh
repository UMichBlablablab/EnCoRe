export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_native_bridge.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ig-native-reasoning-v10.jsonl \
#     --cot translation \
#     --answer answer \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10 \
#     --language ig \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --token_budget 1000000 \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/ig data/reasoning-test/ig

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10/train \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     figures/native-bridge/ig/llama-v10.png

python scripts/curate_native_bridge.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ig-native-reasoning-v13.jsonl \
    --cot translation \
    --answer answer \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13 \
    --language ig \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --token_budget 1000000 \
    --max_output_tokens 16000 \
    --exclude data/reasoning-eval/ig data/reasoning-test/ig

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ig/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    figures/native-bridge/ig/llama-v13.png