export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_native_bridge.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-yo-native-reasoning-v10.jsonl \
#     --cot translation \
#     --answer answer \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10 \
#     --language yo \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --token_budget 1000000 \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/yo data/reasoning-test/yo 
    
# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10/train \
#     --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     figures/native-bridge/yo/llama-v10.png

python scripts/curate_native_bridge.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-yo-native-reasoning-v13.jsonl \
    --cot translation \
    --answer answer \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13 \
    --language yo \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --token_budget 1000000 \
    --max_output_tokens 7050 \
    --exclude data/reasoning-eval/yo data/reasoning-test/yo 
    
python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    figures/native-bridge/yo/llama-v13.png