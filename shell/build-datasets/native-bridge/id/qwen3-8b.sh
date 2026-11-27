export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_native_bridge.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-id-verified-cot-with-answers-v10.jsonl \
#     --cot translation \
#     --answer answer \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/v10 \
#     --language id \
#     --model Qwen/Qwen3-8B \
#     --token_budget 1000000 \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/id data/reasoning-test/id
    
# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/v10/train \
#     --model Qwen/Qwen3-8B \
#     figures/native-bridge/id/qwen3-8b-v10.png

python scripts/curate_native_bridge.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-id-verified-cot-with-answers-v13.jsonl \
    --cot translation \
    --answer answer \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/v13 \
    --language id \
    --model Qwen/Qwen3-8B \
    --token_budget 1000000 \
    --max_output_tokens 5389 \
    --exclude data/reasoning-eval/id data/reasoning-test/id
    
python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-8B/v13/train \
    --model Qwen/Qwen3-8B \
    figures/native-bridge/id/qwen3-8b-v13.png