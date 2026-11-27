export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_native_bridge.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-hi-native-reasoning-v10.jsonl \
#     --cot translation \
#     --answer answer \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/v10 \
#     --language hi \
#     --model microsoft/Phi-4-reasoning \
#     --token_budget 1000000 \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/hi data/reasoning-test/hi

    
# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/v10/train \
#     --model microsoft/Phi-4-reasoning \
#     figures/native-bridge/hi/phi4-v10.png

python scripts/curate_native_bridge.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-hi-native-reasoning-v13.jsonl \
    --cot translation \
    --answer answer \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/v13 \
    --language hi \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --max_output_tokens 7357 \
    --exclude data/reasoning-eval/hi data/reasoning-test/hi

    
python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/microsoft/Phi-4-reasoning/v13/train \
    --model microsoft/Phi-4-reasoning \
    figures/native-bridge/hi/phi4-v13.png