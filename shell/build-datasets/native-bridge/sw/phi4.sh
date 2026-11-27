export HF_DATASETS_CACHE=${HF_HOME}
export HF_HOME=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

# python scripts/curate_native_bridge.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v10.jsonl \
#     --cot translation \
#     --answer answer \
#     --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/v10 \
#     --language sw \
#     --model microsoft/Phi-4-reasoning \
#     --token_budget 1000000 \
#     --max_output_tokens 4096 \
#     --exclude data/reasoning-eval/sw data/reasoning-test/sw 
    
# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/v10/train \
#     --model microsoft/Phi-4-reasoning \
#     figures/native-bridge/sw/phi4-v10.png

python scripts/curate_native_bridge.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v13.jsonl \
    --cot translation \
    --answer answer \
    --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/v13 \
    --language sw \
    --model microsoft/Phi-4-reasoning \
    --token_budget 1000000 \
    --max_output_tokens 4832 \
    --exclude data/reasoning-eval/sw data/reasoning-test/sw 
    
python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/v13/train \
    --model microsoft/Phi-4-reasoning \
    figures/native-bridge/sw/phi4-v13.png