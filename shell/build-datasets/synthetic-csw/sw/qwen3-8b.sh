export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/

# python scripts/curate_synthetic_csw.py \
#   --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v10.jsonl \
#   --p 0.5 \
#   --language sw \
#   --model Qwen/Qwen3-8B \
#   --token_budget 1000000 \
#   --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/v10 \
#   --max_output_tokens 4096 \
#   --exclude data/reasoning-eval/sw data/reasoning-test/sw

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/v10/train \
#     1

# python scripts/visualize_tokens.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/v10/train \
#     --model Qwen/Qwen3-8B \
#     figures/synthetic-csw/sw/qwen3-8b-v10.png

python scripts/curate_synthetic_csw.py \
  --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v13.jsonl \
  --p 0.5 \
  --language sw \
  --model Qwen/Qwen3-8B \
  --token_budget 1000000 \
  --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/v13 \
  --max_output_tokens 15999 \
  --exclude data/reasoning-eval/sw data/reasoning-test/sw

python scripts/show_dataset.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/v13/train \
    1

python scripts/visualize_tokens.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/v13/train \
    --model Qwen/Qwen3-8B \
    figures/synthetic-csw/sw/qwen3-8b-v13.png