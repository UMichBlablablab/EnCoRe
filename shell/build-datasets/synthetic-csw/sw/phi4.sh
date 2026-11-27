export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/

# python scripts/curate_synthetic_csw.py \
#   --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v10.jsonl \
#   --p 0.5 \
#   --language sw \
#   --model microsoft/Phi-4-reasoning \
#   --token_budget 1000000 \
#   --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/v10 \
#   --max_output_tokens 4096 \
#   --exclude data/reasoning-eval/sw data/reasoning-test/sw

# python scripts/show_dataset.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/v10/train \
#     1

# python scripts/visualize_tokens.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/v10/train \
#   figures/synthetic-csw/sw/phi4-v10.png \
#   --model microsoft/Phi-4-reasoning

python scripts/curate_synthetic_csw.py \
  --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-sw-native-reasoning-v13.jsonl \
  --p 0.5 \
  --language sw \
  --model microsoft/Phi-4-reasoning \
  --token_budget 1000000 \
  --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/v13 \
  --max_output_tokens 4832 \
  --exclude data/reasoning-eval/sw data/reasoning-test/sw

python scripts/show_dataset.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/v13/train \
  1

python scripts/visualize_tokens.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/microsoft/Phi-4-reasoning/v13/train \
  figures/synthetic-csw/sw/phi4-v13.png \
  --model microsoft/Phi-4-reasoning