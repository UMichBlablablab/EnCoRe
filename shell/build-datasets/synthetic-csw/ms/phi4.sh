export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/

# python scripts/curate_synthetic_csw.py \
#   --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms-native-demos-v10.jsonl \
#   --p 0.5 \
#   --language ms \
#   --model microsoft/Phi-4-reasoning \
#   --token_budget 1000000 \
#   --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/v10 \
#   --max_output_tokens 4096 \
#   --exclude data/reasoning-eval/ms data/reasoning-test/ms

# python scripts/show_dataset.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/v10/train \
#   1

# python scripts/visualize_tokens.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/v10/train \
#   --model microsoft/Phi-4-reasoning \
#   figures/synthetic-csw/ms/microsoft-phi4-v10.png

python scripts/curate_synthetic_csw.py \
  --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms-native-demos-v13.jsonl \
  --p 0.5 \
  --language ms \
  --model microsoft/Phi-4-reasoning \
  --token_budget 1000000 \
  --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/v13 \
  --max_output_tokens 4983 \
  --exclude data/reasoning-eval/ms data/reasoning-test/ms

python scripts/show_dataset.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/v13/train \
  1

python scripts/visualize_tokens.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/v13/train \
  --model microsoft/Phi-4-reasoning \
  figures/synthetic-csw/ms/microsoft-phi4-v13.png