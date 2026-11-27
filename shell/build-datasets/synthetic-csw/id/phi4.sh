export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/

# python scripts/curate_synthetic_csw.py \
#   --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-id-verified-cot-with-answers-v10.jsonl \
#   --p 0.5 \
#   --language id \
#   --model microsoft/Phi-4-reasoning \
#   --token_budget 1000000 \
#   --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/v10 \
#   --max_output_tokens 4096 \
#   --exclude data/reasoning-eval/id data/reasoning-test/id

# python scripts/show_dataset.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/v10/train \
#   1

# python scripts/visualize_tokens.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/v10/train \
#   figures/synthetic-csw/id/phi4-v10.png \
#   --model microsoft/Phi-4-reasoning

python scripts/curate_synthetic_csw.py \
  --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-id-verified-cot-with-answers-v13.jsonl \
  --p 0.5 \
  --language id \
  --model microsoft/Phi-4-reasoning \
  --token_budget 1000000 \
  --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/v13 \
  --max_output_tokens 4062 \
  --exclude data/reasoning-eval/id data/reasoning-test/id

python scripts/show_dataset.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/v13/train \
  1

python scripts/visualize_tokens.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/microsoft/Phi-4-reasoning/v13/train \
  figures/synthetic-csw/id/phi4-v13.png \
  --model microsoft/Phi-4-reasoning