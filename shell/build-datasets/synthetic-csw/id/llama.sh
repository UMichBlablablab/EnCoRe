export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/

# python scripts/curate_synthetic_csw.py \
#   --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-id-verified-cot-with-answers-v10.jsonl \
#   --p 0.5 \
#   --language id \
#   --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#   --token_budget 1000000 \
#   --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10 \
#   --max_output_tokens 4096 \
#   --exclude data/reasoning-eval/id data/reasoning-test/id

# python scripts/show_dataset.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10/train \
#   1

# python scripts/visualize_tokens.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v10/train \
#   figures/synthetic-csw/id/llama-v10.png \
#   --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B

python scripts/curate_synthetic_csw.py \
  --input ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-id-verified-cot-with-answers-v13.jsonl \
  --p 0.5 \
  --language id \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --token_budget 1000000 \
  --data_output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13 \
  --max_output_tokens 4559 \
  --exclude data/reasoning-eval/id data/reasoning-test/id

python scripts/show_dataset.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
  1

python scripts/visualize_tokens.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/v13/train \
  figures/synthetic-csw/id/llama-v13.png \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B