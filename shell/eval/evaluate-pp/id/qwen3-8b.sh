#!/bin/bash
#SBATCH --job-name=qwen3-8b         # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time
#SBATCH --gres=gpu:A6000:2
export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models
export VLLM_CACHE_ROOT=${CSR_WORK}/reasoning-behavior/models

start_time=$(date +%s)

# python scripts/evaluate_reasoning.py \
#      --model_path Qwen/Qwen3-8B \
#      --lora_path ${CSR_WORK}/reasoning-behavior/models/Qwen/Qwen3-8B/pp-id-qwen3-8b \
#      --data_path ${CSR_ROOT}/data/reasoning-eval/id \
#      --temperature 0.6 \
#      --top_p 0.95 \
#      --top_k 20 \
#      --min_p 0 \
#      --max_new_tokens 16000 \
#      --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/reasoning-eval \
#      --vllm

python scripts/evaluate_reasoning.py \
     --model_path Qwen/Qwen3-8B \
     --lora_path ${CSR_WORK}/reasoning-behavior/models/Qwen/Qwen3-8B/pp-id-qwen3-8b \
     --data_path data/reasoning-test/id \
     --temperature 0.6 \
     --top_p 0.95 \
     --top_k 20 \
     --min_p 0 \
     --max_new_tokens 16000 \
     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/Qwen/Qwen3-8B/reasoning-test/v13 \
     --vllm \
     --dataset globalmmlu

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))