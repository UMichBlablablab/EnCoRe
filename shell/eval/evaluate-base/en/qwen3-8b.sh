#!/bin/bash
#SBATCH --job-name=qwen3-8b         # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:1

start_time=$(date +%s)

# python scripts/evaluate_reasoning.py \
#      --model_path Qwen/Qwen3-8B \
#      --data_path ${CSR_ROOT}/data/reasoning-eval/en \
#      --temperature 0.6 --top_p 0.95 --top_k 20 --max_tokens 16000 \
#      --output_dir ${CSR_WORK}/reasoning-behavior/baseline_eval/en/Qwen/Qwen3-8B

python scripts/evaluate_reasoning.py \
     --model_path Qwen/Qwen3-8B \
     --data_path data/reasoning-test/en \
     --temperature 0.6 \
     --top_p 0.95 \
     --top_k 20 \
     --max_new_tokens 16000 \
     --output_dir ${CSR_WORK}/reasoning-behavior/baseline_eval/en/Qwen/Qwen3-8B/test \
     --vllm \
     --dataset globalmmlu


end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))