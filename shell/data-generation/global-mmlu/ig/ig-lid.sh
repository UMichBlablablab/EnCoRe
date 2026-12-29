#!/bin/bash
#SBATCH --job-name=ig-lid
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00

#SBATCH --gres=gpu:A100:4

python scripts/verify_answer_language.py \
  --input ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ig-verified.jsonl \
  --output ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ig/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ig-verified-langfiltered.jsonl \
  --threshold 0.3 \
  --language ibo_Latn
