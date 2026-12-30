#!/bin/bash
#SBATCH --job-name=qwen3-8b
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00

#SBATCH --gres=gpu:A100:4

python scripts/analyze_outputs.py \
    --acc_ratings ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/Qwen/Qwen3-8B/csw-acc \
    --language ms
