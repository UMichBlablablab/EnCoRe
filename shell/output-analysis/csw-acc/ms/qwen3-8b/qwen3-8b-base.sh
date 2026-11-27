#!/bin/bash
#SBATCH --job-name=qwen3-8b          # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:2

export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models
export VLLM_CACHE_ROOT=${CSR_WORK}/reasoning-behavior/models

echo "Counting CSW frequency in base model outputs"
python scripts/count_csw.py \
  ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/output-lids.jsonl \
  ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-sample-ids.jsonl

python scripts/gather_csw.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-sample-ids.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/base-ms-Qwen3-8B.jsonl \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-output-demos.jsonl

python scripts/lid.py \
    ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-output-demos.jsonl \
    --model Qwen/Qwen3-Next-80B-A3B-Instruct \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/Qwen/Qwen3-8B/csw-acc \
    --language ms \
    --task accuracy \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0