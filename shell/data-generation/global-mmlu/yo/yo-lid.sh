#!/bin/bash
#SBATCH --job-name=yo-lid
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00

#SBATCH --gres=gpu:A100:4
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

python scripts/lid.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-yo-verified.jsonl \
    --exclude data/reasoning-eval/yo data/reasoning-test/yo \
    --max_tokens 4096 \
    --model Qwen/Qwen3-Next-80B-A3B-Instruct \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/Global-MMLU-LID \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0 \
    --generator Qwen/Qwen3-Next-80B-A3B-Thinking \
    --task lid

python scripts/postprocess_lid.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/Global-MMLU-LID/lid-outputs.jsonl  \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl
