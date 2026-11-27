#!/bin/bash
#SBATCH --job-name=qwen3-8b          # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:4
export CUDA_HOME=/usr/local/cuda-12.6
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64
export TORCH_CUDA_ARCH_LIST="8.0"
export FLASHINFER_COMPUTE_CAPS=80

export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models
export VLLM_CACHE_ROOT=${CSR_WORK}/reasoning-behavior/models

# echo "Counting CSW frequency in outputs from model fine-tuned to translate reasoning prompts into English"
# python scripts/count_csw.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/output-lids.jsonl \
#   ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/csw-outputs.jsonl

# python scripts/gather_csw.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/csw-outputs.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/Qwen/Qwen3-8B/synthetic-csw-ms-Qwen3-8B.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/csw-acc/csw-output-demos.jsonl

python scripts/lid.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/csw-acc/csw-output-demos.jsonl \
    --model Qwen/Qwen3-Next-80B-A3B-Instruct \
    --generator Qwen/Qwen3-8B \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/csw-acc \
    --language ms \
    --task accuracy \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0