#!/bin/bash
#SBATCH --job-name=eng-cot-to-zsm
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00

#SBATCH --gres=gpu:A100:1
export HF_HOME=${CSR_WORK}/reasoning-behavior/models/
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models/
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models/

export CUDA_HOME=/usr/local/cuda-12.6
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64
export TORCH_CUDA_ARCH_LIST="8.0"
export FLASHINFER_COMPUTE_CAPS=80

echo "Compiling CoT and answers into single file"
python scripts/compile_jsonl.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2ms-verified.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ms-answers.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-ms-verified-cot-with-answers.jsonl \
    --target translation \
    --new_name answer
