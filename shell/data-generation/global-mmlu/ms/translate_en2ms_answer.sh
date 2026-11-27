#!/bin/bash
#SBATCH --job-name=eng-answer-to-zsm      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A6000:1
export HF_HOME=${CSR_WORK}/reasoning-behavior/models/
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models/
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models/


# export CUDA_HOME=/usr/local/cuda-12.6
# export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64
# export TORCH_CUDA_ARCH_LIST="8.0"
# export FLASHINFER_COMPUTE_CAPS=80

python scripts/translate_reasoning_answers.py \
  --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified.jsonl \
  --src_language eng \
  --tgt_language zsm_Latn \
  --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ms-answers.jsonl \
    --translator "facebook/nllb-200-3.3B"