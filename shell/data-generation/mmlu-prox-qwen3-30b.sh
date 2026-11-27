#!/bin/bash
#SBATCH --job-name=en-mmlu        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:2
export CUDA_HOME=/usr/local/cuda-12.6
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64
export TORCH_CUDA_ARCH_LIST="8.0"
export FLASHINFER_COMPUTE_CAPS=80

start_time=$(date +%s)

python scripts/evaluate_mmlu_prox_lite.py \
    --model Qwen/Qwen3-30B-A3B-Thinking-2507 \
    --outdir data/mmlu_prox_lite/Qwen-3.0-30B-A3B-Thinking-2507 \
    --temperature 0.6 \
    --top_p 0.95 \
    --languages en \
    --top_k 20 \
    --max_tokens 16000 \
    --full

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"