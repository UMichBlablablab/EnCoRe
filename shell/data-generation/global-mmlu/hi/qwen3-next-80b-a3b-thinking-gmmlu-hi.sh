#!/bin/bash
#SBATCH --job-name=gmmlu-hi        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time
#SBATCH --mem-per-gpu=80G
#SBATCH --gres=gpu:A100:4
export CUDA_HOME=/usr/local/cuda-12.6
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64
export TORCH_CUDA_ARCH_LIST="8.0"
export FLASHINFER_COMPUTE_CAPS=80

export VLLM_CACHE_ROOT=${CSR_WORK}/reasoning-behavior/models/
export HF_HOME=${CSR_WORK}/reasoning-behavior/models/
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models/
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models/

start_time=$(date +%s)

python scripts/prompt_global_mmlu.py \
        --language "hi" \
        --output_dir "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/GlobalMMLU" \
        --model_dir "Qwen/Qwen3-Next-80B-A3B-Thinking" \
        --temp 0.6 \
        --top_p 0.95 \
        --max_toks 16000 \
        --top_k 20 \
        --exclude "data/reasoning-eval/hi" "data/reasoning-test/hi"

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"