#!/bin/bash
#SBATCH --job-name=gmmlu        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time
#SBATCH --mem-per-gpu=80G
#SBATCH --gres=gpu:A100:4
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}


export CUDA_HOME=/usr/local/cuda-12.6
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64
export TORCH_CUDA_ARCH_LIST="8.0"
export FLASHINFER_COMPUTE_CAPS=80

start_time=$(date +%s)

python scripts/prompt_global_mmlu.py \
        --language "yo" \
        --output_dir "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/GlobalMMLU" \
        --model_dir "Qwen/Qwen3-Next-80B-A3B-Thinking" \
        --temp 0.6 \
        --top_p 0.95 \
        --max_toks 16000 \
        --top_k 20 \
        --exclude "${CSR_ROOT}/data/reasoning-eval/yo" \
                    "${CSR_ROOT}/data/reasoning-test/yo"

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"