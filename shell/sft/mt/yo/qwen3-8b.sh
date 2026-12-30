#!/bin/bash
#SBATCH --job-name=qwen3-8b
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=96:00:00

#SBATCH --gres=gpu:A6000:2
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

start_time=$(date +%s)

llamafactory-cli train ${CSR_ROOT}/yaml/mt/yo/qwen3-8b.yaml

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"
