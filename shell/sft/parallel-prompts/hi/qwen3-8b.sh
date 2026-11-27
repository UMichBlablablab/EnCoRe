#!/bin/bash
#SBATCH --job-name=qwen3-8b          # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2

export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models

start_time=$(date +%s)

# Place CLI options before positional YAML to avoid HfArgumentParser unknown-keys errors
llamafactory-cli train ${CSR_ROOT}/yaml/parallel-prompts/hi/qwen3-8b.yaml
    
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"