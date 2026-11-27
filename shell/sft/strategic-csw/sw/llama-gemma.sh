#!/bin/bash
#SBATCH --job-name=llama          # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=10:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2

export DISABLE_VERSION_CHECK=1
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

if [ -e "${CSR_WORK2}/DeepSeek-R1-Distill-Llama-8B/strategic-csw-sw-llama-gemma-v14" ]; then echo "Refusing to overwrite existing ${CSR_WORK2}/DeepSeek-R1-Distill-Llama-8B/strategic-csw-sw-llama-gemma-v14" >&2; exit 1; fi

start_time=$(date +%s)

# Place CLI options before positional YAML to avoid HfArgumentParser unknown-keys errors
llamafactory-cli train ${CSR_ROOT}/yaml/strategic-csw/sw/llama-gemma.yaml
    
end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"
