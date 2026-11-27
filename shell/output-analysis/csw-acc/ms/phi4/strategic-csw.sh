#!/bin/bash
#SBATCH --job-name=phi4          # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:4

start_time=$(date +%s)

export CUDA_HOME=/usr/local/cuda-12.6
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64
export TORCH_CUDA_ARCH_LIST="8.0"
export FLASHINFER_COMPUTE_CAPS=80

export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models
export VLLM_CACHE_ROOT=${CSR_WORK}/reasoning-behavior/models

# python scripts/gather_csw.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/csw-samples.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/strategic-csw-ms-microsoft-Phi-4-reasoning.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/csw-outputs.jsonl
    
# python scripts/lid.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/csw-outputs.jsonl \
#     --model Qwen/Qwen3-Next-80B-A3B-Instruct \
#     --generator microsoft/Phi-4-reasoning \
#     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/csw-acc \
#     --language ms \
#     --task accuracy \
#     --max_tokens 4096 \
#     --temperature 0.7 \
#     --top_p 0.8 \
#     --top_k 20 \
#     --min_p 0 \
#     --lids English Malay
    
python scripts/analyze_outputs.py \
  --acc_ratings ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ms/microsoft/Phi-4-reasoning/csw-acc \
  --language ms

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"