#!/bin/bash
#SBATCH --job-name=phi4-lid        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:4

start_time=$(date +%s)

export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64
export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models
export VLLM_CACHE_ROOT=${CSR_WORK}/reasoning-behavior/models

python scripts/lid.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/synthetic-csw-ms-Phi-4-reasoning.jsonl \
    --model meta-llama/Llama-3.3-70B-Instruct \
    --generator microsoft/Phi-4-reasoning \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/lids/meta-llama/Llama-3.3-70B-Instruct \
    --max_tokens 4096 \
    --temperature 0.6 \
    --top_p 0.9 \
    --language ms \
    --lids ms en \
    --task lid \
    --top_k -1 \
    --min_p 0

python scripts/postprocess_lid.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/lids/meta-llama/Llama-3.3-70B-Instruct \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/lids/meta-llama/Llama-3.3-70B-Instruct.jsonl \
  --language ms

python scripts/count_csw.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/lids/meta-llama/Llama-3.3-70B-Instruct.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/ms/microsoft/Phi-4-reasoning/lids/meta-llama/Llama-3.3-70B-Instruct/csw-samples.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"