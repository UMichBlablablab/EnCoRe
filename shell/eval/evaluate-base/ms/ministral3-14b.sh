#!/bin/bash
#SBATCH --job-name=ministral3-14b         # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2
export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models
export VLLM_CACHE_ROOT=${CSR_WORK}/reasoning-behavior/models
start_time=$(date +%s)

python scripts/evaluate_reasoning.py \
     --model_path mistralai/Ministral-3-14B-Reasoning-2512 \
     --data_path ${CSR_ROOT}/data/reasoning-eval/ms \
     --temperature 0.7 \
     --top_p 0.95 \
     --top_k -1 \
     --max_new_tokens 16000 \
     --output_dir ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/mistralai/Ministral-3-14B-Reasoning-2512 \
     --vllm

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))