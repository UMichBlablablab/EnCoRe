#!/bin/bash
#SBATCH --job-name=phi4         # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2
export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models
export VLLM_CACHE_ROOT=${CSR_WORK}/reasoning-behavior/models

start_time=$(date +%s)

# python scripts/evaluate_reasoning.py \
#      --model_path microsoft/Phi-4-reasoning \
#      --data_path ${CSR_ROOT}/data/reasoning-eval/ms \
#      --lora_path ${CSR_WORK}/reasoning-behavior/models/microsoft/Phi-4-reasoning/mt-ms-phi \
#      --temperature 0.8 \
#      --top_p 0.95 \
#      --top_k 50 \
#      --max_new_tokens 16000 \
#      --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/reasoning-eval \
#      --vllm

python scripts/evaluate_reasoning.py \
     --model_path microsoft/Phi-4-reasoning \
     --data_path data/reasoning-test/ms \
     --lora_path ${CSR_WORK}/reasoning-behavior/models/microsoft/Phi-4-reasoning/mt-ms-phi \
     --temperature 0.8 \
     --top_p 0.95 \
     --top_k 50 \
     --max_new_tokens 16000 \
     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/mt/ms/microsoft/Phi-4-reasoning/reasoning-test/v13 \
     --vllm \
     --dataset globalmmlu

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))