#!/bin/bash
#SBATCH --job-name=phi4         # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=96:00:00                   # Max wall time
#SBATCH --gres=gpu:A6000:2
start_time=$(date +%s)

export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/
export VLLM_CACHE_ROOT=${HF_HOME}/

# python scripts/evaluate_reasoning.py \
#     --model_path microsoft/Phi-4-reasoning \
#     --lora_path ${HF_HOME}/microsoft/Phi-4-reasoning/native-bridge-sw-phi-4-reasoning-v13 \
#     --data_path data/reasoning-eval/sw \
#     --temperature 0.8 \
#     --top_p 0.95 \
#     --top_k 50 \
#     --max_new_tokens 16000 \
#     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/reasoning-eval/v13 \
#     --vllm \
#     --dataset globalmmlu

python scripts/evaluate_reasoning.py \
    --model_path microsoft/Phi-4-reasoning \
    --lora_path ${HF_HOME}/microsoft/Phi-4-reasoning/native-bridge-sw-phi-4-reasoning-v13 \
    --data_path data/reasoning-test/sw \
    --temperature 0.8 \
    --top_p 0.95 \
    --top_k 50 \
    --max_new_tokens 16000 \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/microsoft/Phi-4-reasoning/reasoning-test/v13 \
    --vllm \
    --dataset globalmmlu

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))