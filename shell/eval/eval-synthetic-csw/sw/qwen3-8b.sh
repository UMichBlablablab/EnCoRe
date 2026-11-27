#!/bin/bash
#SBATCH --job-name=qwen3-8b          # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2
start_time=$(date +%s)

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/evaluate_reasoning.py \
#     --model_path Qwen/Qwen3-8B \
#     --lora_path ${HF_HOME}/Qwen/Qwen3-8B/synthetic-csw-sw-qwen3-8b-v10 \
#     --data_path data/reasoning-eval/sw \
#     --temperature 0.6 \
#     --top_p 0.95 \
#     --top_k 20 \
#     --min_p 0 \
#     --max_new_tokens 16000 \
#     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/reasoning-eval/v10 \
#     --vllm

#  # old lora path updated due to server file reorg: ${HF_HOME}/Qwen/Qwen3-8B/synthetic-csw-sw-qwen3-8b-v13 
# duplicate run from 9/23/26: ${HF_HOME}/Qwen/Qwen3-8B/synthetic-csw-sw-qwen3-8b-v13

python scripts/evaluate_reasoning.py \
    --model_path Qwen/Qwen3-8B \
    --lora_path ${CSR_WORK2}/Qwen3-8B/synthetic-csw-sw-qwen3-8b-v13 \
    --data_path data/reasoning-test/sw \
    --temperature 0.6 \
    --top_p 0.95 \
    --top_k 20 \
    --min_p 0 \
    --max_new_tokens 16000 \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/Qwen/Qwen3-8B/reasoning-test/v13 \
    --vllm \
    --dataset globalmmlu

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))