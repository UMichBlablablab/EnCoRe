#!/bin/bash
#SBATCH --job-name=qwen3-8b          # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2
start_time=$(date +%s)

export VLLM_CACHE_ROOT=${CSR_WORK}/reasoning-behavior/models
export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models

# python scripts/evaluate_reasoning.py \
#     --model_path Qwen/Qwen3-8B \
#     --lora_path ${HF_HOME}/Qwen/Qwen3-8B/strategic-csw-ig-qwen3-8b-v13 \
#     --data_path data/reasoning-eval/ig \
#     --temperature 0.6 \
#     --top_p 0.95 \
#     --top_k 20 \
#     --min_p 0.0 \
#     --max_new_tokens 16000 \
#     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/reasoning-eval/v13 \
#     --vllm \
#     --dataset globalmmlu

python scripts/evaluate_reasoning.py \
    --model_path Qwen/Qwen3-8B \
    --lora_path ${HF_HOME}/Qwen/Qwen3-8B/strategic-csw-ig-qwen3-8b-v13 \
    --data_path data/reasoning-test/ig \
    --temperature 0.6 \
    --top_p 0.95 \
    --top_k 20 \
    --min_p 0.0 \
    --max_new_tokens 16000 \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/ig/Qwen/Qwen3-8B/reasoning-test/v13 \
    --vllm \
    --dataset globalmmlu

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))