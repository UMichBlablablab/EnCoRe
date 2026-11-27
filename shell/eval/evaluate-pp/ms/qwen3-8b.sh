#!/bin/bash
#SBATCH --job-name=qwen3-8b         # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=48:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

start_time=$(date +%s)

# see ${CSR_ROOT}/figures/parallel-prompts/ms/qwen3-8b-v4.png
# for recommended cutoff_len (= in_len + out_len)
# python scripts/evaluate_reasoning.py \
#      --model_path Qwen/Qwen3-8B \
#      --lora_path ${HF_HOME}/Qwen/Qwen3-8B/pp-ms-qwen3-8b-v4 \
#      --data_path ${CSR_ROOT}/data/reasoning-eval/ms \
#      --temperature 0.6 --top_p 0.95 --top_k 20 \
#      --max_new_tokens 16000 \
#      --max_length 2048 \
#      --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel_prompts/ms/Qwen/Qwen3-8B/eval-v4 \
#      --vllm

python scripts/evaluate_reasoning.py \
     --model_path Qwen/Qwen3-8B \
     --lora_path ${HF_HOME}/Qwen/Qwen3-8B/pp-ms-qwen3-8b-v4 \
     --data_path data/reasoning-test/ms \
     --temperature 0.6 \
     --top_p 0.95 \
     --top_k 20 \
     --min_p 0 \
     --max_new_tokens 16000 \
     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/ms/Qwen/Qwen3-8B/reasoning-test/v13 \
     --vllm \
     --dataset globalmmlu

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))