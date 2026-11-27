#!/bin/bash
#SBATCH --job-name=llama         # Job name                                                                               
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
#     --model_path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
#     --lora_path ${HF_HOME}/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-v13 \
#     --data_path data/reasoning-eval/id \
#     --temperature 0.6 \
#     --top_p 0.95 \
#     --max_new_tokens 16000 \
#     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-eval/v13 \
#     --vllm \
#     --dataset globalmmlu

python scripts/evaluate_reasoning.py \
    --model_path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --lora_path ${HF_HOME}/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-v13 \
    --data_path data/reasoning-test/id \
    --temperature 0.6 \
    --top_p 0.95 \
    --max_new_tokens 16000 \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13 \
    --vllm \
    --dataset globalmmlu

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))