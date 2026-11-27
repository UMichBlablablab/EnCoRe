#!/bin/bash
#SBATCH --job-name=llama         # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=02:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2

# temporary patch until ${HF_HOME} is accessible from node-a again
export HF_HOME=${CSR_WORK}/models
export HF_DATASETS_CACHE=${CSR_WORK}/models
export HF_HUB_CACHE=${CSR_WORK}/models
export VLLM_CACHE_ROOT=${CSR_WORK}/models

start_time=$(date +%s)

python scripts/evaluate_reasoning.py \
    --model_path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --lora_path ${CSR_WORK2}/DeepSeek-R1-Distill-Llama-8B/pp-hi-llama-v9 \
    --temperature 0.6 \
    --top_p 0.95 \
    --top_k -1 \
    --min_p 0.0 \
    --max_new_tokens 16000 \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/hi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --vllm \
    --dataset global-piqa-nonparallel \
    --language "hin_deva" \
    --instruction_language "hin_deva"
end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))
