#!/bin/bash
#SBATCH --job-name=phi4          # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=02:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}
start_time=$(date +%s)


python scripts/evaluate_reasoning.py \
    --model_path microsoft/Phi-4-reasoning \
    --lora_path ${CSR_WORK2}/Phi-4-reasoning/synthetic-csw-yo-Phi-4-reasoning-v10 \
    --temperature 0.8 \
    --top_p 0.95 \
    --top_k 50 \
    --min_p 0.0 \
    --max_new_tokens 16000 \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/microsoft/Phi-4-reasoning/reasoning-eval/v10/translated-instructions/global-piqa-nonparallel \
    --vllm \
    --dataset global-piqa-nonparallel \
    --language "yor_latn" \
    --instruction_language "yor_latn"
end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))
