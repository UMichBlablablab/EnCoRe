#!/bin/bash
#SBATCH --job-name=phi4         # Job name                                                                               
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
    --model_path microsoft/Phi-4-reasoning \
    --lora_path ${CSR_WORK}/reasoning-behavior/models/microsoft/Phi-4-reasoning/pp-id-phi4 \
    --temperature 0.8 \
    --top_p 0.95 \
    --top_k 50 \
    --min_p 0.0 \
    --max_new_tokens 16000 \
    --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/microsoft/Phi-4-reasoning/reasoning-test/v13/translated-instructions/global-piqa-nonparallel \
    --vllm \
    --dataset global-piqa-nonparallel \
    --language "ind_latn" \
    --instruction_language "ind_latn"
end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))
