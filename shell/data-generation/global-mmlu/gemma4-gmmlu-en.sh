#!/bin/bash
#SBATCH --job-name=gmmlu-en        # Job name                                                                               
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00                   # Max wall time
#SBATCH --mem-per-gpu=80G
#SBATCH --gres=gpu:A100:1
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}


start_time=$(date +%s)

python scripts/prompt_global_mmlu.py \
        --language "en" \
        --output_dir "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/GlobalMMLU" \
        --model_dir "google/gemma-4-26B-A4B-it" \
        --temp 1.0 \
        --top_p 0.95 \
        --max_toks 16000 \
        --top_k 64 \
        --exclude "data/reasoning-eval/en" "data/reasoning-test/en"

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"