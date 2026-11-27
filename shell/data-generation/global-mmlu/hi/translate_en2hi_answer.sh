#!/bin/bash
#SBATCH --job-name=eng-answer-to-hin      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=96:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS
#SBATCH --gres=gpu:A6000:1

start_time=$(date +%s)

export HF_HOME=${CSR_WORK}/reasoning-behavior/models/
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models/
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models/


python scripts/translate_reasoning_answers.py \
  --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified.jsonl \
  --src_language eng \
  --tgt_language hin \
  --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-hi-answers.jsonl \
  --translator "facebook/seamless-m4t-v2-large" \
  --translate_target answer

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"