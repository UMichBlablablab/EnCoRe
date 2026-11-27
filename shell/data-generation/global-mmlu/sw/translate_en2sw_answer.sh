#!/bin/bash
#SBATCH --job-name=eng-answer-to-swh      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=96:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS
#SBATCH --gres=gpu:A6000:1
export HF_HOME=${CSR_WORK}/reasoning-behavior/models/
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models/
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models/


python scripts/translate_reasoning_answers.py \
  --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-split.jsonl \
  --src_language eng \
  --tgt_language swh \
  --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-sw-answers.jsonl \
  --translator "facebook/seamless-m4t-v2-large" \
  --translate_target answer_txt2translate