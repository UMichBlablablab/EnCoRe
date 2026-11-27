#!/bin/bash
#SBATCH --job-name=eng-answer-to-yor      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=96:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS
#SBATCH --mem=48G
#SBATCH --gres=gpu:A6000:1
export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/


python scripts/translate_reasoning_answers.py \
  --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/improved-yo-mt-answers-Apertus-70B-Instruct-2509/improved-yo-mt-answers-with-meta-bad-v9.jsonl \
  --src_language eng \
  --tgt_language yor \
  --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-yo-answers-from-split-2026-02-25-2nd-pass.jsonl \
  --translator "facebook/seamless-m4t-v2-large" \
  --translate_target answer_txt2translate
