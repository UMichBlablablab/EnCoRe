#!/bin/bash
#SBATCH --job-name=eng-cot-to-yor
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:A100:1
export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/

python scripts/translate_reasoning_answers.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo_part2.jsonl \
    --src_language eng \
    --tgt_language yor \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-last-4685_part2.jsonl \
    --translator "facebook/seamless-m4t-v2-large" \
    --translate_target thinking

python scripts/translate_reasoning_answers.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo_part2_2.jsonl \
    --src_language eng \
    --tgt_language yor \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-part2_2.jsonl \
    --translator  "facebook/seamless-m4t-v2-large" \
    --translate_target thinking
