#!/bin/bash
#SBATCH --job-name=eng-thinking-to-swh
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:A100:1
export HF_HOME=${CSR_WORK}/reasoning-behavior/models
export HF_DATASETS_CACHE=${CSR_WORK}/reasoning-behavior/models
export HF_HUB_CACHE=${CSR_WORK}/reasoning-behavior/models

python utils/dedup.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2sw-verified.jsonl \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2sw-verified-dedup.jsonl \
    --key id

python utils/dedup.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2sw-verified-last-4466.jsonl \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2sw-verified-last-4466-dedup.jsonl \
    --key id

cat ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2sw-verified.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2sw-verified-last-4466.jsonl \
    > ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/Qwen/Qwen3-Next-80B-A3B-Thinking/sw-cot.jsonl
