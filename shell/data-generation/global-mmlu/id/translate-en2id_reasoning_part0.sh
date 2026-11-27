#!/bin/bash
#SBATCH --job-name=eng-cot-to-ind      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=96:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS
#SBATCH --gres=gpu:A6000:1
export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/


# python scripts/translate_reasoning_answers.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en-verified-last-4685_part0.jsonl \
#     --src_language eng \
#     --tgt_language ind \
#     --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2id-verified-last-4685_part0.jsonl \
#     --translator "facebook/seamless-m4t-v2-large" \
#     --translate_target thinking

# $ wc -l ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2id-verified-last-4685_part0.jsonl
# 29 ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2id-verified-last-4685_part0.jsonl

# $ tail -171 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en-verified-last-4685_part0.jsonl > ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en-verified-last-4685_part0_1.jsonl

# python scripts/translate_reasoning_answers.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en-verified-last-4685_part0_1.jsonl \
#     --src_language eng \
#     --tgt_language ind \
#     --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2id-verified-last-4685_part0_1.jsonl \
#     --translator "facebook/seamless-m4t-v2-large" \
#     --translate_target thinking

# $ tail -169 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en-verified-last-4685_part0_1.jsonl > ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en-verified-last-4685_part0_2.jso
# nl

python scripts/translate_reasoning_answers.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en-verified-last-4685_part0_2.jsonl \
    --src_language eng \
    --tgt_language ind \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2id-verified-last-4685_part0_2.jsonl \
    --translator "facebook/seamless-m4t-v2-large" \
    --translate_target thinking \
    --batch_size 1