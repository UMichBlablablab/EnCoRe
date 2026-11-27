#!/bin/bash
#SBATCH --job-name=eng-answer-to-swh      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=02:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A6000:1
export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/
export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/translate_reasoning_answers.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0.jsonl \
#     --src_language eng \
#     --tgt_language swh \
#     --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0_translated_cot.jsonl \
#     --translator facebook/seamless-m4t-v2-large \
#     --translate_target thinking

# tail -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0_translated_cot.jsonl | grep \"id\"
# "id": "formal_logic/test/82"

# grep "formal_logic/test/82" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0.jsonl -n 
# 205

# tail -795 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0.jsonl > \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-1_cot.jsonl

# wc -l ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-1_cot.jsonl
# 795

# head -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-1_cot.jsonl | grep \"id\"
# "professional_accounting/test/260"

# grep "professional_accounting/test/260" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0.jsonl -n
# 206: . . .

# python scripts/translate_reasoning_answers.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-1_cot.jsonl \
#     --src_language eng \
#     --tgt_language swh \
#     --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-1_translated_cot.jsonl \
#     --translator facebook/seamless-m4t-v2-large \
#     --translate_target thinking

# tail -67 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-1_cot.jsonl \
#     > ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-2_cot.jsonl

# wc -l ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-2_cot.jsonl
# 67

# head -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-2_cot.jsonl | grep \"id\"
# "logical_fallacies/test/5"

# grep "logical_fallacies/test/5" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0.jsonl -n
# 934

python scripts/translate_reasoning_answers.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-2_cot.jsonl \
    --src_language eng \
    --tgt_language swh \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part0-2_translated_cot.jsonl \
    --translator facebook/seamless-m4t-v2-large \
    --translate_target thinking