#!/bin/bash
#SBATCH --job-name=eng-answer-to-swh      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A6000:1
export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/
export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/translate_reasoning_answers.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl \
#     --src_language eng \
#     --tgt_language swh \
#     --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2_translated.jsonl \
#     --translator facebook/seamless-m4t-v2-large \
#     --translate_target answer_txt2translate

# tail -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2_translated.jsonl | grep \"id\"
# "id": "college_medicine/test/100"

# grep "college_medicine/test/100" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2_translated.jsonl -n 
# 647: . . .

# tail -353 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl > \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1.jsonl

# wc -l ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1.jsonl
# 353 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1.jsonl

# head -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1.jsonl | grep \"id\"
# "high_school_chemistry/test/23"

# grep "high_school_chemistry/test/23" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl -n
# 648: . . .

python scripts/translate_reasoning_answers.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1.jsonl \
    --src_language eng \
    --tgt_language swh \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1_translated.jsonl \
    --translator facebook/seamless-m4t-v2-large \
    --translate_target answer_txt2translate