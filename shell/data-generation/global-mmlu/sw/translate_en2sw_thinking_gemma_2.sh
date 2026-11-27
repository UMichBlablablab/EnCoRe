#!/bin/bash
#SBATCH --job-name=eng-answer-to-swh      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=08:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A6000:1
export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/
export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/translate_reasoning_answers.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl \
#     --src_language eng \
#     --tgt_language swh \
#     --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2_translated_cot.jsonl \
#     --translator facebook/seamless-m4t-v2-large \
#     --translate_target thinking

# tail -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2_translated_cot.jsonl | grep \"id\"
# "id": "elementary_mathematics/test/242"

# grep "elementary_mathematics/test/242" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl -n 
# 165

# tail -835 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl > \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1_cot.jsonl

# wc -l ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1_cot.jsonl
# 835

# head -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1_cot.jsonl | grep \"id\"
# "elementary_mathematics/test/120"

# grep "elementary_mathematics/test/120" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl -n
# 166: . . .

# python scripts/translate_reasoning_answers.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1_cot.jsonl \
#     --src_language eng \
#     --tgt_language swh \
#     --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1_translated_cot.jsonl \
#     --translator facebook/seamless-m4t-v2-large \
#     --translate_target thinking


# tail -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-1_translated_cot.jsonl | grep \"id\"
# "id": "college_mathematics/test/52"

# grep "college_mathematics/test/52" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl -n 
# 774

# tail -226 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl > \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-2_cot.jsonl

# wc -l ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-2_cot.jsonl
# 226

# head -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-2_cot.jsonl | grep \"id\"
# "professional_psychology/test/380"

# grep "professional_psychology/test/380" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2.jsonl -n
# 775: . . .

python scripts/translate_reasoning_answers.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-2_cot.jsonl \
    --src_language eng \
    --tgt_language swh \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part2-2_translated_cot.jsonl \
    --translator facebook/seamless-m4t-v2-large \
    --translate_target thinking