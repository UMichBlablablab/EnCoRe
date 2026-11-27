#!/bin/bash
#SBATCH --job-name=eng-answer-to-swh      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=16:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A6000:1
export HF_HOME=${HF_HOME}/
export HF_DATASETS_CACHE=${HF_HOME}/
export HF_HUB_CACHE=${HF_HOME}/
export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/translate_reasoning_answers.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3.jsonl \
#     --src_language eng \
#     --tgt_language swh \
#     --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3_translated_cot.jsonl \
#     --translator facebook/seamless-m4t-v2-large \
#     --translate_target thinking

# tail -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3_translated_cot.jsonl | grep \"id\"
# "professional_medicine/test/255"

# grep "professional_medicine/test/255" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3.jsonl -n 
# 175: . . .


# tail -846 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3.jsonl > \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-1_cot.jsonl

# wc -l ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-1_cot.jsonl
# 846

# head -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-1_cot.jsonl | grep \"id\"
# "high_school_mathematics/test/73"

# grep "high_school_mathematics/test/73" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3.jsonl -n
# 155: . . .

# tail -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-1_translated_cot.jsonl | grep \"id\"
# "professional_medicine/test/98""

# grep "professional_medicine/test/98"" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3.jsonl -n 
# 154: . . .

# python scripts/translate_reasoning_answers.py \
#     --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-1_cot.jsonl \
#     --src_language eng \
#     --tgt_language swh \
#     --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-1_translated_cot.jsonl \
#     --translator facebook/seamless-m4t-v2-large \
#     --translate_target thinking


# tail -291 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3.jsonl > \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-2_cot.jsonl

# wc -l ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-2_cot.jsonl
# 291

# head -1 ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3.jsonl | grep \"id\"
# "high_school_chemistry/test/33"

# grep "high_school_mathematics/test/73" ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3.jsonl -n
# 155: . . .

python scripts/translate_reasoning_answers.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-2_cot.jsonl \
    --src_language eng \
    --tgt_language swh \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-split-partial_part3-2_translated_cot.jsonl \
    --translator facebook/seamless-m4t-v2-large \
    --translate_target thinking