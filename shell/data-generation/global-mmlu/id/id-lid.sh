#!/bin/bash
#SBATCH --job-name=id-lid      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A100:4
# export HF_HOME=${HF_HOME}
# export HF_DATASETS_CACHE=${HF_HOME}
# export HF_HUB_CACHE=${HF_HOME}
# export VLLM_CACHE_ROOT=${HF_HOME}

# python scripts/ingest_data.py \
#     --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-id.parquet \
#     --dataset global_mmlu \
#     --stratum_size 14000 \
#     --gmmlu_path ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/GlobalMMLU/id \
#     --language id

# python scripts/prep_classification_data.py \
#     --input_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-id.parquet \
#     --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-id.jsonl \
#     --exclude data/reasoning-eval/id data/reasoning-test/id \
#     --language id \
#     --datasets "Global MMLU" \
#     --stratum_size -1

# python scripts/annotate_accuracy.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-id.jsonl \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-id-verified.jsonl \
#     --language id

# python scripts/lid.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-id-verified.jsonl \
#     --exclude data/reasoning-eval/id data/reasoning-test/id \
#     --max_tokens 4096 \
#     --model Qwen/Qwen3-Next-80B-A3B-Instruct \
#     --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/Global-MMLU-LID \
#     --temperature 0.7 \
#     --top_p 0.8 \
#     --top_k 20 \
#     --min_p 0 \
#     --generator Qwen/Qwen3-Next-80B-A3B-Thinking \
#     --task lid

python scripts/postprocess_lid.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/Global-MMLU-LID/lid-outputs.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid.jsonl