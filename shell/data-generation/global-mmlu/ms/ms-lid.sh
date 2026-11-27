#!/bin/bash
#SBATCH --job-name=ms-lid      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00               # Max wall time (10 minutes)  <-- UPDATE THIS

#SBATCH --gres=gpu:A100:4
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

start_time=$(date +%s)

# echo "Converting Global MMLU outputs to parquet format"

# python scripts/ingest_data.py \
#   --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms.parquet \
#     --dataset global_mmlu \
#       --stratum_size 14000 \
#         --gmmlu_path ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/GlobalMMLU \
#           --language ms

# python scripts/prep_classification_data.py \
#   --input_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms.parquet \
#     --output_file ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms.jsonl \
#       --exclude data/reasoning-eval/ms data/reasoning-test/ms \
#         --language ms \
#           --datasets "Global MMLU" \
#           --stratum_size -1

# echo "Annotating examples for correctness"

# python scripts/annotate_accuracy.py \
#   ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms.jsonl \
#   ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms-verified.jsonl \
#   --language ms

echo "Annotating languages of reasoning"

python scripts/lid.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-ms-verified.jsonl \
  --exclude data/reasoning-eval/ms data/reasoning-test/ms \
  --max_tokens 4096 \
  --model Qwen/Qwen3-Next-80B-A3B-Instruct \
  --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/Global-MMLU-LID-v3 \
  --temperature 0.7 \
  --top_p 0.8 \
  --top_k 20 \
  --min_p 0 \
  --generator Qwen/Qwen3-Next-80B-A3B-Thinking \
  --language ms \
  --filter_reasoning \
  --filter_correct \
  --task lid

echo "Postprocessing LID results"
python scripts/postprocess_lid.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/Global-MMLU-LID-v3/lid-outputs.jsonl \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/global-mmlu-lid-v3.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))