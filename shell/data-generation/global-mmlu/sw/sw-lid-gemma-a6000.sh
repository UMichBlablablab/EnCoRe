#!/bin/bash
#SBATCH --job-name=sw-lid-a6000
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=02:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-19%2

#SBATCH --gres=gpu:A6000:4
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

NUM_SHARDS=20

: "${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array (see NUM_SHARDS above)}"

export VLLM_PORT=$((20000 + SLURM_ARRAY_TASK_ID * 10))

start_time=$(date +%s)

echo "Annotating languages of reasoning (shard ${SLURM_ARRAY_TASK_ID} of ${NUM_SHARDS})"

python scripts/lid.py \
  ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/gmmlu-sw-verified.jsonl \
  --exclude data/reasoning-eval/sw data/reasoning-test/sw \
  --max_tokens 4096 \
  --model Qwen/Qwen3-Next-80B-A3B-Instruct \
  --output_dir ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Global-MMLU-LID \
  --temperature 0.7 \
  --top_p 0.8 \
  --top_k 20 \
  --min_p 0 \
  --generator Qwen/Qwen3-Next-80B-A3B-Thinking \
  --language sw \
  --filter_reasoning \
  --filter_correct \
  --task lid \
  --gpu_memory_utilization 0.95 \
  --max_model_len 8192 \
  --num_shards "${NUM_SHARDS}" \
  --shard_index "${SLURM_ARRAY_TASK_ID}"

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))
