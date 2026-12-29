#!/bin/bash
#SBATCH --job-name=sw-improve-mt-ans-a6000
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:A6000:4
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

export VLLM_PORT=23000

BASE=${CSR_WORK}/reasoning-behavior/sft_data/langbridge
INPUT=$BASE/en/google/gemma-4-26B-A4B-it/gmmlu-en-verified-with-sw-answers-deduped.jsonl
OUT=$BASE/sw/google/gemma-4-26B-A4B-it/improved-sw-mt-answers-Apertus-70B-Instruct-2509-rr

if [ -e "$OUT/improved-mt-rr-outputs.jsonl" ]; then
    echo "Refusing to overwrite existing file: $OUT/improved-mt-rr-outputs.jsonl" >&2
    exit 1
fi

start_time=$(date +%s)

python scripts/lid.py \
  "$INPUT" \
  --exclude data/reasoning-eval/sw data/reasoning-test/sw \
  --model swiss-ai/Apertus-70B-Instruct-2509 \
  --max_tokens 4096 \
  --output_dir "$OUT" \
  --temperature 0.8 \
  --top_p 0.9 \
  --generator Qwen/Qwen3-Next-80B-A3B-Thinking \
  --language sw \
  --filter_reasoning \
  --filter_correct \
  --task improve_mt_rr \
  --src_field translation \
  --gpu_memory_utilization 0.95 \
  --max_model_len 8192

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))
