#!/bin/bash
#SBATCH --job-name=sw-improve-mt-gemma
#SBATCH --output=slurm-out/slurm-%A_%a.out
#SBATCH --partition=gpu
#SBATCH --time=96:00:00
#SBATCH --gres=gpu:A100:4
#SBATCH --array=0-19%1
# Apertus 70B refinement of the Gemma CoT machine translation, one array task per
# translated part file. Array (not --num_shards): improve_mt_rr sharding in lid.py is
# unsafe -- every shard would write the same improved-mt-rr-outputs.jsonl and
# save_improved_translations pairs shard-local outputs with the unsharded data.
#
# Run after Step 1 (compile-gemma-sw-mt-inputs.sh) and after every CoT translation
# job has finished. Submit one task first (sbatch --array=0 ...) and inspect
# $OUT/<part>/improved-mt-rr-outputs.jsonl before fanning out.
# Tasks whose output already exists are skipped, so the array is safe to resubmit.
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

BASE=${CSR_WORK}/reasoning-behavior/sft_data/langbridge
EN=$BASE/en/google/gemma-4-26B-A4B-it
OUT=$BASE/sw/google/gemma-4-26B-A4B-it/improved-sw-mt-cot-Apertus-70B-Instruct-2509-rr

PARTS=(part0 part0-1 part0-2 part1 part1-1 part1-2 part2 part2-1 part2-2 part3 part3-1 part3-2 \
       part4 part4-1 part5 part5-1 part6 part6-1 part6-2 part6-3)
PART=${PARTS[$SLURM_ARRAY_TASK_ID]}
INPUT=$EN/gmmlu-en-verified-split-partial_${PART}_translated_cot.jsonl

if [ ! -s "$INPUT" ]; then
    echo "Input missing or empty (translation unfinished?): $INPUT" >&2
    exit 1
fi
if [ -e "$OUT/$PART/improved-mt-rr-outputs.jsonl" ]; then
    echo "Already done, not overwriting: $OUT/$PART/improved-mt-rr-outputs.jsonl"
    exit 0
fi

start_time=$(date +%s)

# --generator is inert here (parse_content only runs when `thinking` is absent).
python scripts/lid.py \
  "$INPUT" \
  --exclude data/reasoning-eval/sw data/reasoning-test/sw \
  --model swiss-ai/Apertus-70B-Instruct-2509 \
  --max_tokens 4096 \
  --output_dir "$OUT/$PART" \
  --temperature 0.8 \
  --top_p 0.9 \
  --generator Qwen/Qwen3-Next-80B-A3B-Thinking \
  --language sw \
  --filter_reasoning \
  --filter_correct \
  --task improve_mt_rr \
  --src_field translation

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))
