#!/bin/bash
#SBATCH --job-name=sw-improve-mt-a6000
#SBATCH --output=slurm-out/slurm-%A_%a.out
#SBATCH --partition=gpu
#SBATCH --time=24:00:00               # per array task  <-- UPDATE after the first task reports its actual runtime
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-19%1                # one task per part in PARTS below; %1 suits node-a (4x A6000). Raising it needs a free second 4-GPU node (node-b has 8) -- the per-task VLLM_PORT below already keeps co-located tasks apart.
#SBATCH --gres=gpu:A6000:4
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# Per-task vLLM distributed-init port, as in sw-lid-gemma-a6000.sh (see its header for the
# failure this prevents). Base 22000 keeps this array's ports (22000-22199) clear of the LID
# array (20000-20199) and the answer job (23000), which can all be scheduled onto node-b at once.
export VLLM_PORT=$((22000 + SLURM_ARRAY_TASK_ID * 10))

# A6000 variant of improve_sw_mt_cot_gemma.sh. The A100 node is a single shared 4-GPU node;
# 4x A6000 (node-a, or node-b) is the shape that actually gets scheduled. Same bf16 weights at the
# same tensor-parallel degree (4), so outputs are not expected to differ from the A100 job.
#
# Fit: Apertus-70B-Instruct-2509 bf16 weights are 32.89 GiB/GPU at TP=4 (measured, identical in
# all 38 A100 runs in slurm-out/, e.g. slurm-9791.out). An A6000 has ~47.4 GiB, so at
# --gpu_memory_utilization 0.95 (45.0 GiB) that leaves ~12 GiB for KV cache + CUDA graphs. The
# A100 runs used 36.59 GiB of KV cache (479k tokens), far more than sentence-level MT needs.
# --max_model_len 8192 is ample: the longest MT sentence measured in this data is ~1.3k chars
# (~800 prompt tokens) and --max_tokens caps generation at 4096. Without it vLLM sizes for the
# model's max_position_embeddings (65536), which will not fit. If vLLM OOMs during CUDA graph
# capture at start-up, add --enforce_eager (costs some decode throughput).
#
# Do NOT add --num_shards: improve_mt_rr sharding is unsafe (every shard writes the same
# improved-mt-rr-outputs.jsonl, and save_improved_translations pairs shard-local outputs with
# the unsharded data). The array is over part files instead.
#
# Run after Step 1 (compile-gemma-sw-mt-inputs.sh) and after every CoT translation job has
# finished. Smoke-test the fit on the smallest part first: sbatch --array=2 <this script>
# (part0-2), then check slurm-out for "Device name: NVIDIA RTX A6000", "Model loading took
# ~32.9 GiB" and a "GPU KV cache size" well above 8192 before fanning out.
# Tasks whose output already exists are skipped, so the array is safe to resubmit.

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
  --src_field translation \
  --gpu_memory_utilization 0.95 \
  --max_model_len 8192

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))
