#!/bin/bash
#SBATCH --job-name=sw-lid-a6000      # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=02:30:00               # Max wall time per shard  <-- UPDATE after the first array task reports its actual runtime
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-19%2                # 20 shards of the ~345k-request input, 2 running at a time  <-- UPDATE shard/concurrency counts to match free A6000s (see comment below). %2 is only safe because of the per-task VLLM_PORT below -- raising it further means widening that port stride too.

#SBATCH --gres=gpu:A6000:4
export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# Total shard count, kept in sync with --array's upper bound + 1 above (currently
# 0-19 -> 20). Deliberately NOT $SLURM_ARRAY_TASK_COUNT: that env var is the number
# of tasks in whatever --array was actually submitted, so it silently goes wrong if
# a shard fails and you resubmit just that one, e.g. `sbatch --array=7 <this script>`
# -- Slurm would then report TASK_COUNT=1, mis-sharding shard 7 as "shard 0 of 1"
# instead of reprocessing it as shard 7 of the original 20. See
# shell/launch-global-piqa-array.sh's header comment for the same trap with its own
# array, and why it derives its total independently rather than trusting TASK_COUNT.
NUM_SHARDS=20

: "${SLURM_ARRAY_TASK_ID:?this script must be submitted with --array (see NUM_SHARDS above)}"

# Each array task gets its own vLLM distributed-init port. Without this, two tasks
# scheduled concurrently on node-b (the only 8x A6000 node, so %2 always co-locates
# them) both try to bind vLLM's default port: the second instance's TP workers never
# finish the rendezvous and die after gloo's 30-minute timeout in is_in_the_same_node,
# or hang until the wall limit. That killed 9 of 20 shards on the first run -- see
# slurm-out/slurm-59017.out (timeout) and slurm-out/slurm-59018.out (wall-clock kill).
# Stride 10 leaves room for the consecutive ports vLLM opens for TP=4 workers.
export VLLM_PORT=$((20000 + SLURM_ARRAY_TASK_ID * 10))

# A6000-only variant of sw-lid-gemma.sh.
#
# Why this script exists: sw-lid-gemma.sh requests the whole A100 node
# (--gres=gpu:A100:4), which on this cluster is a single 4-GPU node that is rarely
# fully free -- see the pending-job investigation in this repo's history. 4x A6000 is
# the allocation shape that actually gets scheduled. It runs the identical bf16
# weights at the identical tensor-parallel degree (4) as the A100 job, so outputs are
# not expected to differ beyond the run-to-run variation --temperature 0.7 sampling
# already produces; see --gpu_memory_utilization/--max_model_len below for why that's
# true even though vLLM's defaults must be overridden to fit an A6000's 48GB.
#
# Why sharded: at ~5.9-9.1 requests/s (observed on A100x4, see slurm-out logs for
# past sw runs) this input's ~345k post-filter LID requests take 10-16+ hours, and
# lid.py holds everything in memory and only writes output after every request
# completes -- a wall-time kill loses the whole run. Splitting into shorter,
# resubmittable array tasks avoids that. Tune --array's range and %-concurrency to
# how many A6000s are actually idle (squeue -p gpu); each task uses 4. If you raise
# concurrency above 2, widen VLLM_PORT's stride below (10 per shard) so no two
# concurrently-running tasks' port ranges can overlap on the same node.
#
# Two-step pipeline -- run postprocessing only after every array task finishes. Step
# 2 runs on the login node (after the whole array is done, not as part of it), where
# $SLURM_ARRAY_TASK_COUNT is unset -- use the literal shard count instead:
#   1. this script (produces one lid-outputs.shard<i>of<N>.jsonl per array task)
#   2. bash shell/data-generation/global-mmlu/sw/compile-gemma-sw-lid.sh
#      (concatenates the shards in NUMERIC order and runs postprocess_lid.py; a bare
#      `cat lid-outputs.shard*of20.jsonl` glob is lexical -- shard10 before shard2 -- and splits
#      samples that straddle a shard boundary. No GPU needed: run it on a login node.)

start_time=$(date +%s)

echo "Annotating languages of reasoning (shard ${SLURM_ARRAY_TASK_ID} of ${NUM_SHARDS})"

# https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/discussions/7
# --generator is Gemma, this flag is just a placeholder value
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

# --max_model_len 8192 is ample: the longest LID prompt in this input is ~510 tokens
# and --max_tokens caps generation at 4096, for a worst case of ~4.6k tokens -- well
# under vLLM's default of 262144 (the model's max_position_embeddings), which is what
# leaves too little GPU memory for the KV cache on a 48GB card. If vLLM OOMs during
# CUDA graph capture at start-up, add --enforce_eager (costs some decode throughput).

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))
