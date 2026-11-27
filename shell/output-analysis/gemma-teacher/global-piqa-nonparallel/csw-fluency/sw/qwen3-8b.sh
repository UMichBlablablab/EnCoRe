#!/bin/bash
#SBATCH --job-name=gemma-flu-piqa        # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00                   # Max wall time
#SBATCH --gres=gpu:A6000:2

start_time=$(date +%s)

source "${CONDA_SH}"
conda activate qwen35 || { echo "FATAL: qwen35 env missing on $(hostname)"; exit 1; }

# Fail in ~5s with a clear message instead of ~1min into vLLM startup with a bare
# KeyError -- see A6000-VARIANTS.md and job 60272, which hit exactly this on a node
# whose qwen35 env had a transformers too old to recognize Qwen3.5-27B.
# python -c "from transformers import AutoConfig; AutoConfig.for_model('qwen3_5')" \
#     || { echo "FATAL: transformers on $(hostname) does not recognize model type qwen3_5 (needed for the Qwen/Qwen3.5-27B judge)"; exit 1; }

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

# node-b's A6000s are not uniformly connected: some pairs share NVLink (NV4) or
# a PCIe bridge (PXB), others cross the two CPU sockets (SYS in `nvidia-smi
# topo -m`). Job 60625 (and 60563 before it) landed on a SYS-linked pair
# (GPU3/GPU7) and hung forever after CUDA graph capture -- vLLM's custom
# all-reduce and NCCL P2P both stall across that link instead of erroring.
# Detect it and fall back rather than hanging silently.
echo "host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi topo -m
EXTRA_LID_ARGS=()
if [ -n "$CUDA_VISIBLE_DEVICES" ] && [ "$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)" -ge 2 ]; then
    first_gpu=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f1)
    second_gpu=$(echo "$CUDA_VISIBLE_DEVICES" | cut -d, -f2)
    # In `nvidia-smi topo -m`, row "GPU<i>" has its link to GPU<j> in column
    # (j + 2): column 1 is the row label, column 2 is the link to GPU0, etc.
    link=$(nvidia-smi topo -m | awk -v row="GPU$first_gpu" -v col=$((second_gpu + 2)) '$1==row{print $col; exit}')
    if [ "$link" = "SYS" ]; then
        echo "Cross-socket GPU pair detected (GPU$first_gpu<->GPU$second_gpu link=$link): disabling P2P and vLLM's custom all-reduce"
        export NCCL_P2P_DISABLE=1
        EXTRA_LID_ARGS+=(--disable_custom_all_reduce)
    fi
fi

MANIFEST=shell/output-analysis/gemma-teacher/global-piqa-nonparallel/csw-fluency/sw/qwen3-8b.txt
FLUENCY_DIR=${CSR_WORK2}/output-analysis/gemma-teacher/csw-fluency/global-piqa-nonparallel/sw/Qwen/Qwen3-8B

if [ -s "$FLUENCY_DIR/fluency-outputs.jsonl" ]; then
    echo "SKIP: reusing existing $FLUENCY_DIR/fluency-outputs.jsonl (the judge is stochastic at T=0.7, so a finished run is never overwritten -- remove it by hand to redo)"
else
    # Fail fast if the matching instance-lid leaf hasn't produced its
    # csw-outputs-global-piqa-nonparallel.jsonl files yet (run
    # shell/output-analysis/gemma-teacher/global-piqa-nonparallel/instance-lid/sw/qwen3-8b.sh first).
    missing=0
    while IFS= read -r p; do
        [ -z "$p" ] && continue
        if [ ! -s "$p" ]; then
            echo "Missing input: $p"
            missing=1
        fi
    done < "$MANIFEST"
    if [ "$missing" -ne 0 ]; then
        echo "Aborting: one or more inputs listed in $MANIFEST are missing."
        exit 1
    fi

    mkdir -p "$FLUENCY_DIR"

    # --full-path keeps the conditions distinguishable: all 4 inputs share the
    # basename csw-outputs-global-piqa-nonparallel.jsonl.
    python scripts/concat_input_jsonl.py "$MANIFEST" \
        --output "$FLUENCY_DIR/inputs.jsonl" \
        --full-path

    python scripts/lid.py \
        "$FLUENCY_DIR/inputs.jsonl" \
        --model Qwen/Qwen3.5-27B \
        --generator Qwen/Qwen3-8B \
        --output_dir "$FLUENCY_DIR" \
        --max_tokens 4096 \
        --temperature 0.7 \
        --top_p 0.8 \
        --top_k 20 \
        --min_p 0.0 \
        --presence_penalty 1.5 \
        --repetition_penalty 1.0 \
        --task fluency \
        "${EXTRA_LID_ARGS[@]}"
fi

# --- langbridge ---
grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-outputs-global-piqa-nonparallel.jsonl"' \
    "$FLUENCY_DIR/fluency-outputs.jsonl" \
    > "$FLUENCY_DIR/fluency-outputs-langbridge.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel.jsonl" \
    "$FLUENCY_DIR/fluency-outputs-langbridge.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl"

# --- native-bridge ---
grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-outputs-global-piqa-nonparallel.jsonl"' \
    "$FLUENCY_DIR/fluency-outputs.jsonl" \
    > "$FLUENCY_DIR/fluency-outputs-native-bridge.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel.jsonl" \
    "$FLUENCY_DIR/fluency-outputs-native-bridge.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl"

# --- strategic-csw ---
grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-outputs-global-piqa-nonparallel.jsonl"' \
    "$FLUENCY_DIR/fluency-outputs.jsonl" \
    > "$FLUENCY_DIR/fluency-outputs-strategic-csw.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel.jsonl" \
    "$FLUENCY_DIR/fluency-outputs-strategic-csw.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl"

# --- synthetic-csw ---
grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-outputs-global-piqa-nonparallel.jsonl"' \
    "$FLUENCY_DIR/fluency-outputs.jsonl" \
    > "$FLUENCY_DIR/fluency-outputs-synthetic-csw.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel.jsonl" \
    "$FLUENCY_DIR/fluency-outputs-synthetic-csw.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/fluency-outputs-global-piqa-nonparallel.jsonl"

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"
