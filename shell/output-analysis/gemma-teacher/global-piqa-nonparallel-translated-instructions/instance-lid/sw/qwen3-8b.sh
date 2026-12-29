#!/bin/bash
#SBATCH --job-name=gemma-lid-piqa-ti
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00

#SBATCH --gres=gpu:A6000:2

start_time=$(date +%s)

source "${CONDA_SH}"
conda activate qwen35 || { echo "FATAL: qwen35 env missing on $(hostname)"; exit 1; }

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

MANIFEST=shell/output-analysis/gemma-teacher/global-piqa-nonparallel-translated-instructions/instance-lid/sw/qwen3-8b.txt
LID_DIR=${CSR_WORK2}/output-analysis/gemma-teacher/instance-lid/global-piqa-nonparallel-translated-instructions/sw/Qwen/Qwen3-8B

if [ -s "$LID_DIR/lid-outputs.jsonl" ]; then
    echo "SKIP: reusing existing $LID_DIR/lid-outputs.jsonl (the judge is stochastic at T=0.7, so a finished run is never overwritten -- remove it by hand to redo)"
else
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

    mkdir -p "$LID_DIR"

    python scripts/concat_input_jsonl.py "$MANIFEST" \
        --output "$LID_DIR/inputs.jsonl"

    python scripts/lid.py \
        "$LID_DIR/inputs.jsonl" \
        --model Qwen/Qwen3.5-27B \
        --generator Qwen/Qwen3-8B \
        --output_dir "$LID_DIR" \
        --max_tokens 4096 \
        --temperature 0.7 \
        --top_p 0.8 \
        --top_k 20 \
        --min_p 0.0 \
        --presence_penalty 1.5 \
        --repetition_penalty 1.0 \
        --task lid
fi

python scripts/postprocess_lid.py \
    "$LID_DIR/lid-outputs.jsonl" \
    "$LID_DIR/lid-outputs-post.jsonl" \
    --piqa

grep -F '"source_file": "langbridge-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-langbridge.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-langbridge.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/langbridge-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

grep -F '"source_file": "native-bridge-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-native-bridge.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-native-bridge.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/native-bridge-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

grep -F '"source_file": "strategic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-strategic-csw.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-strategic-csw.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/strategic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

grep -F '"source_file": "synthetic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-synthetic-csw.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-synthetic-csw.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/synthetic-csw-sw-Qwen3-8B-gemma-test-v14-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/sw/google/gemma-4-26B-A4B-it/Qwen/Qwen3-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"
