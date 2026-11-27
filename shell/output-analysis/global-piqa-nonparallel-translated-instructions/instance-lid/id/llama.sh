#!/bin/bash
#SBATCH --job-name=llama-lid-id-ti        # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00                   # Max wall time

#SBATCH --gres=gpu:A100:1

start_time=$(date +%s)

source "${CONDA_SH}"
conda activate qwen35

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

MANIFEST=shell/output-analysis/global-piqa-nonparallel-translated-instructions/instance-lid/id/llama.txt
LID_DIR=${CSR_WORK}/reasoning-behavior/instance-lid/global-piqa-nonparallel-translated-instructions/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B

if [ "${SKIP_LID:-0}" -ne 1 ]; then
    # Fail fast if any of the compute-metrics outputs this manifest lists haven't been
    # produced yet (run the matching shell/compute-metrics/global-piqa-nonparallel-translated-instructions/*/<lang>/<model>.sh first).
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
        --generator deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
        --output_dir "$LID_DIR" \
        --max_tokens 4096 \
        --temperature 0.7 \
        --top_p 0.8 \
        --top_k 20 \
        --min_p 0.0 \
        --presence_penalty 1.5 \
        --repetition_penalty 1.0 \
        --task lid
else
    echo "SKIP_LID=1: reusing existing $LID_DIR/lid-outputs.jsonl"
    if [ ! -s "$LID_DIR/lid-outputs.jsonl" ]; then
        echo "Aborting: $LID_DIR/lid-outputs.jsonl is missing or empty."
        exit 1
    fi
fi

python scripts/postprocess_lid.py \
    "$LID_DIR/lid-outputs.jsonl" \
    "$LID_DIR/lid-outputs-post.jsonl" \
    --piqa

# --- baseline ---
grep -F '"source_file": "base-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-baseline.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-baseline.jsonl" \
    "${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/base-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/baseline_eval/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- langbridge ---
grep -F '"source_file": "langbridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-langbridge.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-langbridge.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/langbridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- mt ---
grep -F '"source_file": "mt-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-mt.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-mt.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/mt-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/mt/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- native-langbridge ---
grep -F '"source_file": "native-bridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-native-langbridge.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-native-langbridge.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/native-bridge-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- parallel-prompts ---
grep -F '"source_file": "pp-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-parallel-prompts.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-parallel-prompts.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/pp-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- strategic-csw ---
grep -F '"source_file": "strategic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-strategic-csw.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-strategic-csw.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/strategic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- synthetic-csw ---
grep -F '"source_file": "synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl"' "$LID_DIR/lid-outputs-post.jsonl" \
    > "$LID_DIR/lid-outputs-post-synthetic-csw.jsonl"

python scripts/count_csw.py \
    "$LID_DIR/lid-outputs-post-synthetic-csw.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/synthetic-csw-id-DeepSeek-R1-Distill-Llama-8B-test-v13-global-piqa-nonparallel-translated-instructions.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/id/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"
