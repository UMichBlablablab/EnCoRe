#!/bin/bash
#SBATCH --job-name=llama-fl-yo-ti-a6000        # Job name
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00                   # Max wall time

#SBATCH --gres=gpu:A6000:2   # A6000 variant: 2x48GB via TP=2 (lid.py defaults tensor_parallel_size to GPU count); see A6000-VARIANTS.md

start_time=$(date +%s)

source "${CONDA_SH}"
conda activate qwen35

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

MANIFEST=shell/output-analysis/global-piqa-nonparallel-translated-instructions/csw-fluency/yo/llama.txt
FLUENCY_DIR=${CSR_WORK}/reasoning-behavior/csw-fluency/global-piqa-nonparallel-translated-instructions/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B

if [ "${SKIP_FLUENCY:-0}" -ne 1 ]; then
    # Fail fast if the matching instance-lid leaf hasn't produced its 7 gathered
    # CSW outputs yet (run
    # shell/output-analysis/global-piqa-nonparallel-translated-instructions/instance-lid/yo/llama.sh first).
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

    # --full-path keeps the conditions distinguishable: all 7 inputs share the
    # basename csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl.
    python scripts/concat_input_jsonl.py "$MANIFEST" \
        --output "$FLUENCY_DIR/inputs.jsonl" \
        --full-path

    python scripts/lid.py \
        "$FLUENCY_DIR/inputs.jsonl" \
        --model Qwen/Qwen3.5-27B \
        --generator deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
        --output_dir "$FLUENCY_DIR" \
        --max_tokens 4096 \
        --temperature 0.7 \
        --top_p 0.8 \
        --top_k 20 \
        --min_p 0.0 \
        --presence_penalty 1.5 \
        --repetition_penalty 1.0 \
        --task fluency
else
    echo "SKIP_FLUENCY=1: reusing existing $FLUENCY_DIR/fluency-outputs.jsonl"
    if [ ! -s "$FLUENCY_DIR/fluency-outputs.jsonl" ]; then
        echo "Aborting: $FLUENCY_DIR/fluency-outputs.jsonl is missing or empty."
        exit 1
    fi
fi

# --- baseline ---
grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"' \
    "$FLUENCY_DIR/fluency-outputs.jsonl" \
    > "$FLUENCY_DIR/fluency-outputs-baseline.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "$FLUENCY_DIR/fluency-outputs-baseline.jsonl" \
    "${CSR_WORK}/reasoning-behavior/baseline_eval/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- langbridge ---
grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"' \
    "$FLUENCY_DIR/fluency-outputs.jsonl" \
    > "$FLUENCY_DIR/fluency-outputs-langbridge.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "$FLUENCY_DIR/fluency-outputs-langbridge.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/langbridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- mt ---
grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"' \
    "$FLUENCY_DIR/fluency-outputs.jsonl" \
    > "$FLUENCY_DIR/fluency-outputs-mt.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "$FLUENCY_DIR/fluency-outputs-mt.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/mt/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- native-bridge ---
# grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"' \
#     "$FLUENCY_DIR/fluency-outputs.jsonl" \
#     > "$FLUENCY_DIR/fluency-outputs-native-langbridge.jsonl"

# python scripts/gather_csw.py \
#     "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
#     "$FLUENCY_DIR/fluency-outputs-native-langbridge.jsonl" \
#     "${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- parallel-prompts ---
grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"' \
    "$FLUENCY_DIR/fluency-outputs.jsonl" \
    > "$FLUENCY_DIR/fluency-outputs-parallel-prompts.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "$FLUENCY_DIR/fluency-outputs-parallel-prompts.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/parallel-prompts/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- strategic-csw ---
grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"' \
    "$FLUENCY_DIR/fluency-outputs.jsonl" \
    > "$FLUENCY_DIR/fluency-outputs-strategic-csw.jsonl"

python scripts/gather_csw.py \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
    "$FLUENCY_DIR/fluency-outputs-strategic-csw.jsonl" \
    "${CSR_WORK}/reasoning-behavior/sft_data/strategic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

# --- synthetic-csw ---
# grep -F '"source_file": "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-outputs-global-piqa-nonparallel-translated-instructions.jsonl"' \
#     "$FLUENCY_DIR/fluency-outputs.jsonl" \
#     > "$FLUENCY_DIR/fluency-outputs-synthetic-csw.jsonl"

# python scripts/gather_csw.py \
#     "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/csw-ids-global-piqa-nonparallel-translated-instructions.jsonl" \
#     "$FLUENCY_DIR/fluency-outputs-synthetic-csw.jsonl" \
#     "${CSR_WORK}/reasoning-behavior/sft_data/synthetic-csw/yo/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/fluency-outputs-global-piqa-nonparallel-translated-instructions.jsonl"

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"
