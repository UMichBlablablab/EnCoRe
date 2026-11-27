#!/bin/bash
#SBATCH --job-name=switchlingua-fluency
#SBATCH --output=slurm-out/slurm-%j.out
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:A100:1

# Fluency judge validation: run the paper's fluency judge (same model, conda env and
# sampling settings as shell/taxonomy-fluency/ar-bn-de-es-fr-hi-fluency.sh) over the
# SwitchLingua sample written by scripts/prep_fluency_validation.py.
#
# Before submitting (the log directory must exist, sbatch does not create it):
#   mkdir -p ${CSR_WORK2}/fluency-validation/logs
#   sbatch shell/fluency-validation/switchlingua-fluency.sh

# switchlingua-10lang: the ten-language sample (adds Italian). The earlier nine-language
# input at ${CSR_WORK2}/fluency-validation/switchlingua/judge-input.jsonl is kept as is.
INPUT="${CSR_WORK2}/fluency-validation/switchlingua-10lang/judge-input.jsonl"
OUT_DIR="${CSR_WORK2}/fluency-validation/switchlingua-10lang/fluency"
OUT="$OUT_DIR/fluency-outputs.jsonl"

# lid.py opens its output with mode 'w': never rerun over an existing result.
[[ -f "$OUT" ]] && { echo "Output already exists, nothing to do: $OUT"; exit 0; }
[[ -f "$INPUT" ]] || { echo "Missing judge input: $INPUT" >&2; exit 1; }

start_time=$(date +%s)

source "${CONDA_SH}"
conda activate qwen35

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}
export VLLM_CACHE_ROOT=${HF_HOME}

python scripts/lid.py \
    "$INPUT" \
    --model Qwen/Qwen3.5-27B \
    --output_dir "$OUT_DIR" \
    --max_tokens 4096 \
    --temperature 0.7 \
    --top_p 0.8 \
    --top_k 20 \
    --min_p 0.0 \
    --presence_penalty 1.5 \
    --repetition_penalty 1.0 \
    --task fluency

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Elapsed time: $(($elapsed / 3600))h $((($elapsed / 60) % 60))m $(($elapsed % 60))s"
