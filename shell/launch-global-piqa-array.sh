#!/bin/bash
# Submit every Global PIQA launcher as an independent Slurm child job.
# Run this script directly from the login node; it submits the dispatcher array.
#
# Usage:
#   shell/launch-global-piqa-array.sh [-s] [-c N] [-m MODEL[,MODEL...]] [-r DIR] [-n] [-h]
#
#   -s, --skip-existing  Only submit launchers whose --output_dir does not yet
#                         hold at least N result *.json files
#   -c, --min-outputs N  Files required for an output dir to count as complete
#                         (default: 100, the Global PIQA Nonparallel test size)
#   -m, --model NAME     Only submit launchers for this model (comma-separated
#                         list for more than one). Matches the launcher's
#                         --model_path, not its filename. Accepted aliases:
#                           llama, deepseek, deepseek-llama-8b,
#                             deepseek-r1-distill-llama-8b
#                           phi, phi4, phi-4, phi-4-reasoning
#                           qwen, qwen3, qwen3-8b
#   -r, --launcher-root DIR
#                         Dispatch the launchers under DIR instead of
#                         shell/eval/global-piqa (relative paths are resolved against
#                         the repo root), e.g. shell/eval/global-piqa-translated-instructions
#                         for the translated-instructions variant (see
#                         scripts/gen_translated_instruction_launchers.py). Array
#                         indices are relative to DIR's sorted launcher list.
#   -n, --dry-run         Print what would be submitted and exit
#   -h, --help            Show this help
#
# DRY_RUN=1 in the environment is equivalent to --dry-run.
# SKIP_EXISTING=1 in the environment is equivalent to --skip-existing.
# MIN_OUTPUTS=N in the environment is equivalent to --min-outputs N.
# MODEL=NAME in the environment is equivalent to --model NAME.
#
# With -s the array is submitted sparsely (e.g. --array=2,66,95) so that
# SLURM_ARRAY_TASK_ID keeps indexing the full sorted launcher list: index i
# always means the i-th launcher, which is what ties a
# slurm-out/global-piqa-dispatch-%A_%a.out log back to its launcher.
#
# Leaf results are only written when a job finishes (evaluate_reasoning.py
# feeds vLLM one big batch and saves at the end for throughput), so a leaf
# that is still running looks incomplete. Use -s only when no Global PIQA
# leaf jobs are pending or running, or you may submit duplicates.

#SBATCH --job-name=global-piqa-dispatch
#SBATCH --partition=gpu
#SBATCH --time=00:05:00
#SBATCH --output=slurm-out/global-piqa-dispatch-%A_%a.out

set -euo pipefail

DRY_RUN=${DRY_RUN:-0}
SKIP_EXISTING=${SKIP_EXISTING:-0}
MIN_OUTPUTS=${MIN_OUTPUTS:-100}
MODEL_FILTER=${MODEL:-}
EXPECTED_SIG=""
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if [[ -n "${SLURM_SUBMIT_DIR:-}" && \
      -d "$SLURM_SUBMIT_DIR/shell/eval/global-piqa" ]]; then
    REPO_ROOT=$SLURM_SUBMIT_DIR
else
    REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
fi

DEFAULT_LAUNCHER_ROOT="$REPO_ROOT/shell/eval/global-piqa"
LAUNCHER_ROOT=$DEFAULT_LAUNCHER_ROOT
LOG_DIR="$REPO_ROOT/slurm-out"
SELF="$REPO_ROOT/shell/launch-global-piqa-array.sh"

usage() {
    awk 'NR==1{next} /^#/{print; next} {exit}' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# Print $1 (a friendly model name) as its exact --model_path string, or exit 1
# with the accepted aliases if it doesn't match any known model.
resolve_model() {
    case "${1,,}" in
        llama|deepseek|deepseek-llama-8b|deepseek-r1-distill-llama-8b)
            echo "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
            ;;
        phi|phi4|phi-4|phi-4-reasoning)
            echo "microsoft/Phi-4-reasoning"
            ;;
        qwen|qwen3|qwen3-8b)
            echo "Qwen/Qwen3-8B"
            ;;
        *)
            echo "Unknown model: $1" >&2
            echo "Accepted aliases:" >&2
            echo "  llama, deepseek, deepseek-llama-8b, deepseek-r1-distill-llama-8b" >&2
            echo "  phi, phi4, phi-4, phi-4-reasoning" >&2
            echo "  qwen, qwen3, qwen3-8b" >&2
            exit 1
            ;;
    esac
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--skip-existing)
            SKIP_EXISTING=1
            shift
            ;;
        -c|--min-outputs)
            MIN_OUTPUTS=$2
            shift 2
            ;;
        -m|--model)
            MODEL_FILTER=$2
            shift 2
            ;;
        -n|--dry-run)
            DRY_RUN=1
            shift
            ;;
        -r|--launcher-root)
            root=${2%/}
            [[ "$root" = /* ]] || root="$REPO_ROOT/$root"
            LAUNCHER_ROOT=$root
            shift 2
            ;;
        --expected-sig)
            EXPECTED_SIG=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if ! [[ "$MIN_OUTPUTS" =~ ^[0-9]+$ ]] || ((MIN_OUTPUTS < 1)); then
    echo "-c/--min-outputs must be a positive integer, got: $MIN_OUTPUTS" >&2
    exit 1
fi

if [[ ! -d "$LAUNCHER_ROOT" ]]; then
    echo "--launcher-root is not a directory: $LAUNCHER_ROOT" >&2
    exit 1
fi

MODEL_PATHS=()
if [[ -n "$MODEL_FILTER" ]]; then
    old_ifs=$IFS
    IFS=,
    read -r -a model_names <<< "$MODEL_FILTER"
    IFS=$old_ifs
    for name in "${model_names[@]}"; do
        MODEL_PATHS+=("$(resolve_model "$name")")
    done
fi

mapfile -t LAUNCHERS < <(find "$LAUNCHER_ROOT" -type f -name '*.sh' -print | sort)

if ((${#LAUNCHERS[@]} == 0)); then
    echo "No Global PIQA launchers found under $LAUNCHER_ROOT" >&2
    exit 1
fi

# Echo the --output_dir a Global PIQA leaf launcher passes to
# scripts/evaluate_reasoning.py, or nothing if it can't be determined.
# Deliberately no `| head -n 1`: under `set -o pipefail` that returns 141
# when head exits before sed does. Use a sed address block with `q` instead.
leaf_output_dir() {
    sed -n '/^[[:space:]]*--output_dir[[:space:]]/{
        s/^[[:space:]]*--output_dir[[:space:]]\{1,\}\([^[:space:]\\]\{1,\}\).*/\1/p
        q
    }' "$1"
}

# Echo the --model_path a Global PIQA leaf launcher passes to
# scripts/evaluate_reasoning.py, or nothing if it can't be determined.
leaf_model_path() {
    sed -n '/^[[:space:]]*--model_path[[:space:]]/{
        s/^[[:space:]]*--model_path[[:space:]]\{1,\}\([^[:space:]\\]\{1,\}\).*/\1/p
        q
    }' "$1"
}

# True when $1's --model_path is one of $MODEL_PATHS, or when --model was not
# given (MODEL_PATHS empty), in which case nothing is filtered out.
launcher_matches_model() {
    local launcher=$1 path candidate
    ((${#MODEL_PATHS[@]} == 0)) && return 0
    path=$(leaf_model_path "$launcher")
    if [[ -z "$path" ]]; then
        echo "Warning: no --model_path found in ${launcher#"$LAUNCHER_ROOT"/}" >&2
        return 1
    fi
    for candidate in "${MODEL_PATHS[@]}"; do
        [[ "$path" == "$candidate" ]] && return 0
    done
    return 1
}

# True when $1 already holds at least $MIN_OUTPUTS result *.json files.
# evaluate_reasoning.py writes all N files in one pass at the end of the job,
# so a short count means the job died mid-save and must be re-run.
leaf_is_complete() {
    local dir=$1 count
    # `find` on a missing dir exits 1, which is fatal under `set -e`.
    [[ -d "$dir" ]] || return 1
    count=$(find "$dir" -type f -name '*.json' -printf '.' | wc -c)
    if ((count >= MIN_OUTPUTS)); then
        return 0
    fi
    return 1
}

launcher_signature() {
    printf '%s\n' "${LAUNCHERS[@]}" | md5sum | cut -d' ' -f1
}

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    last_index=$((${#LAUNCHERS[@]} - 1))
    array_spec="0-${last_index}"
    SELECTED=()
    SKIPPED=()
    FILTERED_OUT=()

    FILTERING=0
    ((SKIP_EXISTING == 1)) && FILTERING=1
    ((${#MODEL_PATHS[@]} > 0)) && FILTERING=1

    if ((FILTERING == 1)); then
        for i in "${!LAUNCHERS[@]}"; do
            launcher=${LAUNCHERS[$i]}
            rel=${launcher#"$LAUNCHER_ROOT"/}

            if ! launcher_matches_model "$launcher"; then
                FILTERED_OUT+=("$rel")
                continue
            fi

            if ((SKIP_EXISTING == 1)); then
                out=$(leaf_output_dir "$launcher")
                if [[ -z "$out" ]]; then
                    echo "Warning: no --output_dir found in $rel; submitting it" >&2
                    SELECTED+=("$i")
                elif leaf_is_complete "$out"; then
                    SKIPPED+=("$rel")
                else
                    SELECTED+=("$i")
                fi
            else
                SELECTED+=("$i")
            fi
        done

        detail=""
        ((${#MODEL_PATHS[@]} > 0)) && detail="excluding ${#FILTERED_OUT[@]} by model"
        if ((SKIP_EXISTING == 1)); then
            [[ -n "$detail" ]] && detail+=", "
            detail+="skipping ${#SKIPPED[@]} complete"
        fi

        if ((${#SELECTED[@]} == 0)); then
            echo "Nothing to submit ($detail)."
            exit 0
        fi

        old_ifs=$IFS
        IFS=,
        array_spec="${SELECTED[*]}"
        IFS=$old_ifs
    fi

    forward=(--expected-sig "$(launcher_signature)" --min-outputs "$MIN_OUTPUTS")
    ((SKIP_EXISTING == 1)) && forward+=(--skip-existing)
    ((${#MODEL_PATHS[@]} > 0)) && forward+=(--model "$MODEL_FILTER")
# Array tasks re-run this script and recompute the launcher list (and its md5
# signature), so they must be told about a non-default root. Nothing is forwarded
# by default, keeping the default invocation identical to before.
[[ "$LAUNCHER_ROOT" != "$DEFAULT_LAUNCHER_ROOT" ]] && forward+=(--launcher-root "$LAUNCHER_ROOT")

    if ((DRY_RUN == 1)); then
        if ((FILTERING == 1)); then
            echo "DRY RUN: would submit ${#SELECTED[@]} of ${#LAUNCHERS[@]} launcher(s) ($detail)"
            for i in "${SELECTED[@]}"; do
                printf '  [%d] %s\n' "$i" "${LAUNCHERS[$i]#"$LAUNCHER_ROOT"/}"
            done
            if ((${#FILTERED_OUT[@]} > 0)); then
                echo "Excluding (does not match --model $MODEL_FILTER):"
                for rel in "${FILTERED_OUT[@]}"; do
                    echo "  $rel"
                done
            fi
            if ((${#SKIPPED[@]} > 0)); then
                echo "Skipping (>= $MIN_OUTPUTS outputs already present):"
                for rel in "${SKIPPED[@]}"; do
                    echo "  $rel"
                done
            fi
        fi
        printf 'DRY RUN: sbatch --chdir=%q --array=%s %q %s\n' \
            "$REPO_ROOT" "$array_spec" "$SELF" "${forward[*]}"
        exit 0
    fi

    command -v sbatch >/dev/null || {
        echo "sbatch is required to submit the dispatcher array" >&2
        exit 1
    }

    if ((SKIP_EXISTING == 1)); then
        queued=$(squeue -u "$USER" -h -o '%i' 2>/dev/null | wc -l)
        if ((queued > 0)); then
            echo "Warning: $queued job(s) already queued for $USER. A leaf only writes its" >&2
            echo "         outputs when it finishes, so an in-flight leaf looks incomplete" >&2
            echo "         and may be submitted a second time." >&2
        fi
    fi

    if ((FILTERING == 1)); then
        echo "Submitting ${#SELECTED[@]} of ${#LAUNCHERS[@]} Global PIQA launchers as array $array_spec ($detail)"
    else
        echo "Submitting ${#LAUNCHERS[@]} Global PIQA launchers as array $array_spec"
    fi

    mkdir -p "$LOG_DIR"
    exec sbatch \
        --chdir="$REPO_ROOT" \
        --array="$array_spec" \
        "$SELF" \
        "${forward[@]}"
fi

if [[ -z "$EXPECTED_SIG" ]]; then
    echo "--expected-sig is required for an array task" >&2
    exit 1
fi

signature=$(launcher_signature)
if [[ "$signature" != "$EXPECTED_SIG" ]]; then
    echo "Launcher set changed after array submission" >&2
    echo "Submitted: $EXPECTED_SIG; current: $signature (${#LAUNCHERS[@]} launchers)" >&2
    exit 1
fi

task_id=$SLURM_ARRAY_TASK_ID
if ((task_id < 0 || task_id >= ${#LAUNCHERS[@]})); then
    echo "Array task index out of range: $task_id" >&2
    exit 1
fi

launcher=${LAUNCHERS[$task_id]}
if [[ ! -r "$launcher" ]]; then
    echo "Launcher is not readable: $launcher" >&2
    exit 1
fi

if ((${#MODEL_PATHS[@]} > 0)) && ! launcher_matches_model "$launcher"; then
    echo "Array task $task_id: $launcher does not match --model $MODEL_FILTER; skipping" >&2
    exit 0
fi

if ((SKIP_EXISTING == 1)); then
    out=$(leaf_output_dir "$launcher")
    if [[ -n "$out" ]] && leaf_is_complete "$out"; then
        echo "Array task $task_id: $out already has >= $MIN_OUTPUTS outputs; skipping"
        exit 0
    fi
fi

if [[ "$DRY_RUN" == 1 ]]; then
    printf 'DRY RUN: sbatch --chdir=%q %q\n' "$REPO_ROOT" "$launcher"
    exit 0
fi

command -v sbatch >/dev/null || {
    echo "sbatch is required to submit child jobs" >&2
    exit 1
}

echo "Dispatching array task $task_id: $launcher"
child_job=$(sbatch --chdir="$REPO_ROOT" "$launcher")
echo "Submitted child job: $child_job"
