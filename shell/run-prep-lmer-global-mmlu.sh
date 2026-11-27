#!/bin/bash
# Run every Global MMLU prep-lmer wrapper under shell/output-analysis/prep-lmer/**/*.sh
# (21 wrappers, 141 active scripts/prep_lmer_data.py calls), which turns each condition's
# scored .jsonl (from scripts/compute_metrics.py) into a row-per-example file under
# postprocessed-results-test/ for the R lmer analyses (notebooks/pooled-lmer.R,
# fig3-qwen3-8b-sw.R, lme-model-final-final.Rmd).
#
# scripts/prep_lmer_data.py never parses answers itself -- it only reads the `correct`/
# `score` field scripts/compute_metrics.py already wrote -- so postprocessed-results-test/
# still reflects the pre-rescore answer parser (commit 1d4c8752) until this is re-run
# against the -reparsed.jsonl files written by shell/run-compute-metrics-global-mmlu.sh.
#
# These are plain CPU jobs (scripts/prep_lmer_data.py does not touch a GPU), so they run
# here as bounded-parallelism background processes instead of going through Slurm.
#
# Like the compute-metrics runner, this never overwrites postprocessed-results-test/ in
# place: -o/--output-suffix (or an explicit --in-place opt-out) is required, and it
# rewrites each leaf's scored-input path from X.jsonl to X-SUFFIX.jsonl and its
# postprocessed-results-test/ output directory to postprocessed-results-test-SUFFIX/, in
# a temp copy -- the checked-in leaf scripts on disk are never modified. Unlike the
# compute-metrics runner, it additionally refuses to run at all if any rewritten input is
# missing (checked up front, before anything runs): there is no old file at the -SUFFIX
# input path to silently fall back to.
#
# Usage:
#   shell/run-prep-lmer-global-mmlu.sh (-o SUFFIX | --in-place) \
#       [-j N] [-f PATTERN] [-r DIR] [-s] [-n] [-h]
#
#   -o, --output-suffix SUFFIX  Rewrite every leaf's scored-input path from X.jsonl to
#                       X-SUFFIX.jsonl, and its postprocessed-results-test/ output
#                       directory to postprocessed-results-test-SUFFIX/, before running
#                       it. Required unless --in-place is passed. Mutually exclusive
#                       with --in-place.
#   --in-place          Run leaves unmodified, overwriting their existing
#                       postprocessed-results-test/*.jsonl outputs.
#                       Mutually exclusive with -o.
#   -j, --jobs N        Max concurrent scripts (default: 8; 1 = sequential)
#   -f, --filter PAT    Only run scripts whose repo-relative path matches PAT
#                        (substring match, e.g. -f qwen3-8b or -f 'llama/base')
#   -r, --leaf-root DIR Run the leaves under DIR instead of
#                        shell/output-analysis/prep-lmer (relative paths are resolved
#                        against the repo root). Runner logs go to
#                        <output dir>/launch-logs/<basename of DIR>.
#   -s, --skip-existing Skip scripts whose (possibly suffixed) output directory already
#                        contains a non-empty file for every prep_lmer_data.py call in
#                        that leaf (i.e. only run what hasn't been computed)
#   -n, --dry-run        List the scripts that would run and exit. Still runs the
#                        preflight input check.
#   -h, --help           Show this help
#
# DRY_RUN=1 in the environment is equivalent to --dry-run.
# SKIP_EXISTING=1 in the environment is equivalent to --skip-existing.

set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
LEAF_ROOT="$REPO_ROOT/shell/output-analysis/prep-lmer"

JOBS=8
FILTER=""
OUTPUT_SUFFIX=""
IN_PLACE=0
DRY_RUN=${DRY_RUN:-0}
SKIP_EXISTING=${SKIP_EXISTING:-0}

usage() {
    sed -n '2,52p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# Echo the (possibly multi-line-joined) scored-input .jsonl path of each non-comment
# `prep_lmer_data.py` call in $1: the first non-flag, non-comment line after the call.
leaf_input_paths() {
    awk '
        /^[[:space:]]*#/ { next }
        /prep_lmer_data\.py/ { want = 1; next }
        want {
            want = 0
            line = $0
            sub(/^[[:space:]]+/, "", line)
            sub(/[[:space:]]*\\[[:space:]]*$/, "", line)
            sub(/[[:space:]]+$/, "", line)
            if (line != "") print line
        }
    ' "$1"
}

# Echo the (possibly multi-line-joined) output .jsonl path of each non-comment
# `prep_lmer_data.py` call in $1: the second non-flag, non-comment line after the call
# (immediately following the input path).
leaf_output_paths() {
    awk '
        /^[[:space:]]*#/ { next }
        /prep_lmer_data\.py/ { stage = 1; next }
        stage == 1 { stage = 2; next }
        stage == 2 {
            stage = 0
            line = $0
            sub(/^[[:space:]]+/, "", line)
            sub(/[[:space:]]*\\[[:space:]]*$/, "", line)
            sub(/[[:space:]]+$/, "", line)
            if (line != "") print line
        }
    ' "$1"
}

# Rewrite a leaf's non-comment scored-input `X.jsonl` path (the line right after each
# `prep_lmer_data.py` call) to `X-SUFFIX.jsonl`, and every `postprocessed-results-test/`
# output path to `postprocessed-results-test-SUFFIX/`, writing the result to $2. The
# source file ($1) is never modified.
rewrite_leaf() {
    awk -v suffix="$OUTPUT_SUFFIX" '
        {
            line = $0
            if (line ~ /^[[:space:]]*#/) {
                print line
                next
            }
            if (line ~ /prep_lmer_data\.py/) {
                print line
                want_input = 1
                next
            }
            if (want_input) {
                want_input = 0
                trail = ""
                if (match(line, /[[:space:]]*\\[[:space:]]*$/)) {
                    trail = substr(line, RSTART)
                    line = substr(line, 1, RSTART - 1)
                }
                if (line ~ /\.jsonl$/) {
                    sub(/\.jsonl$/, "-" suffix ".jsonl", line)
                }
                print line trail
                next
            }
            gsub(/postprocessed-results-test\//, "postprocessed-results-test-" suffix "/", line)
            print line
        }
    ' "$1" > "$2"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -o|--output-suffix)
            OUTPUT_SUFFIX=$2
            shift 2
            ;;
        --in-place)
            IN_PLACE=1
            shift
            ;;
        -j|--jobs)
            JOBS=$2
            shift 2
            ;;
        -f|--filter)
            FILTER=$2
            shift 2
            ;;
        -r|--leaf-root)
            root=${2%/}
            [[ "$root" = /* ]] || root="$REPO_ROOT/$root"
            LEAF_ROOT=$root
            shift 2
            ;;
        -s|--skip-existing)
            SKIP_EXISTING=1
            shift
            ;;
        -n|--dry-run)
            DRY_RUN=1
            shift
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

if [[ -n "$OUTPUT_SUFFIX" && "$IN_PLACE" == 1 ]]; then
    echo "-o/--output-suffix and --in-place are mutually exclusive" >&2
    exit 1
fi

if [[ -z "$OUTPUT_SUFFIX" && "$IN_PLACE" != 1 ]]; then
    echo "Refusing to run: this would overwrite postprocessed-results-test/, which still" >&2
    echo "reflects the pre-rescore answer parser and is read by the R lmer analyses." >&2
    echo "Pass -o/--output-suffix SUFFIX to write rescored output to new, suffixed paths," >&2
    echo "or --in-place to explicitly overwrite the existing results." >&2
    exit 1
fi

if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || ((JOBS < 1)); then
    echo "-j/--jobs must be a positive integer, got: $JOBS" >&2
    exit 1
fi

if [[ ! -d "$LEAF_ROOT" ]]; then
    echo "--leaf-root is not a directory: $LEAF_ROOT" >&2
    exit 1
fi

OUT_ROOT="postprocessed-results-test"
[[ -n "$OUTPUT_SUFFIX" ]] && OUT_ROOT="postprocessed-results-test-$OUTPUT_SUFFIX"

LOG_DIR="$REPO_ROOT/$OUT_ROOT/launch-logs/$(basename "$LEAF_ROOT")"

mapfile -t ALL_SCRIPTS < <(find "$LEAF_ROOT" -type f -name '*.sh' | sort)

if ((${#ALL_SCRIPTS[@]} == 0)); then
    echo "No prep-lmer scripts found under $LEAF_ROOT" >&2
    exit 1
fi

SCRIPTS=()
for script in "${ALL_SCRIPTS[@]}"; do
    rel=${script#"$REPO_ROOT"/}
    if [[ -z "$FILTER" || "$rel" == *"$FILTER"* ]]; then
        SCRIPTS+=("$script")
    fi
done

if ((${#SCRIPTS[@]} == 0)); then
    echo "No scripts matched filter: $FILTER" >&2
    exit 1
fi

# Rewritten (suffixed) copy of each entry in SCRIPTS, same index, executed in its place.
# In --in-place mode this is just SCRIPTS itself -- nothing is rewritten.
REWRITE_DIR=""
EFFECTIVE=()
if ((IN_PLACE == 1)); then
    EFFECTIVE=("${SCRIPTS[@]}")
else
    REWRITE_DIR=$(mktemp -d)
    for script in "${SCRIPTS[@]}"; do
        rel=${script#"$LEAF_ROOT"/}
        flat=$(echo "$rel" | tr '/' '-')
        rewritten="$REWRITE_DIR/$flat"
        rewrite_leaf "$script" "$rewritten"
        EFFECTIVE+=("$rewritten")
    done
fi

cleanup() {
    [[ -n "$REWRITE_DIR" ]] && rm -rf "$REWRITE_DIR"
    [[ -n "${STATUS_DIR:-}" ]] && rm -rf "$STATUS_DIR"
}
trap cleanup EXIT

# --- preflight: every rewritten input must already exist and be non-empty. This can
# never silently fall back to stale data (there is no old file at the -SUFFIX path), so
# it must run before anything else, including a dry run listing.
if ((IN_PLACE != 1)); then
    MISSING=()
    for i in "${!SCRIPTS[@]}"; do
        while IFS= read -r in_path; do
            [[ -n "$in_path" ]] || continue
            [[ "$in_path" = /* ]] || in_path="$REPO_ROOT/$in_path"
            [[ -s "$in_path" ]] || MISSING+=("$in_path")
        done < <(leaf_input_paths "${EFFECTIVE[$i]}")
    done
    if ((${#MISSING[@]} > 0)); then
        echo "Refusing to run: ${#MISSING[@]} rewritten input file(s) are missing or empty:" >&2
        for m in "${MISSING[@]}"; do
            echo "  $m" >&2
        done
        exit 1
    fi
fi

SKIPPED=()
if ((SKIP_EXISTING == 1)); then
    TO_RUN_SCRIPTS=()
    TO_RUN_EFFECTIVE=()
    for i in "${!SCRIPTS[@]}"; do
        rel=${SCRIPTS[$i]#"$LEAF_ROOT"/}
        all_exist=1
        any_out=0
        while IFS= read -r out_path; do
            [[ -n "$out_path" ]] || continue
            any_out=1
            [[ "$out_path" = /* ]] || out_path="$REPO_ROOT/$out_path"
            [[ -s "$out_path" ]] || all_exist=0
        done < <(leaf_output_paths "${EFFECTIVE[$i]}")
        if ((any_out == 1 && all_exist == 1)); then
            SKIPPED+=("$rel")
        else
            TO_RUN_SCRIPTS+=("${SCRIPTS[$i]}")
            TO_RUN_EFFECTIVE+=("${EFFECTIVE[$i]}")
        fi
    done
    SCRIPTS=("${TO_RUN_SCRIPTS[@]}")
    EFFECTIVE=("${TO_RUN_EFFECTIVE[@]}")

    if ((${#SCRIPTS[@]} == 0)); then
        echo "All ${#SKIPPED[@]} script(s) already have non-empty outputs; nothing to do."
        exit 0
    fi
fi

if ((DRY_RUN == 1)); then
    if ((SKIP_EXISTING == 1)); then
        echo "DRY RUN: would run ${#SCRIPTS[@]} script(s) with -j $JOBS (skipping ${#SKIPPED[@]} with existing outputs)"
    else
        echo "DRY RUN: would run ${#SCRIPTS[@]} script(s) with -j $JOBS"
    fi
    for i in "${!SCRIPTS[@]}"; do
        script=${SCRIPTS[$i]}
        echo "  ${script#"$REPO_ROOT"/}"
        if ((IN_PLACE != 1)); then
            while IFS= read -r in_path; do
                [[ -n "$in_path" ]] && echo "      input  $in_path"
            done < <(leaf_input_paths "${EFFECTIVE[$i]}")
            while IFS= read -r out_path; do
                [[ -n "$out_path" ]] && echo "      output $out_path"
            done < <(leaf_output_paths "${EFFECTIVE[$i]}")
        fi
    done
    if ((${#SKIPPED[@]} > 0)); then
        echo "Skipping (output exists):"
        for rel in "${SKIPPED[@]}"; do
            echo "  $rel"
        done
    fi
    exit 0
fi

export HF_HOME=${HF_HOME}
export HF_DATASETS_CACHE=${HF_HOME}
export HF_HUB_CACHE=${HF_HOME}

mkdir -p "$LOG_DIR"
cd "$REPO_ROOT"

STATUS_DIR=$(mktemp -d)

total=${#SCRIPTS[@]}
running=0
declare -A PID_TO_INDEX=()

run_one() {
    local idx=$1 script=$2 rel=$3
    local log_name="${rel//\//-}"
    local log_file="$LOG_DIR/${log_name%.sh}.log"

    if bash "$script" >"$log_file" 2>&1; then
        echo "ok" >"$STATUS_DIR/$idx.status"
    else
        echo "fail" >"$STATUS_DIR/$idx.status"
    fi
    echo "$log_file" >"$STATUS_DIR/$idx.log"
    echo "$rel" >"$STATUS_DIR/$idx.rel"
}

echo "Running $total Global MMLU prep-lmer script(s) with -j $JOBS"

for i in "${!SCRIPTS[@]}"; do
    script=${SCRIPTS[$i]}
    effective=${EFFECTIVE[$i]}
    rel=${script#"$LEAF_ROOT"/}
    printf '[%d/%d] %s\n' "$((i + 1))" "$total" "$rel"

    run_one "$i" "$effective" "$rel" &
    PID_TO_INDEX[$!]=$i
    ((running++))

    if ((running >= JOBS)); then
        wait -n
        ((running--))
    fi
done

wait

succeeded=0
failed=0
failed_list=()

for i in "${!SCRIPTS[@]}"; do
    status_file="$STATUS_DIR/$i.status"
    log_file=$(cat "$STATUS_DIR/$i.log" 2>/dev/null || echo "unknown")
    rel=$(cat "$STATUS_DIR/$i.rel" 2>/dev/null || echo "unknown")
    if [[ -f "$status_file" && "$(cat "$status_file")" == "ok" ]]; then
        ((succeeded++))
    else
        ((failed++))
        failed_list+=("$rel -> $log_file")
    fi
done

echo
if ((${#SKIPPED[@]} > 0)); then
    echo "Done: $succeeded succeeded, $failed failed (of $total); ${#SKIPPED[@]} skipped (output exists)"
else
    echo "Done: $succeeded succeeded, $failed failed (of $total)"
fi

if ((failed > 0)); then
    echo "Failed scripts:"
    for entry in "${failed_list[@]}"; do
        echo "  $entry"
    done
    exit 1
fi

exit 0
